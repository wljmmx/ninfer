#include "models/common/text_arch/execution/ffn.h"

#include "models/common/text_arch/execution/expert_stream.h"
#include "models/common/text_arch/execution/moe_split_policy.h"
#include "models/common/text_arch/execution/expert_prefetch.h"
#include "models/common/text_arch/execution/expert_path_control.h"
#include "models/common/text_arch/execution/cpu_path_policy.h"
#include "models/common/text_arch/execution/host_expert_residency.h"
#include "models/common/text_arch/execution/layer_capture.h"
#include "models/common/text_arch/execution/step_gate.h"
#include "models/common/text_arch/execution/verify_probe.h"
#include "core/device.h"
#include "ops/loop/loop_adapter.hpp"
#include "ops/moe/ggml/ggml_experts.h"
#include "core/expert_route_adaptive.h"
#include "core/dynamic_state_lanes.h"
#include "core/prediction_policy.h"
#include "core/expert_profile_policy.h"
#include "ops/linear/ggml/ggml_linear.h"
#include "ops/moe/kernels/cuda/groupwise_int/launch.h"
#include "ninfer/ops/moe_pool_admit.h"
#include "core/cpu/executor.h"
#include "core/cpu/system.h"
#include "core/expert_stage_stats.h"
#include <cstring>
#include <memory>

#include "core/layout.h"
#include "core/arena.h"
#include "core/transfer.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/act_quant_a8.h"
#include <cuda.h>
#include <cstdio>
#include <cuda_bf16.h>
#include <immintrin.h>
#include <array>
#include <atomic>
#include <algorithm>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <vector>
#include "ninfer/ops/w4a8.h"
#include "ninfer/ops/linear_add.h"
#include "ninfer/ops/linear_swiglu.h"
#include "ninfer/ops/residual_add.h"
#include "ninfer/ops/scaled_add.h"
#include "ninfer/ops/silu_mul.h"

#include <thread>

#include <stdexcept>
#include <cstdlib>
#include <functional>
#include <optional>

#include "models/common/text_arch/execution/span_clock.h"

namespace ninfer::models::text_arch::execution {
namespace {

// port (sm_89): Q68b's crossing point. One small device buffer holds the residual stream as it
// stood at the end of the previous layer - the only thing that has to move between layers for the
// predictor, since a layer already owns the router it uses to score it. Allocated once, only when
// the probe switch is on, and never touched by a normal run.
struct RouterProbeBuffer {
    void* data        = nullptr;
    std::size_t bytes = 0;
    std::int32_t hidden = 0;
    bool valid        = false;
};

RouterProbeBuffer& router_probe_buffer() {
    static RouterProbeBuffer buffer;
    return buffer;
}

// The prediction is also a production input (NINFER_PREFETCH_PREDICT drives the read-ahead), so the
// buffer has to exist for either switch. Only the probe prints, and only the probe pays the extra
// read-back of the real routes.
bool router_predict_enabled() {
    const char* v = std::getenv("NINFER_PREFETCH_PREDICT");
    if (v != nullptr && *v != '\0') { return std::strtol(v, nullptr, 10) != 0; }
    return ninfer::prediction_residual_auto();
}

// port (sm_89): where a split token goes, node by node, on both sides of the PCIe lane.
//
// The host nodes are wall clock. The Device half cannot be: its kernel is enqueued and returns at
// once, so a host clock around the launch measures the launch and nothing else. It is timed with a
// pair of events instead, and the pair is read at the START OF THE NEXT LAYER - by then that work is
// certainly finished, so cudaEventQuery answers without a synchronise and the measurement itself
// costs no stall. That distinction matters here: this file's whole problem is per-layer stalls, and
// an instrument that adds one would measure its own cost.
//
// The numbers are summed over the forty layers of a decode token and printed once per token, because
// a decode rate is quoted per token and a per-layer number hides how the forty add up.
struct SplitTimeline {
    double wall        = 0.0; // the whole layer's FFN, host clock, entry to exit
    double fetch       = 0.0; // host: pack launch + one D2H of x/residual/ids/coef + the wait
    double ens_route   = 0.0; // host: the route ids, only when the caller has none to hand over
    double ens_layout  = 0.0; // host: hot set, slot publish, mask and offset tables
    double ens_upload  = 0.0; // host: prepare + wait_for_progress
    double gpu         = 0.0; // device: the routed expert kernel (subset or resident)
    double host_cpu    = 0.0; // host: the CPU expert GEMM for the experts the pool lacks
    double host_write  = 0.0; // host: merge submission (the device folds it in)
    std::uint64_t missing = 0; // routed entries this layer the pool did not hold
    std::uint64_t layers  = 0;
    // Last single-layer readings: the controller judges a layer, not a token average.
    double last_gpu  = 0.0;
    // Layer split for attribution: pre = entry to the read-back, ensure_win = read-back to done.
    double seg_pre = 0.0;
    double seg_ensure = 0.0;
    double last_wall = 0.0;

    void report();
};

SplitTimeline& timeline() {
    static thread_local SplitTimeline state;
    return state;
}

// port (sm_89): what O1 step 2 would get and what it would cost. `predicted` is the whole step's
// prediction (every layer's "this bank was covered last step"), `actual` is whether every layer
// really was. A step that is predicted and not actual is a step a predicted skip would have to
// replay, which is the cost side the per-layer hit rate hides.
struct StepPrediction {
    std::size_t layers   = 0;
    bool predicted       = true;
    bool actual          = true;
    std::uint64_t missing = 0;
    std::uint64_t steps = 0, candidates = 0, hits = 0, replays = 0, dropped = 0;
};

// One pair of events, reused. Two events per layer would be an allocation per layer; a pair reused
// in order is enough because only one layer's kernel can be in flight at a time on this stream.
struct GpuClock {
    cudaEvent_t begin = nullptr;
    cudaEvent_t end   = nullptr;
    bool pending      = false;
};

GpuClock& gpu_clock() {
    static thread_local GpuClock state;
    return state;
}

void timeline_gpu_begin(cudaStream_t stream) {
    if (std::getenv("NINFER_SPLIT_TIMING") == nullptr) { return; }
    auto& clock = gpu_clock();
    if (clock.begin == nullptr) {
        (void)cudaEventCreateWithFlags(&clock.begin, cudaEventDefault);
        (void)cudaEventCreateWithFlags(&clock.end, cudaEventDefault);
    }
    clock.pending = true;
    (void)cudaEventRecord(clock.begin, stream);
}

void timeline_gpu_end(cudaStream_t stream) {
    if (std::getenv("NINFER_SPLIT_TIMING") == nullptr) { return; }
    auto& clock = gpu_clock();
    if (clock.pending) { (void)cudaEventRecord(clock.end, stream); }
}

// Reads last layer's pair. Called at the start of a layer; never waits.
void timeline_gpu_collect() {
    auto& clock = gpu_clock();
    if (!clock.pending) { return; }
    if (cudaEventQuery(clock.end) != cudaSuccess) { return; }
    float elapsed = 0.0F;
    if (cudaEventElapsedTime(&elapsed, clock.begin, clock.end) == cudaSuccess) {
        timeline().gpu += static_cast<double>(elapsed);
        timeline().last_gpu = static_cast<double>(elapsed);
        timeline().last_gpu = static_cast<double>(elapsed);
    }
    clock.pending = false;
}

void SplitTimeline::report() {
    if (layers == 0) { return; }
    const auto per = 1.0 / static_cast<double>(layers);
    std::fprintf(stderr,
                 "[tl] token: wall=%.1fms fetch=%.1f ens(route=%.2f layout=%.2f upload=%.2f) "
                 "gpu=%.1f host(cpu=%.1f write=%.1f) miss=%.2f/layer\n",
                 wall, fetch, ens_route, ens_layout, ens_upload, gpu, host_cpu, host_write,
                 static_cast<double>(missing) * per);
    std::fprintf(stderr,
                 "[tl] per layer: wall=%.3f fetch=%.3f ens=%.3f gpu=%.3f host=%.3f "
                 "unaccounted=%.3f pre=%.3f ensure_win=%.3f\n",
                 wall * per, fetch * per, (ens_route + ens_layout + ens_upload) * per, gpu * per,
                 (host_cpu + host_write) * per,
                 wall * per - (fetch + ens_route + ens_layout + ens_upload + gpu + host_cpu +
                               host_write) * per,
                 seg_pre * per, seg_ensure * per);
    std::fflush(stderr);
    *this = SplitTimeline{};
}

// Adds one layer to the timeline on the way out, whichever of the three exits it took.
//
// V10-85: the same clock is the engine's measured price for a streaming layer, so it is taken whether
// or not NINFER_SPLIT_TIMING is on (this scope already read the clock unconditionally). A layer counts
// only when the stream staged a copy while it ran - a resident layer calls the same path with nothing
// to move and pays no round trip - which is why the counter keeps the layer count beside the seconds
// (core/expert_stage_stats.h). The priced number is this layer's FFN wall, not the upload turn
// inside it: on 35B e2 the route read-back and the CPU half are the larger part of what a streaming
// layer spends, and a price built from `prepare + wait` alone came out 4x too low.
struct LayerScope {
    bool on;
    std::chrono::steady_clock::time_point begin;
    std::uint64_t staged_at_entry;
    std::uint64_t bytes_at_entry;
    explicit LayerScope(bool enabled)
        : on(enabled), begin(std::chrono::steady_clock::now()),
          staged_at_entry(ninfer::core::expert_stage_stats().layers),
          bytes_at_entry(ninfer::core::expert_stage_stats().upload_bytes) {}
    ~LayerScope() {
        const auto layer_ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - begin)
                                  .count();
        auto& stage = ninfer::core::expert_stage_stats();
        if (stage.layers != staged_at_entry) { stage.stage_seconds += layer_ms / 1000.0; }
        // port (sm_89): the byte signal beside the drain signal. `layers` is advanced by the upload
        // drain and on this artifact it never moved inside this scope, so `stage_seconds` read 0.000 s
        // while the prefill clearly streamed 10 GiB - the priced wall was absent, not zero.
        if (stage.upload_bytes != bytes_at_entry) {
            stage.ffn_seconds += layer_ms / 1000.0;
            ++stage.ffn_layers;
        }
        if (!on) { return; }
        auto& state = timeline();
        state.wall += layer_ms;
        state.last_wall = layer_ms;
        if (++state.layers % 40 == 0) { state.report(); }
    }
};


// port (sm_89): the streamed routed path runs routing, a host round trip and the expert call as
// three steps, so its scratch is the route tensors plus the larger of the two Op capacities.
std::size_t stream_route_bytes(const RoutedMoeParameters& moe, std::int32_t first,
                               std::int32_t last) {
    const auto& routed = moe.profile.routed;
    return ops::topk_softmax_route_workspace_capacity_bytes(
        {routed.ffn.hidden, routed.experts, routed.top_k}, first, last);
}

std::size_t stream_expert_bytes(const RoutedMoeParameters& moe, std::int32_t first,
                                std::int32_t last) {
    return ops::routed_swiglu_workspace_capacity_bytes(
        moe.profile.routed, moe.profile.shared, ops::ExpertSubsetKind::All, DType::BF16,
        ops::MoeEpilogue::AddResidual, first, last);
}

std::size_t stream_route_tensor_bytes(const RoutedMoeParameters& moe, std::int32_t last) {
    const auto top_k  = static_cast<std::size_t>(moe.profile.routed.top_k);
    const auto tokens = static_cast<std::size_t>(last);
    return top_k * tokens * sizeof(std::int32_t) + top_k * tokens * sizeof(float) +
           tokens * sizeof(float) + 512;
}

// port (sm_89): O1's device verdict, checked before anything runs on it.
//
// The Device answers "how many of this layer's routes did the published mask exclude?" with
// ops::route_coverage, which stores one word into mapped memory. The host answers the same question,
// and to make that a comparison of the kernel rather than of two different arrays it scans the very
// array the kernel read: the 1 KiB mask is copied to pinned memory on the same stream, right behind
// the kernel, and scanned when the host reads the word a step later. No synchronise is added, so the
// layer costs the instrument two submissions and nothing else.
//
// Comparing it against `missing` instead would have measured something else, and did: the mask the
// pool publishes to the Device and the `mask_host_` the split path carries are NOT the same set. At
// 12 GiB the device mask holds 179 of a bank's 256 experts while `mask_host_` names 47, and the 132
// extra are one-directional - the host's set is a strict subset, so a layer the host calls covered is
// covered on the device too, and the split path's `all_resident` is safe. That is why `missing` comes
// out zero while the device-side answer over the same routes is also zero, and why the two agree for
// the wrong reason: they are both looking at a set that contains the routes, not at the same set.
struct CoverageProbe {
    bool enabled = false;
    bool built   = false;
    // Per bank: whether a verdict is waiting to be checked, and the routes that produced it.
    std::vector<std::vector<std::int32_t>> ids;
    std::vector<std::uint8_t> pending;
    // The mask as the kernel saw it: enqueued to pinned memory behind the kernel, scanned next call.
    // One buffer per bank, because a bank's next call comes forty layers later and every other bank
    // writes its own copy in between - a single buffer compares one bank's routes with another bank's
    // expert set, which is what the first version of this did (18,733 "mismatches" of pure algebra).
    std::vector<std::unique_ptr<PinnedHostBuffer>> mask_staging;
    std::size_t mask_size = 0;
    std::uint64_t compared = 0, mismatch = 0, device_total = 0, host_total = 0, uncovered = 0;
    // The pool's mask against the split path's own copy, for the report above: how many experts the
    // Device holds that `mask_host_` does not name.
    std::uint64_t mask_extra = 0;

    void build(std::uint32_t bank, std::size_t experts) {
        if (ids.size() <= bank) {
            ids.resize(bank + 1);
            pending.resize(bank + 1, 0);
            mask_staging.resize(bank + 1);
        }
        if (!mask_staging[bank]) {
            mask_staging[bank] = std::make_unique<PinnedHostBuffer>(experts * sizeof(std::int32_t));
            mask_size          = experts;
        }
    }

    [[nodiscard]] const std::int32_t* seen(std::uint32_t bank) const {
        return static_cast<const std::int32_t*>(mask_staging[bank]->data());
    }
};

CoverageProbe& coverage_probe() {
    static thread_local CoverageProbe probe;
    if (!probe.built) {
        probe.built   = true;
        probe.enabled = std::getenv("NINFER_O1_COVERAGE") != nullptr;
    }
    return probe;
}

// Whole-layer host fallback, used when the Device pool cannot hold the layer's expert set at all.
// The routed term is computed on the CPU over the host tier's experts and added to the residual;
// the CPU form deliberately excludes residual addition, so that happens here. The shared term
// arrives as FP32 from the device, and the three contributions are summed before a single BF16
// rounding, which is what the device epilogue does on the resident path.
// Everything the host half needs that the Device kernel does not produce. It is copied before that
// kernel is launched, so the CPU work can overlap with it instead of queueing behind it.
struct HostRoutedFetch {
    // True when only the route ids came down: one copy, no pack kernel. The rest of the block is
    // fetched later, and only by a layer that actually has experts to compute on the host.
    bool ids_only = false;
    // ledger 105: observation only. The read-back's two halves, in ms - what the host spent
    // ISSUING the copy, and what it spent WAITING for the Device to finish everything queued ahead
    // of it. The wait is this layer's one synchronise, so it is also the point where the previous
    // layer's GEMM and the upload turns' stream-waits are drained; that is why the `route` bucket
    // of the [ffn] line is not a copy cost and has to be split.
    double ids_ms  = 0.0;
    double wait_ms = 0.0;
    std::vector<std::uint16_t> x;
    std::vector<std::uint16_t> residual;
    std::vector<std::int32_t> ids;
    std::vector<float> coefficients;
};

// port (sm_89): `packed_device`, when the caller provides it, is a device block big enough for
// the four buffers below. The pack kernel copies them into it on the stream and one transfer brings
// the whole block down, which is what turns four submissions into one.
// ledger 123: the ids read-back, split into an issue and a consume.
//
// `fetch_ids_only` below does the whole thing in one call, and the split of its cost says why that
// is wrong. At chunk 3037 the call is 15-19 ms while the transfer is 97 KiB, and the
// cudaStreamSynchronize that follows it is 0.008 ms: the time is inside cudaMemcpyAsync itself.
// That is what a pageable destination buys - the driver cannot start a DMA into pages it may have
// to page in, so it drains the stream up to the copy and then stages the bytes through its own
// bounce buffer, and the host pays both halves. At chunk 495 the same call is 5.2-5.9 ms, so the
// number tracks the GPU work the copy is queued behind, not the bytes.
//
// So the destination is pinned. The issue path now submits only TWO CUDA calls per layer: one
// cudaMemcpyAsync on the compute stream (ordered directly after the router kernel by stream
// semantics, so no router_done event record or cross-stream wait is needed) and one
// cudaEventRecord(landed, compute) after it. The consumer waits on landed and nothing else: it
// does not call cudaStreamSynchronize(compute), it does not drain the compute stream, it does not
// look at the upload turns and it does not touch the arena's in-flight guard. Capture is refused
// before any call (cudaStreamIsCapturing), so the caller takes the blocking form inside capture.
// Two slots, rotated by the layer's parity, are the shape the upload turns use (ledger 104): slot
// k & 1 belongs to the layer that issued it, the other slot is free for the next issue.
struct RouteIdsPipeline {
    std::unique_ptr<PinnedHostBuffer> slot[2];
    cudaEvent_t  landed[2]   = {nullptr, nullptr};      // the copy's completion, one per slot
    std::size_t  bytes       = 0;
    std::uint32_t layer      = 0;                       // rotation counter, one per consumed layer
    int          pending     = -1;                      // slot holding an issued, unconsumed copy
    bool         enabled     = true;

    // The pipeline is a `static thread_local` on the engine worker thread, so this destructor runs
    // during thread exit - and by then the CUDA runtime's own thread-local state is already gone,
    // which is why cudaFreeHost returns cudaErrorDevicesUnavailable. Every run printed exactly two
    // `CUDA cleanup failed during cudaFreeHost` lines at the end of its log, one per slot. The
    // pinned buffers are small and the process is exiting: release them without freeing, the same
    // decision host_partial.h records for a thread-exit cudaFreeHost.
    ~RouteIdsPipeline() {
        for (auto& each : slot) { (void)each.release(); }
    }

    void build(std::size_t want) {
        if (landed[0] == nullptr) {
            for (auto& event : landed) {
                CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
            }
        }
        if (bytes != want) {
            for (auto& each : slot) { each = std::make_unique<PinnedHostBuffer>(want); }
            bytes = want;
        }
    }

    // Issue only. Returns the host time the issue cost, or -1 when no copy was armed - a capture,
    // the switch off, a dimension that changed, or a previous copy nobody consumed - and the caller
    // then takes the blocking form.
    double issue(const Tensor& ids, cudaStream_t compute) {
        static const bool ids_timing = [] {
            return std::getenv("NINFER_ROUTE_IDS_TIMING") != nullptr ||
                   std::getenv("NINFER_ROUTE_SPLIT") != nullptr;
        }();
        if (!enabled || ids.data == nullptr || pending >= 0) { return -1.0; }
        using Clock = std::chrono::steady_clock;
        const auto t_entry = ids_timing ? Clock::now() : Clock::time_point{};
        cudaStreamCaptureStatus captured = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(compute, &captured) != cudaSuccess ||
            captured != cudaStreamCaptureStatusNone) {
            return -1.0;
        }
        const auto begin = Clock::now();
        build(static_cast<std::size_t>(ids.ne[0]) * ids.ne[1] * sizeof(std::int32_t));
        const auto t_build = ids_timing ? Clock::now() : Clock::time_point{};
        const auto index = static_cast<int>(layer & 1U);
        // One copy + one event on the compute stream: the router kernel was the last work issued
        // on this stream, so the D2H is ordered after it without a cross-stream event/wait pair.
        core::copy_bytes(slot[index]->data(), ids.data, bytes, core::TransferDirection::DeviceToHost,
                         compute);
        const auto t_copy = ids_timing ? Clock::now() : Clock::time_point{};
        CUDA_CHECK(cudaEventRecord(landed[index], compute));
        pending = index;
        const auto end = Clock::now();
        if (ids_timing) {
            const auto ms = [](Clock::time_point a, Clock::time_point b) {
                return std::chrono::duration<double, std::milli>(b - a).count();
            };
            static std::uint64_t calls = 0;
            static double s_capture = 0.0, s_build = 0.0, s_copy = 0.0, s_event = 0.0, s_total = 0.0;
            s_capture += ms(t_entry, begin);
            s_build += ms(begin, t_build);
            s_copy += ms(t_build, t_copy);
            s_event += ms(t_copy, end);
            s_total += ms(t_entry, end);
            if (++calls % 8 == 0) {
                std::fprintf(stderr,
                             "[ids-pipe] issue=%.3f ms/op | capture=%.3f build=%.3f memcpy=%.3f "
                             "event=%.3f (avg of 8)\n",
                             s_total / 8.0, s_capture / 8.0, s_build / 8.0, s_copy / 8.0,
                             s_event / 8.0);
                std::fflush(stderr);
                s_capture = s_build = s_copy = s_event = s_total = 0.0;
            }
        }
        return std::chrono::duration<double, std::milli>(end - begin).count();
    }

    // Consume. Waits for this layer's own slot and copies it into the caller's vector; false means
    // nothing was armed and the caller must read the ids the blocking way.
    bool consume(std::int32_t* destination, std::size_t count) {
        if (pending < 0) { return false; }
        const auto index = pending;
        pending          = -1;
        CUDA_CHECK(cudaEventSynchronize(landed[index]));
        std::memcpy(destination, slot[index]->data(), count * sizeof(std::int32_t));
        ++layer;
        return true;
    }

    // P1 route-sync (ledger 153): consume the slot an issue armed THIS layer, without rotating -
    // the intra-layer form issues at ffn entry (after the router, before the upload leg) so the
    // D2H overlaps the upload leg instead of waiting for the previous layer's DMA.
    bool consume_now(std::int32_t* destination, std::size_t count) {
        if (pending < 0) { return false; }
        CUDA_CHECK(cudaEventSynchronize(landed[pending]));
        std::memcpy(destination, slot[pending]->data(), count * sizeof(std::int32_t));
        pending = -1;
        return true;
    }
};

RouteIdsPipeline& route_ids_pipeline() {
    static thread_local RouteIdsPipeline pipeline;
    static thread_local bool read = false;
    if (!read) {
        read = true;
        // ledger 123: default on, so the same binary can A/B it with NINFER_ROUTE_IDS_PREFETCH=0
        // against the blocking read-back it replaces.
        const char* const value = std::getenv("NINFER_ROUTE_IDS_PREFETCH");
        pipeline.enabled        = value == nullptr || value[0] != '0';
    }
    return pipeline;
}

// port (sm_89): the ids alone, in one submission. The full read-back packages x, residual, the ids
// and the coefficients into one block and brings them down in one transfer - but that is a kernel
// launch plus a copy, and on this driver a submission costs tens of microseconds. A layer whose
// experts are all resident needs none of x, residual or coefficients: it needs the 32 ids and
// nothing else. So the cheap shape is one cudaMemcpyAsync straight out of the route tensor, and the
// expensive shape is only paid by a layer that turns out to have work for the host half.
HostRoutedFetch fetch_ids_only(const ops::ExpertRoutes& routes, cudaStream_t stream) {
    const auto top_k    = routes.ids.ne[0];
    const auto tokens   = routes.ids.ne[1];
    HostRoutedFetch fetch;
    fetch.ids_only = true;
    fetch.ids.resize(static_cast<std::size_t>(top_k) * tokens);
    // V10-12: the direction is an argument, not a cudaMemcpyKind a reader has to decode. The probe
    // read-backs below use core::try_copy_bytes, which is the same call with the outcome reported.
    // ledger 105: the two halves are stamped so the caller can say how much of `route` is the copy
    // and how much is the drain behind it. Nothing here waits that did not wait before.
    const auto fetch_begin = std::chrono::steady_clock::now();
    if (std::getenv("NINFER_O1_GRAPH") != nullptr) {
        cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
        (void)cudaStreamIsCapturing(stream, &capture_status);
        if (capture_status != cudaStreamCaptureStatusNone) {
            static int shown = 0;
            if (shown++ < 4) {
                std::fprintf(stderr,
                             "[o1cap] fetch_ids_only while capturing: o1_armed=%d top_k=%d tokens=%d\n",
                             int(o1_skip_armed()), int(top_k), int(tokens));
                std::fflush(stderr);
            }
        }
    }
    core::copy_bytes(fetch.ids.data(), routes.ids.data, fetch.ids.size() * sizeof(std::int32_t),
                     core::TransferDirection::DeviceToHost, stream);
    const auto fetch_issued = std::chrono::steady_clock::now();
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto fetch_done = std::chrono::steady_clock::now();
    fetch.ids_ms  = std::chrono::duration<double, std::milli>(fetch_issued - fetch_begin).count();
    fetch.wait_ms = std::chrono::duration<double, std::milli>(fetch_done - fetch_issued).count();
    return fetch;
}

// ledger 123: the consume half of the split read-back. `issued_ms` is what the issue already cost
// (negative when nothing was armed); the wait below is this layer's slot and nothing else, so the
// `wait` it reports is the DMA plus whatever the router still had to finish - not the drain of the
// compute stream, the upload turns or the arena guard, which is what the blocking form pays.
HostRoutedFetch fetch_ids_pipelined(const ops::ExpertRoutes& routes, cudaStream_t stream,
                                    double issued_ms) {
    if (issued_ms < 0.0) { return fetch_ids_only(routes, stream); }
    const auto top_k  = routes.ids.ne[0];
    const auto tokens = routes.ids.ne[1];
    HostRoutedFetch fetch;
    fetch.ids_only = true;
    fetch.ids.resize(static_cast<std::size_t>(top_k) * tokens);
    const auto begin = std::chrono::steady_clock::now();
    if (!route_ids_pipeline().consume(fetch.ids.data(), fetch.ids.size())) {
        return fetch_ids_only(routes, stream);
    }
    fetch.ids_ms  = issued_ms;
    fetch.wait_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin)
                        .count();
    return fetch;
}

HostRoutedFetch fetch_host_routed(const Tensor& hidden, const ops::ExpertRoutes& routes,
                                  const Tensor& residual, cudaStream_t stream,
                                  void* packed_device) {
    const auto cols   = hidden.ne[0];
    const auto tokens = hidden.ne[1];
    const auto top_k  = routes.ids.ne[0];
    HostRoutedFetch fetch;
    fetch.x.resize(static_cast<std::size_t>(cols) * tokens);
    fetch.residual.resize(static_cast<std::size_t>(cols) * tokens);
    fetch.ids.resize(static_cast<std::size_t>(top_k) * tokens);
    fetch.coefficients.resize(static_cast<std::size_t>(top_k) * tokens);
    // The transfer itself, per token: decode speed is too noisy on this box to resolve a few
    // tenths of a millisecond, and this line is what a change here has to move.
    const auto fetch_begin = std::chrono::steady_clock::now();
    if (packed_device != nullptr) {
        const auto x_bytes    = fetch.x.size() * sizeof(std::uint16_t);
        const auto res_bytes  = fetch.residual.size() * sizeof(std::uint16_t);
        const auto ids_bytes  = fetch.ids.size() * sizeof(std::int32_t);
        const auto coef_bytes = fetch.coefficients.size() * sizeof(float);
        ops::moe_pack_host_fetch(hidden.data, residual.data, routes.ids.data,
                                 routes.coefficients.data, static_cast<int>(fetch.x.size()),
                                 static_cast<int>(fetch.ids.size()), packed_device, stream);
        const auto total = ops::moe_pack_host_fetch_bytes(x_bytes, res_bytes, ids_bytes, coef_bytes);
        // One host block, sliced back into the fields the rest of the path already uses. Same
        // alignment the pack kernel uses (16 bytes), so the slices land where it wrote them.
        static thread_local std::vector<std::byte> staging;
        staging.resize(total);
        core::copy_bytes(staging.data(), packed_device, total, core::TransferDirection::DeviceToHost,
                         stream);
        // port (sm_89): polling cudaStreamQuery instead of blocking on the stream was measured and
        // changed nothing (fetch 0.072-0.075 ms/layer either way, decode 152.9 vs 152.9 at 16 GiB).
        // The 10 KiB copy itself is ~3 us at 3 GB/s, so the cost is not the bytes and not the wait
        // primitive: it is the round trip to observe device progress at all. Removing it needs the
        // host to stop observing - a device-side decision, or a speculative run replayed at the
        // token boundary - not a cheaper way to wait.
        // Split the wait in two: what the host spent *issuing* the read-back, and what it spent
        // waiting for the Device to finish everything queued ahead of it. Only the first part is
        // overhead that removing the round trip could save; the second is work the layer needs
        // anyway (1x.4s).
        const double issue_us = std::chrono::duration<double, std::micro>(
                                    std::chrono::steady_clock::now() - fetch_begin)
                                    .count();
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const double wait_us = std::chrono::duration<double, std::micro>(
                                   std::chrono::steady_clock::now() - fetch_begin)
                                   .count() - issue_us;
        // ledger 105: the same two halves as fetch_ids_only, for the form that moves all four
        // buffers. `issue` here is the pack kernel plus the one block copy.
        fetch.ids_ms  = issue_us / 1000.0;
        fetch.wait_ms = wait_us / 1000.0;
        if (std::getenv("NINFER_SPLIT_TIMING") != nullptr) {
            static double acc_issue = 0.0, acc_wait = 0.0;
            static std::uint64_t calls = 0;
            acc_issue += issue_us;
            acc_wait += wait_us;
            if (++calls % 40 == 0) {
                std::fprintf(stderr, "[fetch-split] issue=%.1fus wait=%.1fus\n", acc_issue / 40.0,
                             acc_wait / 40.0);
                std::fflush(stderr);
                acc_issue = 0.0;
                acc_wait = 0.0;
            }
        }
        const auto align16 = [](std::size_t value) { return (value + 15U) & ~std::size_t{15}; };
        const auto off_res  = align16(x_bytes);
        const auto off_ids  = align16(off_res + res_bytes);
        const auto off_coef = align16(off_ids + ids_bytes);
        std::memcpy(fetch.x.data(), staging.data(), x_bytes);
        std::memcpy(fetch.residual.data(), staging.data() + off_res, res_bytes);
        std::memcpy(fetch.ids.data(), staging.data() + off_ids, ids_bytes);
        std::memcpy(fetch.coefficients.data(), staging.data() + off_coef, coef_bytes);
        if (std::getenv("NINFER_SPLIT_TIMING") != nullptr) {
            static double accumulated_ms = 0.0;
            static std::uint64_t calls   = 0;
            const auto fetch_ms          = std::chrono::duration<double, std::milli>(
                                               std::chrono::steady_clock::now() - fetch_begin)
                                               .count();
            accumulated_ms += fetch_ms;
            timeline().fetch += fetch_ms;
            if (++calls % 40 == 0) {
                std::fprintf(stderr, "[fetch] %.2fms per token\n", accumulated_ms);
                accumulated_ms = 0.0;
            }
        }
        return fetch;
    }
    // port (sm_89): four independent transfers. cudaMemcpyBatchAsync (CUDA 13, with the 13.4
    // cudaMemcpyFlagPreferOverlapWithCompute hint) merges them into one submission and measured
    // 5.77/5.83 ms per token against 5.66/5.73 for the four calls: the cost is the synchronise at
    // the end, not the submission count, so the batch form was reverted rather than kept.
    // port (sm_89): four independent transfers, one submission. cudaMemcpyBatchAsync (CUDA 13)
    // takes the whole list at once, which removes three WDDM submissions per layer - and a split
    // token makes forty of them. The copies are independent, so the batch's unspecified internal
    // order does not matter. NINFER_DMA_BATCH=0 keeps the per-copy form for A/B.
    static const bool batched = std::getenv("NINFER_DMA_BATCH") == nullptr;
    if (batched) {
        void* destinations[4] = {fetch.x.data(), fetch.residual.data(), fetch.ids.data(),
                                 fetch.coefficients.data()};
        const void* sources[4] = {hidden.data, residual.data, routes.ids.data,
                                  routes.coefficients.data};
        const std::size_t sizes[4] = {fetch.x.size() * sizeof(std::uint16_t),
                                      fetch.residual.size() * sizeof(std::uint16_t),
                                      fetch.ids.size() * sizeof(std::int32_t),
                                      fetch.coefficients.size() * sizeof(float)};
        // Every copy must name a source access order - the sources are device buffers the kernels
        // above wrote on this stream, so they are read in stream order - and the 13.4 flag asks the
        // driver to overlap the transfers with compute.
        cudaMemcpyAttributes attributes{};
        attributes.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
        attributes.flags          = cudaMemcpyFlagPreferOverlapWithCompute;
        std::size_t attribute_index = 0;
        CUDA_CHECK(cudaMemcpyBatchAsync(destinations, sources, sizes, 4, &attributes,
                                        &attribute_index, 1, stream));
    } else {
        core::copy_bytes(fetch.x.data(), hidden.data, fetch.x.size() * sizeof(std::uint16_t),
                         core::TransferDirection::DeviceToHost, stream);
        core::copy_bytes(fetch.residual.data(), residual.data,
                         fetch.residual.size() * sizeof(std::uint16_t),
                         core::TransferDirection::DeviceToHost, stream);
        core::copy_bytes(fetch.ids.data(), routes.ids.data, fetch.ids.size() * sizeof(std::int32_t),
                         core::TransferDirection::DeviceToHost, stream);
        core::copy_bytes(fetch.coefficients.data(), routes.coefficients.data,
                         fetch.coefficients.size() * sizeof(float),
                         core::TransferDirection::DeviceToHost, stream);
    }
    // ledger 105: the two halves, same shape as fetch_ids_only. Here `ids` is the whole read-back:
    // the pack kernel plus one block copy, or four batched copies.
    const auto copies_issued = std::chrono::steady_clock::now();
    CUDA_CHECK(cudaStreamSynchronize(stream));
    fetch.ids_ms  = std::chrono::duration<double, std::milli>(copies_issued - fetch_begin).count();
    fetch.wait_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                             copies_issued)
                        .count();
    if (std::getenv("NINFER_SPLIT_TIMING") != nullptr) {
        static double accumulated = 0.0;
        static std::uint64_t calls = 0;
        const auto fetch_ms        = std::chrono::duration<double, std::milli>(
                                         std::chrono::steady_clock::now() - fetch_begin)
                                         .count();
        accumulated += fetch_ms;
        timeline().fetch += fetch_ms;
        if (++calls % 40 == 0) {
            std::fprintf(stderr, "[fetch] %.2fms per token\n", accumulated);
            accumulated = 0.0;
        }
    }
    return fetch;
}

// port (sm_89): the second phase of a two-part read-back, and the reason the split layer no longer
// pays for a transfer it does not use. Phase one (fetch_ids_only) brings down the 32 route ids and
// synchronises, because ensure() needs them on the host to decide the placement. This phase brings
// down the rest - x, the residual the layer arrived with, and the route coefficients - and it is
// called only by a layer whose placement turned out to have routes on the CPU half. A layer whose
// routes all land on the Device stops after phase one: it moves 32 bytes and one pack kernel's
// worth of submissions less than the single-shot form did.
//
// The ordering constraint is the one that makes the single-shot form sit where it sits, and it holds
// here for the same reason: the residual copy has to be enqueued before any kernel that can write
// the residual, because the host half folds its term into the value the layer ARRIVED with. Both
// call sites are before the Device half's kernels on the same stream - the refused-placement branch
// launches the shared term afterwards, the split branch launches the masked routed term afterwards -
// so stream order is what enforces it, and moving a call below either launch would read a
// half-written residual. That was measured: moving the whole read-back below ensure() (rather than
// splitting this call) reproduced a different golden sequence.
//
// The pack kernel is the single-shot one, unchanged, and deliberately so: it writes all four slices
// and the ids slot it fills is 32 bytes nobody reads here. A three-slice kernel would be a second
// thing to keep in step with the layout moe_pack_host_fetch_bytes describes.
void fetch_host_routed_rest(HostRoutedFetch& fetch, const Tensor& hidden, const Tensor& residual,
                            const ops::ExpertRoutes& routes, cudaStream_t stream,
                            void* packed_device) {
    const auto cols        = hidden.ne[0];
    const auto tokens      = hidden.ne[1];
    const auto top_k       = routes.ids.ne[0];
    const auto fetch_begin = std::chrono::steady_clock::now();
    fetch.x.resize(static_cast<std::size_t>(cols) * tokens);
    fetch.residual.resize(static_cast<std::size_t>(cols) * tokens);
    fetch.coefficients.resize(static_cast<std::size_t>(top_k) * tokens);
    const auto x_bytes    = fetch.x.size() * sizeof(std::uint16_t);
    const auto res_bytes  = fetch.residual.size() * sizeof(std::uint16_t);
    const auto ids_bytes  = fetch.ids.size() * sizeof(std::int32_t);
    const auto coef_bytes = fetch.coefficients.size() * sizeof(float);
    const auto align16    = [](std::size_t value) { return (value + 15U) & ~std::size_t{15}; };
    const auto off_res    = align16(x_bytes);
    const auto off_coef   = align16(align16(off_res + res_bytes) + ids_bytes);
    if (packed_device != nullptr) {
        ops::moe_pack_host_fetch(hidden.data, residual.data, routes.ids.data,
                                 routes.coefficients.data, static_cast<int>(fetch.x.size()),
                                 static_cast<int>(fetch.ids.size()), packed_device, stream);
        const auto total = ops::moe_pack_host_fetch_bytes(x_bytes, res_bytes, ids_bytes, coef_bytes);
        static thread_local std::vector<std::byte> staging;
        staging.resize(total);
        core::copy_bytes(staging.data(), packed_device, total, core::TransferDirection::DeviceToHost,
                         stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::memcpy(fetch.x.data(), staging.data(), x_bytes);
        std::memcpy(fetch.residual.data(), staging.data() + off_res, res_bytes);
        std::memcpy(fetch.coefficients.data(), staging.data() + off_coef, coef_bytes);
    } else {
        core::copy_bytes(fetch.x.data(), hidden.data, x_bytes,
                         core::TransferDirection::DeviceToHost, stream);
        core::copy_bytes(fetch.residual.data(), residual.data, res_bytes,
                         core::TransferDirection::DeviceToHost, stream);
        core::copy_bytes(fetch.coefficients.data(), routes.coefficients.data, coef_bytes,
                         core::TransferDirection::DeviceToHost, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    fetch.ids_only = false;
    if (std::getenv("NINFER_SPLIT_TIMING") != nullptr) {
        static double accumulated = 0.0;
        static std::uint64_t calls = 0;
        const auto fetch_ms        = std::chrono::duration<double, std::milli>(
                                         std::chrono::steady_clock::now() - fetch_begin)
                                         .count();
        accumulated += fetch_ms;
        timeline().fetch += fetch_ms;
        if (++calls % 40 == 0) {
            std::fprintf(stderr, "[fetch2] %.2fms per token\n", accumulated);
            std::fflush(stderr);
            accumulated = 0.0;
        }
    }
}

void host_routed_ffn(const HostRoutedFetch& fetch, const RoutedMoeParameters& moe,
                     const ops::ExpertSubset& subset, const Tensor& gpu_term, Tensor& residual,
                     DeviceExecutionView execution, void* host_term_device) {
    auto* host = moe.stream->host();
    if (host == nullptr) { throw std::runtime_error("host routed ffn: no host tier"); }
    const auto cols   = residual.ne[0];
    const auto tokens = residual.ne[1];
    const auto top_k  = moe.profile.routed.top_k;
    const auto stream = execution.stream;

    static CpuTopology topology;
    // port (sm_89): the CPU half is the whole cost of a split layer, so give it every physical
    // core the machine has instead of a fixed team of eight. A 24-core part was leaving two
    // thirds of its throughput unused.
    // port (sm_89): Strata sizes its expert pool as `p_cores - 1` and lets the host thread keep the
    // last core, because the thread that drives the GPU has to run somewhere. We hand the team every
    // physical core and leave the driver to fight the spinners for the last one, which is a
    // plausible reason the per-layer cost has a 5 ms tail on a 23 ms median. NINFER_CPU_TEAM_SIZE
    // makes the trade measurable instead of a guess.
    static const auto cpu_team = [] {
        const auto selectable = cpu_worker_order(topology.info(), false).size();
        const char* value = std::getenv("NINFER_CPU_TEAM_SIZE");
        if (value != nullptr && *value != '\0') {
            const auto wanted = static_cast<std::size_t>(std::strtoul(value, nullptr, 10));
            return std::max<std::size_t>(1, std::min(wanted, selectable));
        }
        return std::max<std::size_t>(1, selectable);
    }();
    static CpuExecutor executor(topology,
                                plan_cpu_team(topology.info(), static_cast<std::uint32_t>(cpu_team)));
    // port (sm_89): the team is the cost of a split layer, not the kernel. With one or two experts
    // a layer, 24 workers spend more time waking each other than computing: measured per token at a
    // 480 MiB pool, 24 workers 38.9 ms of `cpu` against 13.0 ms for a team of four, and decode 9.7
    // against 17.6 tok/s. So small work runs on a small team, wide work keeps the full one.
    static constexpr std::size_t kSmallTeam    = 4;
    static constexpr std::size_t kSmallExperts = 4;
    static CpuExecutor small_executor(
        topology, plan_cpu_team(topology.info(),
                                static_cast<std::uint32_t>(std::min(kSmallTeam, cpu_team))));
    const auto cpu       = executor.execution_view();
    const auto cpu_small = small_executor.execution_view();
    // port (sm_89): the split path calls this collective once per layer, and a parked team costs a
    // wake plus two barrier turns each time. The bench that runs the same collective back to back
    // measures 0.05 ms per expert while the engine pays 0.15-0.3, and the difference is the wake,
    // not the arithmetic. NINFER_CPU_TEAM_ACTIVE keeps the workers polling across layers.
    static std::optional<CpuExecutionView::ActiveScope> sticky_team;
    if (std::getenv("NINFER_CPU_TEAM_ACTIVE") != nullptr && !sticky_team) {
        sticky_team.emplace(cpu.keep_active());
    }

    std::vector<float> host_out(static_cast<std::size_t>(cols) * tokens);
    std::vector<float> host_gpu(static_cast<std::size_t>(cols) * tokens);

    Tensor x_cpu(const_cast<std::uint16_t*>(fetch.x.data()), Device::cpu(), DType::BF16,
                 {cols, tokens});
    Tensor out_cpu(host_out.data(), Device::cpu(), DType::FP32, {cols, tokens});
    ops::ExpertRoutes routes_cpu{
        Tensor(const_cast<std::int32_t*>(fetch.ids.data()), Device::cpu(), DType::I32, {top_k, tokens}),
        Tensor(const_cast<float*>(fetch.coefficients.data()), Device::cpu(), DType::FP32,
               {top_k, tokens})};

    // Publish only the experts this half actually reads. Publishing the whole bank made a split
    // layer stream all 256 images from the artifact even though the CPU half routes to a subset.
    std::vector<std::int32_t> wanted;
    {
        const auto* mask = subset.kind == ops::ExpertSubsetKind::MaskZeros && subset.mask.data
                               ? static_cast<const std::int32_t*>(subset.mask.data)
                               : nullptr;
        std::vector<bool> seen(static_cast<std::size_t>(moe.stream->count()), false);
        for (std::size_t i = 0; i < fetch.ids.size(); ++i) {
            const auto expert = fetch.ids[i];
            if (expert < 0 || static_cast<std::size_t>(expert) >= seen.size()) { continue; }
            if (mask != nullptr && mask[expert] != 0) { continue; }
            if (seen[static_cast<std::size_t>(expert)]) { continue; }
            seen[static_cast<std::size_t>(expert)] = true;
            wanted.push_back(expert);
        }
    }
    const auto ensure_begin = std::chrono::steady_clock::now();
    host->ensure(ExpertBankId{moe.stream->bank_index()}, wanted, nullptr);
    const auto ensure_ms = std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - ensure_begin).count();
    const bool timing = std::getenv("NINFER_SPLIT_TIMING") != nullptr;
    // port (sm_89): NINFER_SPLIT_TIMING splits the host half into what it actually spends: the
    // CPU expert kernels, the wait for the Device term, the elementwise merge and the write-back.
    // The split path's cost is what decides whether holding experts at all beats host-only.
    //
    // port (sm_89): a split layer whose Device half covers every routed expert has nothing for this
    // half to do - `wanted` is empty and the CPU term is zero by construction. The collective still
    // used to run, and walking the mask over 256 experts per bank cost 5.7-6.5 ms a token with
    // hit=0 miss=0 in the arena statistics to show for it. Skip the workspace and the kernels when
    // there is no expert to compute; the merge below adds a zero term and rounds exactly as before.
    double cpu_ms = 0.0;
    if (!wanted.empty()) {
        const auto bytes = ops::routed_swiglu_workspace_capacity_bytes(
            moe.profile.routed, ops::ExpertSubsetKind::All, tokens, tokens);
        // The CPU kernels want a 256-byte aligned cursor; a plain vector only guarantees 16.
        std::vector<std::byte> scratch(bytes + 256);
        const auto base    = reinterpret_cast<std::uintptr_t>(scratch.data());
        const auto aligned = (256 - (base & 255)) & 255;
        MemoryArena arena(
            MemorySpan{scratch.data() + aligned, bytes, Device::cpu()});
        const auto cpu_begin = std::chrono::steady_clock::now();
        // A layer that hands the CPU a handful of experts runs on the small team; anything wider
        // keeps every core, which is what prefill and the host-only path need.
        const auto& cpu_view = wanted.size() <= kSmallExperts ? cpu_small : cpu;
        ops::routed_swiglu(x_cpu, moe.profile.routed,
                           host->experts(ExpertBankId{moe.stream->bank_index()}), routes_cpu, subset,
                           out_cpu, arena, cpu_view);
        cpu_ms = std::chrono::duration<double, std::milli>(
                     std::chrono::steady_clock::now() - cpu_begin)
                     .count();
    }
    if (std::getenv("NINFER_HOST_DEBUG")) {
        std::fprintf(stderr, "[host-x] bank=%u x0..3=%.6f %.6f %.6f %.6f\n",
                     moe.stream->bank_index(),
                     __bfloat162float(__ushort_as_bfloat16(fetch.x[0])),
                     __bfloat162float(__ushort_as_bfloat16(fetch.x[1])),
                     __bfloat162float(__ushort_as_bfloat16(fetch.x[2])),
                     __bfloat162float(__ushort_as_bfloat16(fetch.x[3])));
    }
    // The Device half was launched before this call and ran while the CPU kernels above worked.
    // The copy below is queued on the same stream, so it cannot start before that kernel finishes:
    // waiting for the copy alone is enough, and a separate stream-wide synchronise here would only
    // pay the WDDM round trip twice per layer.
    if (host_term_device != nullptr) {
        // port (sm_89): the device merges. Upload the CPU term and let one kernel write
        // `RNE_bf16(residual + host + gpu)` in place - the same accumulation order and rounding the
        // loop below uses, so the result is the same value without a read-back of the device term
        // and without a second synchronise: the next layer's read-back waits on this stream anyway.
        const auto write_begin = std::chrono::steady_clock::now();
        core::copy_bytes(host_term_device, host_out.data(), host_out.size() * sizeof(float),
                         core::TransferDirection::HostToDevice, stream);
        ops::moe_merge_host_term(host_term_device, gpu_term.data, residual.data,
                                 static_cast<int>(host_out.size()), stream);
        if (timing) {
            static std::uint64_t calls = 0;
            static double acc[2]       = {0.0, 0.0};
            const auto write_ms        = std::chrono::duration<double, std::milli>(
                                             std::chrono::steady_clock::now() - write_begin)
                                             .count();
            acc[0] += cpu_ms;
            acc[1] += write_ms;
            timeline().host_cpu += cpu_ms;
            timeline().host_write += write_ms;
            if (++calls % 40 == 0) {
                const auto& stats = host->stats();
                std::fprintf(stderr,
                             "[host] cpu=%.2fms write=%.2fms (device merge) per token; arena=%u "
                             "slots %lluKiB hit=%llu miss=%llu evict=%llu\n",
                             acc[0], acc[1], host->slot_capacity(),
                             static_cast<unsigned long long>(host->slot_bytes() >> 10),
                             static_cast<unsigned long long>(stats.hits),
                             static_cast<unsigned long long>(stats.misses),
                             static_cast<unsigned long long>(stats.evictions));
                acc[0] = acc[1] = 0.0;
            }
        }
        return;
    }
    const auto join_begin = std::chrono::steady_clock::now();
    core::copy_bytes(host_gpu.data(), gpu_term.data, host_gpu.size() * sizeof(float),
                     core::TransferDirection::DeviceToHost, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto join_ms = std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - join_begin).count();
    const auto merge_begin = std::chrono::steady_clock::now();
    std::vector<std::uint16_t> packed(host_out.size());
    for (std::size_t i = 0; i < host_out.size(); ++i) {
        // The device epilogue starts from the BF16 residual and folds the routed and shared
        // contributions into that FP32 accumulator, so keep the same order here.
        const float sum = (__bfloat162float(__ushort_as_bfloat16(fetch.residual[i])) + host_out[i]) +
                          host_gpu[i];
        std::uint32_t bits = 0;
        std::memcpy(&bits, &sum, sizeof(bits));
        // Round to nearest even, the same rule __float2bfloat16_rn applies; truncating biases
        // every layer downward and compounds over the stack.
        const std::uint32_t lsb = (bits >> 16) & 1u;
        bits += 0x7fffu + lsb;
        packed[i] = static_cast<std::uint16_t>(bits >> 16);
    }
    const auto merge_ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - merge_begin).count();
    const auto write_begin = std::chrono::steady_clock::now();
    core::copy_bytes(residual.data, packed.data(), packed.size() * sizeof(std::uint16_t),
                     core::TransferDirection::HostToDevice, stream);
    if (timing) {
        static std::uint64_t calls = 0;
        static double acc[5]       = {0.0, 0.0, 0.0, 0.0, 0.0};
        acc[0] += cpu_ms;
        acc[1] += join_ms;
        acc[2] += merge_ms;
        acc[3] += std::chrono::duration<double, std::milli>(
                      std::chrono::steady_clock::now() - write_begin).count();
        acc[4] += ensure_ms;
        if (++calls % 40 == 0) {
            const auto& stats = host->stats();
            std::fprintf(stderr,
                         "[host] cpu=%.2fms join=%.2fms merge=%.2fms write=%.2fms ensure=%.2fms "
                         "per token; arena=%u slots %lluKiB hit=%llu miss=%llu evict=%llu\n",
                         acc[0], acc[1], acc[2], acc[3], acc[4], host->slot_capacity(),
                         static_cast<unsigned long long>(host->slot_bytes() >> 10),
                         static_cast<unsigned long long>(stats.hits),
                         static_cast<unsigned long long>(stats.misses),
                         static_cast<unsigned long long>(stats.evictions));
            for (double& value : acc) { value = 0.0; }
        }
    }
    if (std::getenv("NINFER_HOST_DEBUG")) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        // residual is BF16, so print the packed words rather than reinterpreting them as FP32.
        double sum = 0.0, square = 0.0;
        for (const auto word : packed) {
            const double value = __bfloat162float(__ushort_as_bfloat16(word));
            sum += value;
            square += value * value;
        }
        std::fprintf(stderr, "[host-residual] bank=%u r0..3=%.6f %.6f %.6f %.6f sum=%.9f sq=%.9f\n",
                     moe.stream->bank_index(),
                     __bfloat162float(__ushort_as_bfloat16(packed[0])),
                     __bfloat162float(__ushort_as_bfloat16(packed[1])),
                     __bfloat162float(__ushort_as_bfloat16(packed[2])),
                     __bfloat162float(__ushort_as_bfloat16(packed[3])), sum, square);
    }
}

namespace {

// port (sm_89): one layer in forty carries a pair of events, so the layer budget can be split into
// "the expert tier" and "everything else" (attention, norms, head) without paying a synchronise per
// layer. NINFER_STAGE_TIMING prints the sampled layer's device time once per token.
class StageSample {
public:
    // port (sm_89): these three calls used to discard their status with `(void)`. At a 19,352 MiB
    // pool one of them fails with cudaErrorInvalidValue and the first check that asks - the routing
    // launch forty kernels later - reports it, which is why a full-residency run looked like a
    // routing bug. A discarded failure is not free: it is a failing call nobody can see.
    static void note(const char* what, cudaError_t status) {
        if (status == cudaSuccess) { return; }
        static std::uint64_t shown = 0;
        if (std::getenv("NINFER_DEBUG_LATCH") != nullptr && shown++ < 8) {
            std::fprintf(stderr, "[latch] stage sample %s: %s\n", what, cudaGetErrorString(status));
            std::fflush(stderr);
        }
    }

    explicit StageSample(cudaStream_t stream) : stream_(stream) {
        auto& s = state();
        if (!s.enabled) { return; }
        // port (sm_89): nothing in here is legal inside a graph capture, and at a 19,352 MiB pool the
        // whole round IS captured. Recorded under capture, an event never reaches the stream, so the
        // next sample's cudaEventElapsedTime answers cudaErrorInvalidValue - which the (void) above
        // used to swallow, and which the first check that asked, the routing launch forty kernels
        // later, then reported as a routing failure. Sampling is skipped instead of broken: the panel
        // says once why it has no numbers.
        cudaStreamCaptureStatus capturing = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream_, &capturing) == cudaSuccess &&
            capturing != cudaStreamCaptureStatusNone) {
            static bool told = false;
            if (!told) {
                told = true;
                std::fprintf(stderr,
                             "[stage] expert tier sampling off: the round is inside a CUDA graph "
                             "capture (events do not land on a captured stream)\n");
                std::fflush(stderr);
            }
            return;
        }
        if (!s.created) {
            note("create begin", cudaEventCreate(&s.begin));
            note("create end", cudaEventCreate(&s.end));
            s.created = true;
        }
        if (s.calls % 40 != 20) { return; }
        // Read the previous sample here: it completed long ago, so this costs no synchronise. The
        // alternative - waiting inside the destructor - blocks the host for a layer and inflated the
        // sampled layer by ~40% when it was tried.
        if (s.pending) {
            float ms = 0.0F;
            static std::uint64_t samples_seen = 0, failures = 0;
            const cudaError_t status = cudaEventElapsedTime(&ms, s.begin, s.end);
            ++samples_seen;
            if (status != cudaSuccess) {
                // Cannot happen once the capture check above is in place; kept because the previous
                // version of this line is why a full-residency run reported a routing failure. If it
                // ever prints, the capture check missed a path and that is worth knowing.
                ++failures;
                if (failures <= 4) {
                    std::fprintf(stderr,
                                 "[stage] expert tier sample dropped: %s (sample #%llu of %llu)\n",
                                 cudaGetErrorString(status),
                                 static_cast<unsigned long long>(failures),
                                 static_cast<unsigned long long>(samples_seen));
                    std::fflush(stderr);
                }
                ms = 0.0F;
            }
            s.sum += ms;
            s.pending = false;
            if (++s.samples % 16 == 0) {
                const double per_layer = s.sum / static_cast<double>(s.samples);
                std::fprintf(stderr,
                             "[stage] expert tier %.3f ms/layer  (x40 = %.2f ms/token)\n", per_layer,
                             per_layer * 40.0);
                s.sum     = 0.0;
                s.samples = 0;
            }
        }
        note("record begin", cudaEventRecord(s.begin, stream_));
        armed_ = true;
    }
    ~StageSample() {
        if (!armed_) { return; }
        note("record end", cudaEventRecord(state().end, stream_));
        state().pending = true;
    }

    // `state()` and the name counter are used by the caller, so they stay public.
    struct State {
        bool enabled = std::getenv("NINFER_STAGE_TIMING") != nullptr;
        bool created = false;
        bool pending = false;
        cudaEvent_t begin{}, end{};
        double sum          = 0.0;
        std::uint64_t calls = 0, samples = 0;
    };
    static State& state() {
        static State s;
        return s;
    }

private:
    cudaStream_t stream_;
    bool armed_ = false;
};

// port (sm_89): one CUDA graph per expert bank, covering the device half of a split layer.
//
// A layer's device work is a fixed sequence of kernel launches whose only varying inputs are device
// buffers: the routes the router just wrote, the offset/mask table, the hidden rows and the output
// row. The offsets and the mask are what a capture bakes in, so the key is their hash plus the
// addresses of every buffer the kernels touch - anything else changing would silently replay against
// stale memory. When the set changes (spill taking a different set of experts this step, a new
// generation, a different workspace slot) the key changes and the graph is rebuilt once.
//
// NINFER_LAYER_GRAPH=1 enables it; the whole-token graph is a different mechanism and stays off here.
class LayerGraphs {
public:
    static LayerGraphs& instance() {
        static LayerGraphs graphs;
        return graphs;
    }

    [[nodiscard]] bool enabled() const noexcept { return enabled_; }
    // The controller owns this decision: the measurement says capture is neutral on this machine,
    // not that it is forbidden. NINFER_LAYER_GRAPH=0 remains the hard off for a bisect.
    void set_enabled(bool on) noexcept { enabled_ = on; }

    // port (sm_89), resize safety: a captured exec bakes the offset-table addresses the kernels
    // read, and ExpertCache::resize moves the layout (it bumps every generation and may hand
    // segments back to the driver - expert_cache.cpp's own comment calls a stale table an
    // illegal address waiting to happen). Dropping the captures after a resize is the only way
    // a replay can never run against a table the pool no longer serves. Called by the engine's
    // resize path; a later layer simply captures fresh, as it did the first time.
    void discard_all() noexcept {
        for (auto& bank : entries_) {
            for (auto& entry : bank) {
                if (entry.exec != nullptr) { (void)cudaGraphExecDestroy(entry.exec); }
                entry.exec = nullptr;
                entry.key  = 0;
            }
        }
        evict_cursor_ = 0;
    }

    // Replays the recorded work, or records it on the first call for this key.
    //
    // A bank needs more than one entry: the step's workspace rotates through a small set of buffers
    // (measured: three distinct pointer sets cycling), so a single entry per bank re-captures on
    // every token and reports replays=0. Four entries make the rotation a hit. The key still names
    // the buffers, so a genuinely new set is still a new capture.
    static constexpr std::size_t kEntriesPerBank = 4;
    void run(std::uint32_t bank, std::uint64_t key, cudaStream_t stream,
             const std::function<void()>& work) {
        auto& entries = entries_[bank % entries_.size()];
        for (auto& entry : entries) {
            if (entry.exec != nullptr && entry.key == key) {
                (void)cudaGraphLaunch(entry.exec, stream);
                ++replays_;
                return;
            }
        }
        Entry* slot = nullptr;
        for (auto& entry : entries) {
            if (entry.exec == nullptr) { slot = &entry; break; }
        }
        if (slot == nullptr) {
            slot = &entries[evict_cursor_++ % entries.size()];
            (void)cudaGraphExecDestroy(slot->exec);
            slot->exec = nullptr;
        }
        (void)cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
        work();
        cudaGraph_t graph = nullptr;
        const auto captured = cudaStreamEndCapture(stream, &graph);
        if (captured != cudaSuccess || graph == nullptr) {
            // Nothing to fall back to here: the work was recorded, not executed.
            work();
            return;
        }
        if (cudaGraphInstantiate(&slot->exec, graph, nullptr, nullptr, 0) != cudaSuccess) {
            slot->exec = nullptr;
            (void)cudaGraphDestroy(graph);
            work();
            return;
        }
        (void)cudaGraphDestroy(graph);
        slot->key = key;
        ++captures_;
        (void)cudaGraphLaunch(slot->exec, stream);
    }

    void report() {
        if (!enabled_) { return; }
        std::fprintf(stderr, "[layer-graph] captures=%llu replays=%llu\n",
                     static_cast<unsigned long long>(captures_),
                     static_cast<unsigned long long>(replays_));
        captures_ = replays_ = 0;
    }

    ~LayerGraphs() {
        for (auto& bank : entries_) {
            for (auto& entry : bank) {
                if (entry.exec != nullptr) { (void)cudaGraphExecDestroy(entry.exec); }
            }
        }
    }

private:
    struct Entry {
        cudaGraphExec_t exec = nullptr;
        std::uint64_t key    = 0;
    };
    LayerGraphs() : enabled_([] {
        const char* value = std::getenv("NINFER_LAYER_GRAPH");
        // Default on: 96 tokens interleaved measured 5.63/5.61 s with the graph and 5.63/5.61 s
        // without it - neutral, not harmful. A run that wants the old behaviour sets =0.
        return value == nullptr || value[0] != '0';
    }()) {
        for (auto& bank : entries_) { bank.resize(kEntriesPerBank); }
        std::fprintf(stderr, "[layer-graph] enabled=%d\n", int(enabled_));
        std::fflush(stderr);
    }
    std::array<std::vector<Entry>, 40> entries_;
    std::size_t evict_cursor_ = 0;
    bool enabled_          = false;
    std::uint64_t captures_ = 0;
    std::uint64_t replays_  = 0;
};

} // namespace

// Q68b in the form the plan describes: at the END of layer L, score layer L+1's router against the
// residual L has just produced, and hand the answer to L+1's stream.
//
// The earlier form scored L's own router against L-1's residual and handed the answer to L's own
// stream - a prediction for the layer that had just finished, which nothing downstream could use (the
// VRAM prediction region built on it measured 0.9% of placements ever routed). Scoring forward is
// also the cheaper question: the residual exists either way, and only the router rows differ.
bool predict_enabled() {
    const char* v = std::getenv("NINFER_PREFETCH_PREDICT");
    if (v != nullptr && *v != '\0') { return std::strtol(v, nullptr, 10) != 0; }
    return ninfer::prediction_residual_auto();
}

// P2: which signal names the experts to prefetch. One spelling, one default:
//
//   residual  the next layer's router applied to the residual this layer just produced (the S3 source,
//             and the default - a run that sets nothing measures what was measured before);
//   prev      the next layer's own routes from the previous step (ExpertStream::stage_history). No
//             kernel, no Device signal, and the only one that can be filled a layer early;
//   mtp       the MTP candidate head. NOT AVAILABLE on this artifact: the 125B e2 stream carries no
//             MTP block, and the routing parameters have no probe for one, so this name selects
//             nothing and says so once instead of silently falling back to `residual`.
enum class PrefetchSignal { Residual, Previous, Mtp, Unknown };

PrefetchSignal prefetch_signal() {
    const char* v = std::getenv("NINFER_PREFETCH_SIGNAL");
    if (v == nullptr || *v == '\0') {
        return ninfer::prediction_history_auto() ? PrefetchSignal::Previous
                                                 : PrefetchSignal::Residual;
    }
    if (std::strcmp(v, "residual") == 0) { return PrefetchSignal::Residual; }
    if (std::strcmp(v, "prev") == 0) { return PrefetchSignal::Previous; }
    if (std::strcmp(v, "draft") == 0) { return PrefetchSignal::Residual; }
    if (std::strcmp(v, "mtp") == 0) { return PrefetchSignal::Mtp; }
    return PrefetchSignal::Unknown;
}

// V13 P3m: the prefill plan. A chunk's routes for the next layer are exactly the next layer's
// router scored against the residual this layer just finished - the same kernel that layer will
// run - so reading them one layer early is not a guess. The switch exists because the read-back
// costs one synchronise per layer, and whether that is paid back depends on what the host has to
// do between the two layers (attention + router launch), which is what the plan hides under.
bool prefill_plan_enabled() {
    static const bool value = [] {
        const char* v = std::getenv("NINFER_PREFILL_PLAN");
        return v != nullptr && *v != '\0' && std::strtol(v, nullptr, 10) != 0;
    }();
    return value;
}

void predict_next_layer(const Tensor& residual, const RoutedMoeParameters& next,
                        WorkspaceArena& workspace, DeviceExecutionView execution,
                        const ExpertStream* source) {
    // The trace is deliberately outside the enable check: "the switch is off" and "the guess was not
    // produced" must not look the same in a log.
    static std::uint64_t calls = 0;
    // The trace names the stream the guess is handed TO, which is L+1's - so a `bank == 0` guard would
    // only ever fire for a stream that no layer predicts into.
    const bool trace = next.stream != nullptr && next.stream->bank_index() < 4 &&
                       std::getenv("NINFER_EXPERT_TIMING") != nullptr && ++calls <= 6;
    if (!predict_enabled() && !prefill_plan_enabled()) {
        if (trace) { std::fprintf(stderr, "[pred] off (NINFER_PREFETCH_PREDICT)\n"); }
        return;
    }
    if (next.stream == nullptr) {
        if (trace) { std::fprintf(stderr, "[pred] no stream for the next layer\n"); }
        return;
    }
    // P2: the signal source. `prev` is produced and consumed entirely on the host (stage_history, called
    // from the layer boundary), so this hook has nothing to add and must not clear the set stage_history
    // installed. `mtp` has no source here at all.
    switch (prefetch_signal()) {
        case PrefetchSignal::Previous:
            if (trace) { std::fprintf(stderr, "[pred] signal=prev (host history, no kernel)\n"); }
            return;
        case PrefetchSignal::Mtp: {
            static bool said = false;
            if (!said) {
                said = true;
                std::fprintf(stderr,
                             "[pred] signal=mtp is NOT TESTED on this artifact: the 125B e2 stream "
                             "carries no MTP block (parameters.h RoutedMoeParameters has no MTP "
                             "probe), so no candidate router is reachable. Nothing is prefetched.\n");
                std::fflush(stderr);
            }
            return;
        }
        case PrefetchSignal::Unknown: {
            static bool said = false;
            if (!said) {
                said = true;
                std::fprintf(stderr,
                             "[pred] unknown NINFER_PREFETCH_SIGNAL (residual|prev|mtp); using "
                             "residual\n");
                std::fflush(stderr);
            }
            break;
        }
        case PrefetchSignal::Residual:
        default:
            break;
    }
    // A prediction is for one layer, so "this layer produced none" has to be said. A prefill chunk is
    // wider than the decode rectangle and never predicts (the caller passes no `predict_next` there),
    // and the next layer's stage_predicted would otherwise place a set that no one produced for it.
    // The old form required `ne[1] == 1`, which also switched the chain off on every DFlash2 verify
    // pass (seven draft tokens plus the anchor is `ne[1] == 8`): the speculative path had no prediction
    // source at all. The width is the guess's own width now - the router writes one row per token and
    // the hand-off carries all of them - so nothing below depends on the token count being one.
    const auto tokens = residual.ne[1];
    if (tokens <= 0) {
        if (next.stream->predicted_is_device() || !next.stream->predicted_empty()) {
            next.stream->set_predicted({});
        }
        return;
    }
    const auto& routed = next.profile.routed;
    const ops::RouteProfile route_profile{routed.ffn.hidden, routed.experts, routed.top_k};
    auto guess_ids     = workspace.alloc(DType::I32, {routed.top_k, tokens});
    auto guess_coeffs  = workspace.alloc(DType::FP32, {routed.top_k, tokens});
    auto guess_shared  = workspace.alloc(DType::FP32, {tokens});
    auto guess_scratch = workspace.alloc_bytes(stream_route_bytes(next, tokens, tokens));
    MemoryArena guess_arena(MemorySpan{guess_scratch.data, guess_scratch.bytes, execution.device()});
    ops::ExpertRoutes guessed{guess_ids, guess_coeffs};
    ops::topk_softmax_route(residual, route_profile, next.fused_control(), guessed,
                            guess_shared,
                            guess_arena, execution);
    const auto guess_count = routed.top_k * tokens;
    // V13 P3m: prefill plan form. The chunk's route list for the next layer is read back here and
    // queued into that layer's stream, so its tier read and link transfer run under its attention
    // and router instead of in front of its GEMM. The VRAM prediction region below is the decode
    // form and stays untouched.
    if (prefill_plan_enabled() && next.stream != nullptr && tokens > 64) {
        std::vector<std::int32_t> ids(static_cast<std::size_t>(guess_count));
        (void)core::try_copy_bytes(ids.data(), guess_ids.data,
                                   ids.size() * sizeof(std::int32_t),
                                   core::TransferDirection::DeviceToHost, execution.stream);
        (void)cudaStreamSynchronize(execution.stream);
        next.stream->plan_next_layer(std::span<const std::int32_t>(ids),
                                     static_cast<std::uint32_t>(tokens));
        if (trace) {
            std::fprintf(stderr, "[pred] prefill plan -> next stream, top_k=%d tokens=%d\n",
                         routed.top_k, tokens);
            std::fflush(stderr);
        }
        return;
    }
    // P1: the ring. The ids stay on the Device, an entry is written there (moe_pred_ring_write), and the
    // host drains it behind the layer's own route synchronise - so the hand-off costs one kernel and no
    // host wait. The S3 forms below stay as the A/B arms.
    if (next.stream->pred_ring_armed()) {
        const auto source_bank = source != nullptr ? source->bank_index() : 0xffffffffu;
        if (!next.stream->pred_ring_write(static_cast<const std::int32_t*>(guess_ids.data),
                                          guess_count, source_bank, source_bank,
                                          execution.stream)) {
            if (trace) {
                std::fprintf(stderr, "[pred] ring refused (top_k=%d tokens=%d); no prediction\n",
                             routed.top_k, tokens);
                std::fflush(stderr);
            }
            // A controller-selected ring must never silently drop the prediction; fall through to
            // the Device hand-off arm when this entry cannot be written.
        } else {
            if (trace) {
                std::fprintf(stderr, "[pred] bank -> next stream, top_k=%d tokens=%d ring entry\n",
                             routed.top_k, tokens);
                std::fflush(stderr);
            }
            return;
        }
    }
    // S3-1: the ids stay where they were produced. Reading them back needs a `cudaStreamSynchronize`
    // per layer, which waits for the whole layer to drain and stops the host running ahead - the
    // single reason this chain measured ~1.5 tok/s when it was last exercised (streamed_ffn). The
    // guess is handed over as a Device pointer instead; the stream copies it into a buffer it owns,
    // so the workspace arena the router wrote into may be recycled by the next layer freely, and no
    // copy crosses PCIe.
    static const bool sync_form = [] {
        // The A/B arm, and - today - the only form whose ids the host can read without a stall. Kept
        // as a switch rather than deleted because it is the reference the Device form is measured
        // against, and because the VRAM region's fill is still host-side (see S3-2 in
        // stage_predicted).
        const char* value = std::getenv("NINFER_PREDICT_SYNC");
        return value != nullptr && *value != '\0' && std::strtol(value, nullptr, 10) != 0;
    }();
    if (!sync_form) {
        if (!next.stream->set_predicted_device(
                static_cast<const std::int32_t*>(guess_ids.data), guess_count, execution.stream)) {
            if (trace) {
                std::fprintf(stderr, "[pred] Device hand-off refused (top_k=%d); no prediction\n",
                             routed.top_k);
            }
            return;
        }
        if (trace) {
            std::fprintf(stderr, "[pred] bank -> next stream, top_k=%d Device ids, no read-back\n",
                         routed.top_k);
            std::fflush(stderr);
        }
        return;
    }
    std::vector<std::int32_t> guess(static_cast<std::size_t>(guess_count));
    const std::size_t bytes = static_cast<std::size_t>(guess_count) * sizeof(std::int32_t);
    (void)core::try_copy_bytes(guess.data(), guess_ids.data, bytes,
                               core::TransferDirection::DeviceToHost, execution.stream);
    (void)cudaStreamSynchronize(execution.stream);
    next.stream->set_predicted(std::move(guess));
    if (trace) {
        std::fprintf(stderr, "[pred] bank -> next stream, top_k=%d host ids (NINFER_PREDICT_SYNC)\n",
                     routed.top_k);
        std::fflush(stderr);
    }
}

// port (sm_89): the Qwen4Exp form's capacity, sized from the same recipe split_moe_ffn() carves.
// Two things make this form different from the fused one and are therefore counted here: the
// router needs its own routing call (the fused MoE op does not exist for three banks), and the
// shared expert is a projection pair whose two I-row projections and H-row term have to be live at
// the same time as the routed term.
//
// The three shared projections run through the A16Only overload of linear(), which takes no caller
// workspace: every format this form carries (row-split Q5) has an A16 route that needs none. A
// matrix that did need an A8/A4 scratch would refuse at the call instead of over-running this
// arena.
//
// The split shape adds the four blocks a layer that cannot hold all three runs needs: the packed
// host fetch (x, residual, ids, coefficients in one copy), the FP32 Device term, the FP32 host term
// the merge reads, and the per-expert addressable mask. Whatever the subset, the routed scratch is
// the same size, so the budget takes the widest of the three shapes instead of the resident one.
[[nodiscard]] std::size_t split_moe_workspace_bytes(const RoutedMoeParameters& moe,
                                                    std::int32_t min_tokens,
                                                    std::int32_t max_tokens) {
    if (!moe.split) { throw std::invalid_argument("split MoE layer has no split description"); }
    const auto& routed      = moe.profile.routed;
    const auto top_k        = routed.top_k;
    const auto hidden       = routed.ffn.hidden;
    const auto intermediate = routed.ffn.intermediate;
    if (top_k <= 0 || hidden <= 0 || intermediate <= 0) {
        throw std::invalid_argument("split MoE layer has an empty routed profile");
    }
    const ops::RouteProfile route_profile{hidden, routed.experts, top_k};
    WorkspaceLayoutBuilder layout;
    (void)layout.alloc(DType::I32, {top_k, max_tokens});   // route ids
    (void)layout.alloc(DType::FP32, {top_k, max_tokens});  // route coefficients
    (void)layout.alloc(DType::FP32, {max_tokens});         // shared-expert coefficient
    (void)layout.alloc_bytes(ops::topk_softmax_route_workspace_capacity_bytes(
        route_profile, min_tokens, max_tokens));
    for (const auto subset : {ops::ExpertSubsetKind::All, ops::ExpertSubsetKind::MaskOnes,
                              ops::ExpertSubsetKind::MaskZeros, ops::ExpertSubsetKind::None}) {
        (void)layout.alloc_bytes(ops::routed_swiglu_workspace_capacity_bytes(
            routed, subset, DType::BF16, ops::MoeEpilogue::AddResidual, min_tokens, max_tokens));
    }
    // Split-layer hand-off: one packed read-back, an FP32 Device term, an FP32 host term and the
    // addressable mask. Only a layer that cannot keep all three runs pays them.
    (void)layout.alloc_bytes(ops::moe_pack_host_fetch_bytes(
        static_cast<std::size_t>(hidden) * max_tokens * 2, static_cast<std::size_t>(hidden) * max_tokens * 2,
        static_cast<std::size_t>(top_k) * max_tokens * 4,
        static_cast<std::size_t>(top_k) * max_tokens * 4));
    (void)layout.alloc(DType::FP32, {hidden, max_tokens});   // Device routed term
    (void)layout.alloc(DType::FP32, {hidden, max_tokens});   // host routed term
    (void)layout.alloc_bytes(static_cast<std::size_t>(routed.experts) * sizeof(std::int32_t));
    (void)layout.alloc(DType::BF16, {intermediate, max_tokens}); // shared gate
    (void)layout.alloc(DType::BF16, {intermediate, max_tokens}); // shared up
    (void)layout.alloc(DType::BF16, {intermediate, max_tokens}); // SiLU(gate) * up
    (void)layout.alloc(DType::BF16, {hidden, max_tokens});       // shared product
    return layout.peak_bytes(256);
}

// Strata-style mapped-pinned doorbell for the split layer's CPU half (NINFER_CPU_DOORBELL=1).
//
// The default split path is synchronous on the host twice: fetch_host_routed_rest waits for the
// D2H of x/residual/ids/coefficients, and split_host_routed_ffn fills the host tier, runs the CPU
// kernel, then enqueues the H2D and the merge. This block replaces both waits with one
// stream-ordered hand-off:
//
//   stream: pack_kernel -> doorbell_signal_kernel(in_flag, gen) -> ...Device half...
//           -> cuStreamWaitValue32(out_flag, gen) -> moe_merge_host_term(mapped host_out, ...)
//   host:   one service thread waits for in_flag, fills the host tier, runs the CPU kernel into
//           the mapped host_out plane and stores out_flag.
//
// Slots are allocated once per shape (grown when a larger layer arrives; old blocks are kept
// because the service thread may still be reading them). Nothing is entered unless the switch is
// on, so the default path is untouched.
class CpuDoorbellRuntime {
public:
    struct Ticket {
        int slot = -1;
        std::uint32_t gen = 0;
        CUdeviceptr out_dev = 0;
        CUdeviceptr out_flag_dev = 0;
        double issue_us = 0.0;
    };

    static CpuDoorbellRuntime*& created_runtime_slot() noexcept {
        static CpuDoorbellRuntime* runtime = nullptr;
        return runtime;
    }

    static CpuDoorbellRuntime& instance() {
        // Process-lifetime object: leaking the runtime keeps its service thread and the CpuExecutor
        // teams out of static-destruction order against the CUDA context at exit. The graph
        // workers are stopped explicitly before Program/ExpertStream teardown and restarted on the
        // next use (a later Engine in the same process).
        static CpuDoorbellRuntime* runtime = [] {
            auto* created = new CpuDoorbellRuntime();
            created_runtime_slot() = created;
            return created;
        }();
        runtime->ensure_graph_workers();
        return *runtime;
    }

    static void shutdown_graph_workers_if_created() noexcept {
        auto* runtime = created_runtime_slot();
        if (runtime != nullptr) { runtime->stop_graph_workers(); }
    }

    [[nodiscard]] Ticket begin(const Tensor& hidden, const Tensor& residual,
                               const ops::ExpertRoutes& routes,
                               const ops::RoutedSwiGLUProfile& profile, HostExpertResidency* host,
                               const std::array<std::uint32_t, 3>& banks,
                               const std::vector<std::int32_t>& addressable,
                               cudaStream_t stream) {
        throw_if_failed();
        const int cols    = hidden.ne[0];
        const int tokens  = hidden.ne[1];
        const int top_k   = routes.ids.ne[0];
        const auto align16 = [](std::size_t value) { return (value + 15U) & ~std::size_t{15}; };
        const std::size_t x_bytes    = static_cast<std::size_t>(cols) * tokens * 2U;
        const std::size_t ids_bytes  = static_cast<std::size_t>(top_k) * tokens * 4U;
        const std::size_t input_need = ops::moe_pack_host_fetch_bytes(x_bytes, x_bytes, ids_bytes,
                                                                      ids_bytes);
        const std::size_t out_bytes = static_cast<std::size_t>(cols) * tokens * sizeof(float);
        const int slot_index = next_slot_++ % kSlots;
        Slot& slot = slots_[slot_index];
        ensure_slot(slot, input_need, out_bytes);
        gen_ = gen_ == 0xffffffffU ? 1U : gen_ + 1U;
        const std::uint32_t gen = gen_;
        const CUdeviceptr in_flag_dev  = slot.in_flag_dev;
        const CUdeviceptr out_flag_dev = slot.out_flag_dev;
        auto* const input_host = static_cast<std::uint8_t*>(slot.input.host);
        const std::size_t off_res  = align16(x_bytes);
        const std::size_t off_ids  = align16(off_res + x_bytes);
        const std::size_t off_coef = align16(off_ids + ids_bytes);
        Job job;
        job.gen          = gen;
        job.cols         = cols;
        job.tokens       = tokens;
        job.top_k        = top_k;
        job.experts      = profile.experts;
        job.profile      = profile;
        job.host         = host;
        job.banks        = banks;
        job.mask         = addressable;
        job.x            = reinterpret_cast<const std::uint16_t*>(input_host);
        job.residual     = reinterpret_cast<const std::uint16_t*>(input_host + off_res);
        job.ids          = reinterpret_cast<const std::int32_t*>(input_host + off_ids);
        job.coefficients = reinterpret_cast<const float*>(input_host + off_coef);
        job.out          = static_cast<float*>(slot.out.host);
        job.out_bytes    = out_bytes;
        job.in_flag      = slot.in_flag_host;
        job.out_flag     = slot.out_flag_host;
        const auto issue_begin = std::chrono::steady_clock::now();
        ops::moe_pack_host_fetch(hidden.data, residual.data, routes.ids.data,
                                 routes.coefficients.data, static_cast<int>(x_bytes / 2U),
                                 static_cast<int>(ids_bytes / 4U), slot.input.dev, stream);
        // A tiny system-scope signal kernel, not cuStreamWriteValue32: the latter orders the flag
        // against the publish kernel only at stream scope, and the host could sample the generation
        // before every mapped-pinned byte had landed (observed as a rare differing 64-token text).
        ops::moe_doorbell_signal(reinterpret_cast<void*>(static_cast<std::uintptr_t>(in_flag_dev)),
                                 gen, stream);
        {
            std::lock_guard<std::mutex> guard(queue_mutex_);
            queue_.push_back(std::move(job));
        }
        queue_cv_.notify_one();
        Ticket ticket;
        ticket.slot          = slot_index;
        ticket.gen           = gen;
        ticket.out_dev       = reinterpret_cast<CUdeviceptr>(slot.out.dev);
        ticket.out_flag_dev  = out_flag_dev;
        ticket.issue_us      = std::chrono::duration<double, std::micro>(
                                   std::chrono::steady_clock::now() - issue_begin)
                                   .count();
        return ticket;
    }

    void finish(const Ticket& ticket, const void* gpu_term, void* residual, int count,
                cudaStream_t stream) {
        const bool spec_trace = std::getenv("NINFER_SPEC_TRACE") != nullptr;
        if (spec_trace) {
            std::fprintf(stderr, "[spec-mtp] finish enter gen=%u slot=%u\n", ticket.gen, ticket.slot);
            std::fflush(stderr);
        }
        throw_if_failed();
        if (spec_trace) { std::fprintf(stderr, "[spec-mtp] finish after throw_if_failed\n"); std::fflush(stderr); }
        const auto wait_begin = std::chrono::steady_clock::now();
        const CUresult wait   = cuStreamWaitValue32(reinterpret_cast<CUstream>(stream),
                                                  ticket.out_flag_dev,
                                                  static_cast<cuuint32_t>(ticket.gen),
                                                  CU_STREAM_WAIT_VALUE_GEQ);
        if (wait != CUDA_SUCCESS) {
            throw std::runtime_error("cpu doorbell: the result gate wait was refused (" +
                                     std::to_string(static_cast<int>(wait)) + ")");
        }
        if (spec_trace) { std::fprintf(stderr, "[spec-mtp] finish after wait\n"); std::fflush(stderr); }
        const double gate_us = std::chrono::duration<double, std::micro>(
                                   std::chrono::steady_clock::now() - wait_begin)
                                   .count();
        const auto merge_begin = std::chrono::steady_clock::now();
        ops::moe_merge_host_term(reinterpret_cast<const void*>(ticket.out_dev), gpu_term, residual,
                                 count, stream);
        if (spec_trace) { std::fprintf(stderr, "[spec-mtp] finish after merge\n"); std::fflush(stderr); }
        const double merge_us = std::chrono::duration<double, std::micro>(
                                    std::chrono::steady_clock::now() - merge_begin)
                                    .count();
        if (trace_) {
            static double acc_issue = 0.0, acc_gate = 0.0, acc_merge = 0.0;
            static std::uint64_t calls = 0;
            acc_issue += ticket.issue_us;
            acc_gate += gate_us;
            acc_merge += merge_us;
            if (++calls % 40 == 0) {
                std::fprintf(stderr,
                             "[doorbell] pack+write=%.1fus gate=%.1fus merge=%.1fus per layer "
                             "(host enqueue)\n",
                             acc_issue / 40.0, acc_gate / 40.0, acc_merge / 40.0);
                std::fflush(stderr);
                acc_issue = acc_gate = acc_merge = 0.0;
            }
        }
    }

    // ---- captured-graph mode (NINFER_CPU_DOORBELL_GRAPH) --------------------------------
    // A captured body cannot run the host-side begin()/finish() pair: it has no host FIFO and a
    // stream memory wait is illegal in a capture. Instead the captured kernels write into mapped
    // per-slot planes, the signal kernel appends {layer, slot, generation} to the mapped work ring
    // and the wait kernel spins on the mapped result flag. A dedicated service thread polls the
    // ring, runs the CPU half of the same slot and raises the flag - no host code runs at replay.
    struct GraphTicket {
        std::uint32_t layer = 0;
        std::uint32_t slot = 0;
        void* input_dev = nullptr;
        void* out_dev = nullptr;
        void* in_gen_dev = nullptr;
        void* out_flag_dev = nullptr;
        void* ring_tail_dev = nullptr;
        void* ring_entries_dev = nullptr;
    };

    [[nodiscard]] bool graph_enabled() const noexcept { return graph_enabled_; }

    // Host-only, never inside a capture: makes sure all four dedicated graph slots can hold this
    // decode shape (mapped buffers + flags). Called by the eager decode step before the graphs are
    // captured, and by every eager decode step.
    void prepare_graph_slots(const Tensor& hidden, const Tensor& residual,
                             const ops::ExpertRoutes& routes,
                             const ops::RoutedSwiGLUProfile& profile) {
        if (!graph_enabled_) { return; }
        throw_if_failed();
        const int cols   = hidden.ne[0];
        const int tokens = hidden.ne[1];
        const int top_k  = routes.ids.ne[0];
        const std::size_t x_bytes    = static_cast<std::size_t>(cols) * tokens * 2U;
        const std::size_t ids_bytes  = static_cast<std::size_t>(top_k) * tokens * 4U;
        const std::size_t input_need = ops::moe_pack_host_fetch_bytes(x_bytes, x_bytes, ids_bytes,
                                                                      ids_bytes);
        const std::size_t out_bytes = static_cast<std::size_t>(cols) * tokens * sizeof(float);
        for (auto& slot : graph_slots_) {
            ensure_slot(slot, input_need, out_bytes);
            ensure_graph_flags(slot);
        }
    }

    // Called by the captured body at capture time: picks the next dedicated graph slot and stores
    // the fixed per-(layer, slot) job metadata. Must not allocate (a capture forbids cudaHostAlloc);
    // the capacity was prepared by the eager decode before capture.
    GraphTicket begin_graph(std::uint32_t layer, const Tensor& hidden, const Tensor& residual,
                            const ops::ExpertRoutes& routes,
                            const ops::RoutedSwiGLUProfile& profile, HostExpertResidency* host,
                            const std::array<std::uint32_t, 3>& banks,
                            const std::vector<std::int32_t>& addressable) {
        throw_if_failed();
        const int cols   = hidden.ne[0];
        const int tokens = hidden.ne[1];
        const int top_k  = routes.ids.ne[0];
        const auto align16 = [](std::size_t value) { return (value + 15U) & ~std::size_t{15}; };
        const std::size_t x_bytes    = static_cast<std::size_t>(cols) * tokens * 2U;
        const std::size_t ids_bytes  = static_cast<std::size_t>(top_k) * tokens * 4U;
        const std::size_t input_need = ops::moe_pack_host_fetch_bytes(x_bytes, x_bytes, ids_bytes,
                                                                      ids_bytes);
        const std::size_t out_bytes = static_cast<std::size_t>(cols) * tokens * sizeof(float);
        const int slot_index = next_graph_slot_++ % kSlots;
        Slot& slot = graph_slots_[slot_index];
        if (slot.input.host == nullptr || slot.input.bytes < input_need ||
            slot.out.host == nullptr || slot.out.bytes < out_bytes ||
            slot.in_flag_host == nullptr) {
            throw std::runtime_error(
                "cpu doorbell graph: a graph slot was not prepared before capture");
        }
        auto* const input_host = static_cast<std::uint8_t*>(slot.input.host);
        const std::size_t off_res  = align16(x_bytes);
        const std::size_t off_ids  = align16(off_res + x_bytes);
        const std::size_t off_coef = align16(off_ids + ids_bytes);
        Job job;
        job.cols         = cols;
        job.tokens       = tokens;
        job.top_k        = top_k;
        job.experts      = profile.experts;
        job.profile      = profile;
        job.host         = host;
        job.banks        = banks;
        job.mask         = addressable;
        job.x            = reinterpret_cast<const std::uint16_t*>(input_host);
        job.residual     = reinterpret_cast<const std::uint16_t*>(input_host + off_res);
        job.ids          = reinterpret_cast<const std::int32_t*>(input_host + off_ids);
        job.coefficients = reinterpret_cast<const float*>(input_host + off_coef);
        job.out          = static_cast<float*>(slot.out.host);
        job.out_bytes    = out_bytes;
        job.in_flag      = slot.in_flag_host;
        job.out_flag     = slot.out_flag_host;
        if (graph_jobs_.size() <= layer) { graph_jobs_.resize(layer + 1); }
        graph_jobs_[layer][slot_index] = std::make_unique<Job>(std::move(job));
        GraphTicket ticket;
        ticket.layer            = layer;
        ticket.slot             = static_cast<std::uint32_t>(slot_index);
        ticket.input_dev        = slot.input.dev;
        ticket.out_dev          = slot.out.dev;
        ticket.in_gen_dev       = reinterpret_cast<void*>(slot.in_flag_dev);
        ticket.out_flag_dev     = reinterpret_cast<void*>(slot.out_flag_dev);
        ticket.ring_tail_dev    = graph_ring_.dev;
        ticket.ring_entries_dev = static_cast<std::uint8_t*>(graph_ring_.dev) + 64;
        return ticket;
    }

    // ---- graph-native pool admission prototype (NINFER_POOL_ADMIT) -----------------------
    // Per (layer, run) device admission state: the host seeds it from the fixed/admitted set
    // static_set_ after an eager ensure_split() (so after every rearm/eager decode step), then
    // the captured body advances it each step with ops::moe_pool_admit (router ids -> admit /
    // evict coldest non-routed tail member). This is the first half of the graph-native install:
    // it produces the route-driven wanted set on device; the seat/slot assignment that consumes
    // it is not done yet.
    // task-57 P2 groundwork: a verify rectangle routes top_k * columns ids (k12 C4: 8 * 52 =
    // 416; a future C8 k12 is 8 * 104 = 832), so the original 32-id admission/mirror buffers
    // cannot hold a verify round. Keep one generous compile-time cap; every consumer still
    // honours the actual `values` field. The 41st stream slot is the fused MTP draft block's
    // gate/up/down banks (120-122); its admission state is needed before verify can be captured
    // on the device-only path.
    static constexpr std::size_t kAdmitLayerSlots = 41;
    static constexpr std::size_t kAdmitMaxIds = ops::kMoePoolSeatMirrorMaxRoutedIds;
    struct AdmitRun {
        std::uint32_t* set = nullptr;
        std::uint32_t* size = nullptr;
        std::uint8_t* chosen = nullptr;
        std::int32_t* ids = nullptr;
        // Graph-native pool-seat prototype (NINFER_POOL_SEAT): seat state beside the admission state.
        std::int32_t* slots = nullptr;       // [count] expert -> slot, -1 absent
        std::uint32_t* placement = nullptr;  // [count] output of moe_pool_seat
        std::uint32_t* free_slots = nullptr; // [free_capacity] per-bank LIFO free list
        std::uint32_t* free_count = nullptr; // [1]
        std::uint32_t capacity = 0;
        std::uint32_t free_capacity = 0;
    };
    struct AdmitLayer {
        std::unique_ptr<DeviceBuffer> buffer;
        AdmitRun runs[3];
        std::uint32_t count = 0;
        std::uint32_t max_ids = static_cast<std::uint32_t>(kAdmitMaxIds);
        std::uint32_t last_values = 0;
        // Persistent pinned staging for admit_seed's H2D copy. A deferred seed (or one batched
        // by spec_verify_device_prepare) must keep these bytes alive until the caller's single
        // stream synchronization; a local vector would be freed while the copy is in flight.
        // The three runs share one contiguous buffer, mirroring the device allocation, so the
        // whole layer is published by one copy instead of three.
        std::unique_ptr<PinnedHostBuffer> staging;
        bool valid = false;
        bool seat_valid = false;
    };
    struct AdmitShadow {
        std::array<std::vector<std::uint32_t>, 3> set;
        std::array<std::vector<std::uint8_t>, 3> chosen;
        std::array<std::vector<std::uint32_t>, 3> capacity;
        std::array<std::vector<std::int32_t>, 3> slots;
        std::array<std::vector<std::uint32_t>, 3> free_slots;
    };

    // Host, outside capture. Called from the eager split branch after ensure_split has installed
    // the host static_set_; copies the per-run set + chosen membership into the device state.
    [[nodiscard]] bool admit_seed(std::uint32_t layer, ExpertStream& stream,
                                  cudaStream_t copy_stream = nullptr,
                                  bool synchronize = true) {
        if (!graph_enabled_) { return false; }
        throw_if_failed();
        static const ExpertMatrixRole kRoles[3] = {ExpertMatrixRole::Gate, ExpertMatrixRole::Up,
                                                   ExpertMatrixRole::Down};
        const int count = static_cast<int>(stream.count());
        const std::uint32_t max_ids = static_cast<std::uint32_t>(kAdmitMaxIds);
        if (count <= 0) { return false; }
        if (static_cast<std::uint32_t>(count) > ops::kMoePoolSeatMirrorExperts) {
            std::fprintf(stderr,
                         "[poolupload] bank experts=%d exceed seat mirror capacity=%u; refusing "
                         "graph seat state\n",
                         count, ops::kMoePoolSeatMirrorExperts);
            std::fflush(stderr);
            return false;
        }
        if (admit_layers_.size() <= layer) {
            admit_layers_.resize(layer + 1);
            admit_shadow_.resize(layer + 1);
        }
        constexpr std::uint32_t kFreeCap = ops::kMoePoolSeatMirrorFreeSlots;
        const std::size_t set_bytes = static_cast<std::size_t>(count) * sizeof(std::uint32_t);
        const std::size_t size_off = set_bytes;
        const std::size_t chosen_off = size_off + 16;
        const std::size_t ids_off = (chosen_off + count + 15) & ~std::size_t{15};
        const std::size_t slots_off = (ids_off + max_ids * 4 + 15) & ~std::size_t{15};
        const std::size_t placement_off = (slots_off + count * 4 + 15) & ~std::size_t{15};
        const std::size_t free_count_off = (placement_off + count * 4 + 15) & ~std::size_t{15};
        const std::size_t free_slots_off = (free_count_off + 16 + 15) & ~std::size_t{15};
        const std::size_t run_bytes =
            (free_slots_off + static_cast<std::size_t>(kFreeCap) * 4 + 15) & ~std::size_t{15};
        const std::size_t total = run_bytes * 3;
        auto& entry = admit_layers_[layer];
        if (!entry || entry->buffer == nullptr || entry->buffer->bytes < total ||
            entry->count != static_cast<std::uint32_t>(count)) {
            entry = std::make_unique<AdmitLayer>();
            entry->buffer = std::make_unique<DeviceBuffer>(total);
            entry->count = static_cast<std::uint32_t>(count);
            entry->max_ids = max_ids;
            auto* base = static_cast<std::uint8_t*>(entry->buffer->p);
            for (int r = 0; r < 3; ++r) {
                auto* run = base + static_cast<std::size_t>(r) * run_bytes;
                entry->runs[r].set = reinterpret_cast<std::uint32_t*>(run);
                entry->runs[r].size = reinterpret_cast<std::uint32_t*>(run + size_off);
                entry->runs[r].chosen = run + chosen_off;
                entry->runs[r].ids = reinterpret_cast<std::int32_t*>(run + ids_off);
                entry->runs[r].slots = reinterpret_cast<std::int32_t*>(run + slots_off);
                entry->runs[r].placement = reinterpret_cast<std::uint32_t*>(run + placement_off);
                entry->runs[r].free_slots =
                    reinterpret_cast<std::uint32_t*>(run + free_slots_off);
                entry->runs[r].free_count =
                    reinterpret_cast<std::uint32_t*>(run + free_count_off);
                entry->runs[r].free_capacity = kFreeCap;
            }
        }
        bool valid = true;
        bool seat_valid = true;
        if (!entry->staging || entry->staging->size() < total) {
            entry->staging = std::make_unique<PinnedHostBuffer>(total);
        }
        auto* const staging_base = static_cast<std::uint8_t*>(entry->staging->data());
        std::memset(staging_base, 0, total);
        // The admission shadow exists only for NINFER_POOL_ADMIT_CHECK. Building its vectors on
        // every round was pure host work on the production path (120 vector assignments plus the
        // slot/free-list copies) and no runtime code reads it without that diagnostic enabled.
        static const bool build_shadow = std::getenv("NINFER_POOL_ADMIT_CHECK") != nullptr;
        std::vector<std::int32_t> host_slots;
        std::vector<std::uint32_t> host_free;
        for (int r = 0; r < 3; ++r) {
            auto* const staging = staging_base + static_cast<std::size_t>(r) * run_bytes;
            const auto host_set = stream.split_set_host(kRoles[r]);
            const std::uint32_t capacity = stream.split_resident_capacity(kRoles[r]);
            static const bool seat_debug = std::getenv("NINFER_SEAT_DEBUG") != nullptr;
            if (seat_debug &&
                (host_set.size() > capacity || layer == 120)) {
                std::fprintf(stderr,
                             "[admit-seed] layer=%u run=%d host_set=%zu capacity=%u seat_count=%u\n",
                             layer, r, host_set.size(), capacity, stream.split_resident(kRoles[r]));
                std::fflush(stderr);
            }
            entry->runs[r].capacity = capacity;
            if (host_set.empty() || capacity == 0) { valid = false; }
            const std::size_t size = std::min<std::size_t>(host_set.size(), std::size_t(count));
            std::memcpy(staging, host_set.data(), size * sizeof(std::uint32_t));
            const auto size32 = static_cast<std::uint32_t>(size);
            std::memcpy(staging + size_off, &size32, sizeof(size32));
            auto& shadow = admit_shadow_[layer];
            if (build_shadow) {
                shadow.set[r].assign(host_set.begin(),
                                     host_set.begin() + static_cast<std::ptrdiff_t>(size));
                shadow.chosen[r].assign(static_cast<std::size_t>(count), std::uint8_t{0});
            }
            for (std::size_t i = 0; i < size; ++i) {
                if (host_set[i] < static_cast<std::uint32_t>(count)) {
                    staging[chosen_off + host_set[i]] = 1;
                    if (build_shadow) { shadow.chosen[r][host_set[i]] = 1; }
                }
            }
            if (build_shadow) { shadow.capacity[r] = {capacity}; }
            // Seat state (NINFER_POOL_SEAT): expert->slot + the per-bank LIFO free list.
            if (!stream.split_seat_snapshot(kRoles[r], host_slots, host_free) ||
                host_free.size() > kFreeCap) {
                seat_valid = false;
            } else {
                std::memcpy(staging + slots_off, host_slots.data(),
                            std::size_t(count) * sizeof(std::int32_t));
                for (std::uint32_t e = 0; e < static_cast<std::uint32_t>(count); ++e) {
                    const std::uint32_t value =
                        host_slots[e] >= 0 ? static_cast<std::uint32_t>(host_slots[e])
                                           : ops::kPoolAdmitAbsentSlot;
                    std::memcpy(staging + placement_off + e * 4, &value, 4);
                }
                const auto free_count32 = static_cast<std::uint32_t>(host_free.size());
                std::memcpy(staging + free_count_off, &free_count32, 4);
                if (!host_free.empty()) {
                    std::memcpy(staging + free_slots_off, host_free.data(),
                                host_free.size() * 4);
                }
                if (build_shadow) {
                    shadow.slots[r] = host_slots;
                    shadow.free_slots[r] = host_free;
                }
                const std::size_t layer_slot = static_cast<std::size_t>(layer) / 3;
                if (layer_slot < kAdmitLayerSlots) {
                    seat_upload_streams_[layer_slot] = &stream;
                    seat_upload_previous_[layer_slot * 3 + static_cast<std::size_t>(r)] = host_slots;
                }
            }
        }
        core::copy_bytes(entry->buffer->p, staging_base, total,
                         core::TransferDirection::HostToDevice, copy_stream);
        entry->valid = valid;
        entry->seat_valid = seat_valid && valid;
        if (synchronize) { (void)cudaStreamSynchronize(copy_stream); }
        if (std::getenv("NINFER_POOL_SEAT_PROBE") != nullptr) {
            // Evaluation: is the static_placement seat assignment a fixed mapping expert->slot?
            // (identity / base+expert), or does it inherit released seats from the free list?
            static int probed = 0;
            if (layer == 0 && probed < 8) {
                ++probed;
                const int cap = static_cast<int>(entry->runs[0].capacity);
                int have = 0, identity = 0, linear = 0;
                long base = -1;
                for (std::uint32_t e = 0; e < static_cast<std::uint32_t>(count); ++e) {
                    const auto slot = stream.split_expert_slot(kRoles[0], e);
                    if (!slot) { continue; }
                    ++have;
                    if (*slot == e) { ++identity; }
                    const long d = static_cast<long>(*slot) - static_cast<long>(e);
                    if (base < 0) { base = d; }
                    if (d == base) { ++linear; }
                }
                std::fprintf(stderr,
                             "[seat-probe] layer=0 run=0 capacity=%d seat_count=%d identity=%d "
                             "linear=%d base=%ld\n",
                             cap, have, identity, linear, base);
                // a few (expert -> slot) pairs of the current set
                int shown = 0;
                for (std::uint32_t e = 0; e < static_cast<std::uint32_t>(count) && shown < 8; ++e) {
                    const auto slot = stream.split_expert_slot(kRoles[0], e);
                    if (slot) {
                        std::fprintf(stderr, "[seat-probe] e=%u slot=%u\n", e, *slot);
                        ++shown;
                    }
                }
                std::fflush(stderr);
            }
        }
        return entry->valid && entry->seat_valid;
    }

    // Called from the captured body: advance the per-run admission state with this step's route
    // ids. No host work, plain kernel node (capture-safe).
    void admit_launch(std::uint32_t layer, ExpertStream& expert_stream, const std::int32_t* ids,
                      int values, cudaStream_t stream) {
        static const ExpertMatrixRole kRoles[3] = {ExpertMatrixRole::Gate, ExpertMatrixRole::Up,
                                                   ExpertMatrixRole::Down};
        if (layer >= admit_layers_.size()) { return; }
        auto& entry = admit_layers_[layer];
        if (!entry || !entry->valid || entry->buffer == nullptr) { return; }
        entry->last_values = static_cast<std::uint32_t>(values);
        // Per-layer bisect switch (NINFER_POOL_SEAT_LAYERS=k): enable seat/upload only for
        // layer slots < k (0-based MoE layer index). Default all 41 (40 text + MTP draft block).
        const std::size_t layer_slot = static_cast<std::size_t>(layer) / 3;
        static const std::size_t seat_layer_limit = [] {
            const char* v = std::getenv("NINFER_POOL_SEAT_LAYERS");
            if (v == nullptr || *v == '\0') { return std::size_t{kAdmitLayerSlots}; }
            const long n = std::strtol(v, nullptr, 10);
            return n <= 0 ? std::size_t{0} : std::size_t(n);
        }();
        const bool seat_this_layer = layer_slot < seat_layer_limit;
        for (int r = 0; r < 3; ++r) {
            const ops::MoePoolAdmitState state{entry->runs[r].set, entry->runs[r].size,
                                               entry->runs[r].chosen, entry->runs[r].ids};
            ops::moe_pool_admit(state, ids, values, static_cast<int>(entry->count),
                                static_cast<int>(entry->runs[r].capacity),
                                static_cast<int>(entry->max_ids), stream);
        }
        if (seat_this_layer && graph_feature_enabled("NINFER_POOL_SEAT") &&
            entry->seat_valid) {
            static const bool node_fuse = [] {
                return graph_feature_enabled("NINFER_POOL_NODE_FUSE");
            }();
            // Slot/free-list half: turn the new wanted set into pool slots, then regenerate the
            // run's offsets/mask tables on the device (same expansion kernel publish_split_run
            // calls). The masked GEMM/and3 read the fresh device mask after these nodes.
            for (int r = 0; r < 3; ++r) {
                const ops::MoePoolSeatState state{
                    entry->runs[r].set,      entry->runs[r].chosen,     entry->runs[r].size,
                    entry->runs[r].slots,    entry->runs[r].free_slots, entry->runs[r].free_count,
                    entry->runs[r].placement, entry->count,              entry->runs[r].free_capacity};
                ops::moe_pool_seat(state, stream);
                if (!node_fuse) {
                    expert_stream.expand_split_from_device(kRoles[r], entry->runs[r].placement, stream);
                }
            }
            if (node_fuse) {
                // task131 P1: one launch for the layer's three runs (was three). The per-run
                // seat kernels above still write each run's placement word before this node.
                const std::uint32_t* placements[3] = {entry->runs[0].placement,
                                                      entry->runs[1].placement,
                                                      entry->runs[2].placement};
                expert_stream.expand_split_from_device_batch(placements, stream);
            }
            if (seat_this_layer && seat_upload_active_ &&
                graph_feature_enabled("NINFER_POOL_UPLOAD")) {
                const std::size_t layer_slot = static_cast<std::size_t>(layer) / 3;
                if (layer_slot < kAdmitLayerSlots) {
                    auto* const mirrors = static_cast<std::uint32_t*>(seat_mirror_.dev);
                    for (int r = 0; r < 3; ++r) {
                        auto* const m =
                            mirrors + (layer_slot * 3 + static_cast<std::size_t>(r)) *
                                          kSeatMirrorWords;
                        ops::moe_pool_seat_publish_mirror(
                            entry->runs[r].set, entry->runs[r].size, entry->runs[r].slots,
                            entry->runs[r].free_slots, entry->runs[r].free_count,
                            entry->runs[r].ids, static_cast<int>(entry->last_values),
                            static_cast<int>(entry->max_ids),
                            reinterpret_cast<std::int32_t*>(m + kSeatMirrorIdWord),
                            m + kSeatMirrorValuesWord, m, entry->count,
                            entry->runs[r].free_capacity, stream);
                    }
                    // task-57 P2b: the layer's three runs are one upload turn; the service raises
                    // the gate run's done word once all of them have landed, and the three waits
                    // (one per run mirror's gen) all observe that word.
                    auto* const layer_done = mirrors + layer_slot * 3 * kSeatMirrorWords +
                                             kSeatMirrorDoneWord;
                    // task131 P1: the three run mirrors advance their own mirror[0] once per
                    // layer in lockstep (pool_seat.cu:72) and every wait compares the same
                    // layer_done word, so the first wait is the only one that can spin.
                    // Fused: one wait on the gate run; off: the original three.
                    static const bool wait_fuse = [] {
                        return graph_feature_enabled("NINFER_POOL_NODE_FUSE");
                    }();
                    for (int r = 0; r < (wait_fuse ? 1 : 3); ++r) {
                        auto* const m =
                            mirrors + (layer_slot * 3 + static_cast<std::size_t>(r)) *
                                          kSeatMirrorWords;
                        ops::moe_doorbell_wait_ready(
                            reinterpret_cast<const void*>(
                                wait_fuse ? layer_done : m + kSeatMirrorDoneWord),
                            stream);
                    }
                }
            }
        }
    }

    // Optional validation (NINFER_POOL_ADMIT_CHECK): after a graph step, read the device state
    // back, replay the host admission rule over the shadow set with the ids the kernel saved, and
    // report every disagreement. Updates the shadow to the device result.
    void admit_check(cudaStream_t stream) {
        for (std::size_t layer = 0; layer < admit_layers_.size(); ++layer) {
            auto& entry = admit_layers_[layer];
            if (!entry || !entry->valid || entry->buffer == nullptr) { continue; }
            auto& shadow = admit_shadow_[layer];
            const std::size_t count = entry->count;
            for (int r = 0; r < 3; ++r) {
                std::vector<std::uint32_t> host_set(count, 0);
                std::vector<std::uint8_t> host_chosen(count, 0);
                std::vector<std::int32_t> host_ids(entry->max_ids, 0);
                std::uint32_t host_size = 0;
                core::copy_bytes(host_set.data(), entry->runs[r].set, count * 4,
                                 core::TransferDirection::DeviceToHost, stream);
                core::copy_bytes(&host_size, entry->runs[r].size, 4,
                                 core::TransferDirection::DeviceToHost, stream);
                core::copy_bytes(host_chosen.data(), entry->runs[r].chosen, count,
                                 core::TransferDirection::DeviceToHost, stream);
                core::copy_bytes(host_ids.data(), entry->runs[r].ids, entry->max_ids * 4,
                                 core::TransferDirection::DeviceToHost, stream);
                (void)cudaStreamSynchronize(stream);
                // Host replay of the admission rule from the shadow.
                auto sim_set = shadow.set[r];
                auto sim_chosen = shadow.chosen[r];
                const int values = static_cast<int>(entry->last_values);
                const std::uint32_t capacity = shadow.capacity[r][0];
                for (int i = 0; i < values; ++i) {
                    const std::int32_t raw = host_ids[static_cast<std::size_t>(i)];
                    if (raw < 0 || raw >= static_cast<int>(count)) { continue; }
                    const auto expert = static_cast<std::uint32_t>(raw);
                    if (sim_chosen[expert] != 0) { continue; }
                    if (sim_set.size() < capacity) {
                        sim_set.push_back(expert);
                        sim_chosen[expert] = 1;
                        continue;
                    }
                    int victim = -1;
                    for (int k = static_cast<int>(sim_set.size()) - 1; k >= 0; --k) {
                        const auto candidate = sim_set[static_cast<std::size_t>(k)];
                        bool routed = false;
                        for (int j = 0; j < values; ++j) {
                            if (host_ids[static_cast<std::size_t>(j)] >= 0 &&
                                static_cast<std::uint32_t>(host_ids[static_cast<std::size_t>(j)]) ==
                                    candidate) {
                                routed = true;
                                break;
                            }
                        }
                        if (!routed) { victim = k; break; }
                    }
                    if (victim < 0) { continue; }
                    sim_chosen[sim_set[static_cast<std::size_t>(victim)]] = 0;
                    sim_set[static_cast<std::size_t>(victim)] = expert;
                    sim_chosen[expert] = 1;
                }
                bool ok = host_size == sim_set.size();
                std::size_t bad = 0;
                if (ok) {
                    for (std::size_t i = 0; i < host_size; ++i) {
                        if (host_set[i] != sim_set[i]) { ++bad; }
                    }
                    for (std::size_t i = 0; i < count; ++i) {
                        if (host_chosen[i] != sim_chosen[i]) { ++bad; }
                    }
                    ok = bad == 0;
                }
                static std::uint64_t checked = 0, failed = 0;
                ++checked;
                if (!ok && failed < 20) {
                    ++failed;
                    std::fprintf(stderr,
                                 "[pooladmit-check] mismatch layer=%zu run=%d dev_size=%u "
                                 "sim_size=%zu bad=%zu\n",
                                 layer, r, host_size, sim_set.size(), bad);
                    std::fflush(stderr);
                }
                if (checked % 40 == 0) {
                    std::fprintf(stderr, "[pooladmit-check] checked=%llu failed=%llu\n",
                                 static_cast<unsigned long long>(checked),
                                 static_cast<unsigned long long>(failed));
                    std::fflush(stderr);
                }
                shadow.set[r] = std::move(sim_set);
                shadow.chosen[r] = std::move(sim_chosen);
                if (entry->seat_valid && graph_feature_enabled("NINFER_POOL_SEAT")) {
                    std::vector<std::int32_t> host_slots(count, -1);
                    std::vector<std::uint32_t> host_placement(count, 0);
                    std::vector<std::uint32_t> host_free(entry->runs[r].free_capacity, 0);
                    std::uint32_t host_free_count = 0;
                    core::copy_bytes(host_slots.data(), entry->runs[r].slots, count * 4,
                                     core::TransferDirection::DeviceToHost, stream);
                    core::copy_bytes(host_placement.data(), entry->runs[r].placement, count * 4,
                                     core::TransferDirection::DeviceToHost, stream);
                    core::copy_bytes(host_free.data(), entry->runs[r].free_slots,
                                     entry->runs[r].free_capacity * 4,
                                     core::TransferDirection::DeviceToHost, stream);
                    core::copy_bytes(&host_free_count, entry->runs[r].free_count, 4,
                                     core::TransferDirection::DeviceToHost, stream);
                    (void)cudaStreamSynchronize(stream);
                    auto sim_slots = shadow.slots[r];
                    auto sim_free = shadow.free_slots[r];
                    const auto& final_set = shadow.set[r];
                    const auto& final_chosen = shadow.chosen[r];
                    std::uint32_t missing = 0;
                    for (std::size_t i = 0; i < final_set.size(); ++i) {
                        const auto e = final_set[i];
                        if (e < count && sim_slots[e] < 0) { ++missing; }
                    }
                    if (sim_free.size() < missing) {
                        std::uint32_t need = missing - static_cast<std::uint32_t>(sim_free.size());
                        for (std::uint32_t e = 0; e < count && need > 0; ++e) {
                            if (sim_slots[e] < 0 || final_chosen[e] != 0) { continue; }
                            if (sim_free.size() >= entry->runs[r].free_capacity) { break; }
                            sim_free.push_back(static_cast<std::uint32_t>(sim_slots[e]));
                            sim_slots[e] = -1;
                            --need;
                        }
                    }
                    std::uint32_t held = 0;
                    for (std::size_t i = 0; i < final_set.size(); ++i) {
                        const auto e = final_set[i];
                        if (e < count && sim_slots[e] >= 0) { ++held; }
                    }
                    std::uint32_t taken = 0;
                    for (std::size_t i = 0; i < final_set.size(); ++i) {
                        if (held + taken >= final_set.size()) { break; }
                        const auto e = final_set[i];
                        if (e >= count) { continue; }
                        if (sim_slots[e] >= 0) { continue; }
                        if (sim_free.empty()) { break; }
                        sim_slots[e] = static_cast<std::int32_t>(sim_free.back());
                        sim_free.pop_back();
                        ++taken;
                    }
                    std::size_t seat_bad = 0;
                    for (std::size_t e = 0; e < count; ++e) {
                        if (host_slots[e] != sim_slots[e]) { ++seat_bad; }
                        const std::uint32_t expected =
                            sim_slots[e] >= 0 ? static_cast<std::uint32_t>(sim_slots[e])
                                              : ops::kPoolAdmitAbsentSlot;
                        if (host_placement[e] != expected) { ++seat_bad; }
                    }
                    if (host_free_count != sim_free.size()) {
                        ++seat_bad;
                    } else {
                        for (std::size_t i = 0; i < host_free_count; ++i) {
                            if (host_free[i] != sim_free[i]) { ++seat_bad; }
                        }
                    }
                    static std::uint64_t seat_checked = 0, seat_failed = 0;
                    ++seat_checked;
                    if (seat_bad != 0 && seat_failed < 20) {
                        ++seat_failed;
                        std::fprintf(stderr,
                                     "[poolseat-check] mismatch layer=%zu run=%d bad=%zu "
                                     "dev_free=%u sim_free=%zu\n",
                                     layer, r, seat_bad, host_free_count, sim_free.size());
                        std::fflush(stderr);
                    }
                    if (seat_checked % 40 == 0) {
                        std::fprintf(stderr, "[poolseat-check] checked=%llu failed=%llu\n",
                                     static_cast<unsigned long long>(seat_checked),
                                     static_cast<unsigned long long>(seat_failed));
                        std::fflush(stderr);
                    }
                    shadow.slots[r] = std::move(sim_slots);
                    shadow.free_slots[r] = std::move(sim_free);
                }
            }
        }
    }

private:
    static constexpr int kSlots = 4;
    static constexpr std::size_t kSmallExperts = 4;

    struct MappedBuffer {
        void* host = nullptr;
        void* dev  = nullptr;
        std::size_t bytes = 0;
    };
    struct Slot {
        MappedBuffer input;
        MappedBuffer out;
        std::uint32_t* in_flag_host  = nullptr;
        std::uint32_t* out_flag_host = nullptr;
        CUdeviceptr in_flag_dev      = 0;
        CUdeviceptr out_flag_dev     = 0;
    };
    struct Job {
        std::uint32_t gen = 0;
        int cols = 0, tokens = 0, top_k = 0, experts = 0;
        ops::RoutedSwiGLUProfile profile;
        HostExpertResidency* host = nullptr;
        std::array<std::uint32_t, 3> banks{};
        std::vector<std::int32_t> mask; // addressable mask; the CPU subset is MaskZeros
        const std::uint16_t* x = nullptr;
        const std::uint16_t* residual = nullptr;
        const std::int32_t* ids = nullptr;
        const float* coefficients = nullptr;
        float* out = nullptr;
        std::size_t out_bytes = 0;
        std::uint32_t* in_flag = nullptr;
        std::uint32_t* out_flag = nullptr;
    };

    static MappedBuffer alloc_mapped(std::size_t bytes, const char* what) {
        MappedBuffer out;
        out.bytes = std::max<std::size_t>(bytes, 1U);
        cudaError_t error = cudaHostAlloc(&out.host, out.bytes, cudaHostAllocMapped);
        if (error != cudaSuccess) {
            throw std::runtime_error(std::string("cpu doorbell: cudaHostAlloc(") + what +
                                     ") failed: " + cudaGetErrorString(error));
        }
        error = cudaHostGetDevicePointer(&out.dev, out.host, 0);
        if (error != cudaSuccess) {
            (void)cudaFreeHost(out.host);
            out.host = nullptr;
            throw std::runtime_error(std::string("cpu doorbell: cudaHostGetDevicePointer(") + what +
                                     ") failed: " + cudaGetErrorString(error));
        }
        std::memset(out.host, 0, out.bytes);
        return out;
    }

    static bool flag_reached(const std::uint32_t* flag, std::uint32_t gen) noexcept {
        const auto value = *reinterpret_cast<const volatile std::uint32_t*>(flag);
        std::atomic_thread_fence(std::memory_order_acquire);
        return value >= gen;
    }

    static void store_flag(std::uint32_t* flag, std::uint32_t gen) noexcept {
        std::atomic_thread_fence(std::memory_order_release);
        *reinterpret_cast<volatile std::uint32_t*>(flag) = gen;
        std::atomic_thread_fence(std::memory_order_seq_cst);
    }

    void ensure_slot(Slot& slot, std::size_t input_bytes, std::size_t out_bytes) {
        if (slot.input.host == nullptr || slot.input.bytes < input_bytes) {
            if (slot.input.host != nullptr) { retired_.push_back(slot.input); }
            slot.input = alloc_mapped(input_bytes, "input");
        }
        if (slot.out.host == nullptr || slot.out.bytes < out_bytes) {
            if (slot.out.host != nullptr) { retired_.push_back(slot.out); }
            slot.out = alloc_mapped(out_bytes, "host_out");
        }
    }

    void ensure_graph_flags(Slot& slot) {
        if (slot.in_flag_host != nullptr) { return; }
        const auto flags = alloc_mapped(128, "graph flags");
        retired_.push_back(flags);
        slot.in_flag_host  = static_cast<std::uint32_t*>(flags.host);
        slot.in_flag_dev   = reinterpret_cast<CUdeviceptr>(flags.dev);
        slot.out_flag_host = reinterpret_cast<std::uint32_t*>(
            static_cast<std::uint8_t*>(flags.host) + 64);
        slot.out_flag_dev = reinterpret_cast<CUdeviceptr>(
            static_cast<std::uint8_t*>(flags.dev) + 64);
    }

    // The work-ring poller. The GPU appends {layer, slot, generation} to the mapped ring and
    // raises tail (system-scope fence before it); this thread runs the same CPU half as the
    // host-FIFO path for the named (layer, slot) and answers with the mapped result flag.
    void graph_service_loop() {
        auto* const base = static_cast<std::uint8_t*>(graph_ring_.host);
        auto* const tail_word = reinterpret_cast<volatile std::uint32_t*>(base);
        auto* const entries = reinterpret_cast<const std::uint32_t*>(base + 64);
        std::uint32_t head = 0;
        std::uint64_t spins = 0;
        while (!graph_workers_stop_.load(std::memory_order_relaxed)) {
            const std::uint32_t tail = *tail_word;
            if (tail == head) {
                _mm_pause();
                if ((++spins & 0xffU) == 0U) { std::this_thread::yield(); }
                continue;
            }
            std::atomic_thread_fence(std::memory_order_acquire);
            const std::uint32_t* entry =
                entries + static_cast<std::size_t>(head & (ops::kMoeDoorbellGraphRingEntries - 1U)) * 4U;
            const std::uint32_t layer = entry[0];
            const std::uint32_t slot  = entry[1];
            const std::uint32_t gen   = entry[2];
            ++head;
            try {
                if (layer >= graph_jobs_.size() || slot >= kSlots ||
                    !graph_jobs_[layer][slot]) {
                    throw std::runtime_error(
                        "graph doorbell ring names an unregistered layer/slot");
                }
                Job job = *graph_jobs_[layer][slot];
                job.gen       = gen;
                job.out       = static_cast<float*>(graph_slots_[slot].out.host);
                job.out_flag  = graph_slots_[slot].out_flag_host;
                job.in_flag   = graph_slots_[slot].in_flag_host;
                process_ready(job, 0.0);
                if (std::getenv("NINFER_DOORBELL_GRAPH_TRACE") != nullptr) {
                    static std::uint64_t graph_calls = 0;
                    std::fprintf(stderr, "[dgsvc] call=%llu layer=%u slot=%u gen=%u wanted=%d\n",
                                 static_cast<unsigned long long>(++graph_calls), layer, slot, gen,
                                 graph_last_wanted_);
                    std::fflush(stderr);
                }
            } catch (const std::exception& error) {
                record_failure(error.what());
            } catch (...) {
                record_failure("unknown failure in the graph CPU doorbell service");
            }
            if (slot < kSlots && graph_slots_[slot].out_flag_host != nullptr) {
                store_flag(graph_slots_[slot].out_flag_host, gen);
            }
        }
    }

    // NINFER_POOL_UPLOAD prototype: the host half of the seat upload. Polls the mapped seat mirror
    // the captured mirror kernel publishes (layer 0 / gate run), syncs the host seat shadow,
    // uploads the changed experts' bytes on a side stream and raises done_gen, which the captured
    // wait kernel (moe_doorbell_graph_wait) spins on before the routed GEMM reads the slot.
    void seat_upload_loop() {
        auto* const mirrors = static_cast<std::uint32_t*>(seat_mirror_.host);
        // task-57 P2b: one generation per layer (the three run mirrors are published together), so
        // the three runs of a layer are serviced in one prepare/wait/sync turn.
        std::vector<std::uint32_t> last_gen(kAdmitLayerSlots, 0);
        std::uint64_t spins = 0;
        while (!graph_workers_stop_.load(std::memory_order_relaxed)) {
            bool worked = false;
            for (std::size_t layer_slot = 0; layer_slot < kAdmitLayerSlots; ++layer_slot) {
                if (graph_workers_stop_.load(std::memory_order_relaxed)) { return; }
                std::uint32_t* const ms[3] = {
                    mirrors + (layer_slot * 3 + 0) * kSeatMirrorWords,
                    mirrors + (layer_slot * 3 + 1) * kSeatMirrorWords,
                    mirrors + (layer_slot * 3 + 2) * kSeatMirrorWords};
                const std::uint32_t gen =
                    *reinterpret_cast<volatile std::uint32_t*>(ms[0]);
                if (gen == last_gen[layer_slot]) { continue; }
                // The captured body publishes the three run mirrors back to back; all three
                // carrying the same generation is the layer-ready barrier. A half-published layer
                // is simply visited again on the next pass.
                if (*reinterpret_cast<volatile std::uint32_t*>(ms[1]) != gen ||
                    *reinterpret_cast<volatile std::uint32_t*>(ms[2]) != gen) {
                    continue;
                }
                std::atomic_thread_fence(std::memory_order_acquire);
                last_gen[layer_slot] = gen;
                worked = true;
                ExpertStream* const es = seat_upload_streams_[layer_slot];
                static const bool upload_trace =
                    std::getenv("NINFER_POOL_UPLOAD_TRACE") != nullptr;
                if (upload_trace) {
                    std::fprintf(stderr,
                                 "[poolupload-t] layer_slot=%zu gen=%u es=%p\n", layer_slot, gen,
                                 static_cast<void*>(es));
                    std::fflush(stderr);
                }
                if (es == nullptr) {
                    for (int r = 0; r < 3; ++r) {
                        std::atomic_thread_fence(std::memory_order_release);
                        ms[r][kSeatMirrorDoneWord] = 1;
                    }
                    continue;
                }
                static const bool done_device_env = [] {
                    const char* v = std::getenv("NINFER_POOL_DONE_DEVICE");
                    return v != nullptr && v[0] != '\0' && v[0] != '0';
                }();
                bool async_done = false;
                try {
                    if (es->count() > ops::kMoePoolSeatMirrorExperts) {
                        throw std::runtime_error("seat mirror expert count exceeds capacity");
                    }
                    const std::int32_t* slots[3];
                    const std::uint32_t* free_slots[3];
                    std::size_t free_count[3];
                    std::vector<std::int32_t>* previous[3];
                    const std::int32_t* ids[3];
                    int values[3];
                    for (int r = 0; r < 3; ++r) {
                        slots[r] = reinterpret_cast<const std::int32_t*>(
                            ms[r] + ops::kMoePoolSeatMirrorSlotsWord);
                        free_slots[r] = ms[r] + ops::kMoePoolSeatMirrorFreeWord;
                        free_count[r] = ms[r][ops::kMoePoolSeatMirrorFreeCountWord];
                        if (free_count[r] > ops::kMoePoolSeatMirrorFreeSlots) {
                            throw std::runtime_error("seat mirror free list exceeds capacity");
                        }
                        previous[r] = &seat_upload_previous_[layer_slot * 3 + std::size_t(r)];
                        ids[r] = reinterpret_cast<const std::int32_t*>(
                            ms[r] + ops::kMoePoolSeatMirrorIdWord);
                        values[r] =
                            static_cast<int>(ms[r][kSeatMirrorValuesWord] & 0x3fffffffU);
                        if (values[r] < 0 ||
                            static_cast<std::uint32_t>(values[r]) >
                                ops::kMoePoolSeatMirrorMaxRoutedIds) {
                            throw std::runtime_error("seat mirror routed id count exceeds capacity");
                        }
                    }
                    // task-57 P2b: one prepare/wait/sync for all three runs, then the host raises
                    // the layer's done words. P2c (opt-in NINFER_POOL_DONE_DEVICE): instead the
                    // seat stream raises the gate run's done word with cuStreamWriteValue32 after
                    // the copies; measured correct but slightly slower than the host write, so the
                    // default stays host sync.
                    const bool server_upload = ninfer_upload_server_active();
                    void* const done_device =
                        (done_device_env && !server_upload)
                            ? static_cast<std::uint8_t*>(seat_mirror_.dev) +
                                  ((layer_slot * 3) * kSeatMirrorWords + kSeatMirrorDoneWord) *
                                      sizeof(std::uint32_t)
                            : nullptr;
                    const std::size_t uploaded = es->split_seat_host_upload_layer(
                        slots, free_slots, free_count, previous, seat_upload_side_stream_, ids,
                        values, done_device, gen);
                    async_done = done_device != nullptr;
                    static const bool union_watch =
                        std::getenv("NINFER_SPEC_UNION_WATCH") != nullptr;
                    if (union_watch) {
                        int dropped = 0;
                        for (int r = 0; r < 3; ++r) {
                            for (int i = 0; i < values[r]; ++i) {
                                const int raw = ids[r][i];
                                if (raw >= 0 && raw < 256 && slots[r][raw] < 0) { ++dropped; }
                            }
                        }
                        if (dropped != 0) {
                            std::fprintf(stderr,
                                         "[spec-union] layer_slot=%zu gen=%u ROUTE-DROPPED values=%d\n",
                                         layer_slot, gen, dropped);
                            std::fflush(stderr);
                        }
                    }
                    if (upload_trace) {
                        std::fprintf(stderr,
                                     "[poolupload-t] layer_slot=%zu gen=%u uploaded=%zu mvalues=%d\n",
                                     layer_slot, gen, uploaded, values[0]);
                        std::fflush(stderr);
                    }
                    if (std::getenv("NINFER_O1_DEBUG") != nullptr && uploaded != 0) {
                        std::fprintf(stderr, "[poolupload] layer_slot=%zu gen=%u uploaded=%zu\n",
                                     layer_slot, gen, uploaded);
                        std::fflush(stderr);
                    }
                } catch (const std::exception& error) {
                    record_failure((std::string("pool upload service: ") + error.what()).c_str());
                } catch (...) {
                    record_failure("pool upload service: unknown failure");
                }
                if (!async_done) {
                    for (int r = 0; r < 3; ++r) {
                        std::atomic_thread_fence(std::memory_order_release);
                        ms[r][kSeatMirrorDoneWord] = 1; // ready, own cacheline
                        std::atomic_thread_fence(std::memory_order_seq_cst);
                    }
                }
            }
            if (!worked) {
                _mm_pause();
                if ((++spins & 0xffU) == 0U) { std::this_thread::yield(); }
            }
        }
    }

    void ensure_graph_workers() {
        std::lock_guard<std::mutex> guard(graph_workers_mutex_);
        if (!graph_enabled_ && !seat_upload_active_) { return; }
        if (graph_service_.joinable() || seat_upload_thread_.joinable()) { return; }
        graph_workers_stop_.store(false, std::memory_order_release);
        // The work-ring poller serves only the O1 route-fetch capture (begin_graph is called from
        // the o1_skip_armed branch). DFlash2 Finish and MTP VerifyAccept use the width-independent
        // spec_verify_place path instead; starting this extra tight-poll thread there burned a CPU
        // core throughout prefill and decoding without ever serving a request.
        static const bool o1_ring_requested = [] {
            return std::getenv("NINFER_O1_GRAPH") != nullptr &&
                   std::getenv("NINFER_O1_SKIP") != nullptr;
        }();
        if (graph_enabled_ && o1_ring_requested) {
            graph_service_ = std::thread([this] { graph_service_loop(); });
        }
        if (seat_upload_active_) {
            seat_upload_thread_ = std::thread([this] { seat_upload_loop(); });
        }
    }

    void stop_graph_workers() noexcept {
        std::lock_guard<std::mutex> guard(graph_workers_mutex_);
        if (!graph_service_.joinable() && !seat_upload_thread_.joinable()) { return; }
        graph_workers_stop_.store(true, std::memory_order_release);
        if (graph_service_.joinable()) { graph_service_.join(); }
        if (seat_upload_thread_.joinable()) { seat_upload_thread_.join(); }
        // The graph jobs and raw ExpertStream* registrations belong to the program that is about
        // to be destroyed. Drop them while the worker threads are known to be stopped. Reset the
        // mapped producer/consumer state so a later Engine can start these workers again from a
        // clean generation zero.
        std::fill(seat_upload_streams_.begin(), seat_upload_streams_.end(), nullptr);
        for (auto& previous : seat_upload_previous_) { previous.clear(); }
        graph_jobs_.clear();
        graph_last_wanted_ = 0;
        if (graph_ring_.host != nullptr) { std::memset(graph_ring_.host, 0, graph_ring_.bytes); }
        if (seat_mirror_.host != nullptr) { std::memset(seat_mirror_.host, 0, seat_mirror_.bytes); }
    }

    CpuDoorbellRuntime() {
        const auto selectable = cpu_worker_order(topology_.info(), false).size();
        const char* team_value = std::getenv("NINFER_CPU_TEAM_SIZE");
        std::size_t team = std::max<std::size_t>(1, selectable);
        if (team_value != nullptr && *team_value != '\0') {
            team = std::max<std::size_t>(
                1, std::min(static_cast<std::size_t>(std::strtoul(team_value, nullptr, 10)),
                            selectable));
        }
        wide_ = std::make_unique<CpuExecutor>(
            topology_, plan_cpu_team(topology_.info(), static_cast<std::uint32_t>(team)));
        std::size_t small_team = 4;
        const char* small_value = std::getenv("NINFER_CPU_SMALL_TEAM");
        if (small_value != nullptr && *small_value != '\0') {
            small_team = std::max<std::size_t>(1, static_cast<std::size_t>(
                                                      std::strtoul(small_value, nullptr, 10)));
        }
        small_team = std::min(small_team, team);
        small_ = std::make_unique<CpuExecutor>(
            topology_, plan_cpu_team(topology_.info(), static_cast<std::uint32_t>(small_team)));
        if (std::getenv("NINFER_CPU_TEAM_ACTIVE") != nullptr) {
            active_wide_.emplace(wide_->execution_view().keep_active());
        }
        for (auto& slot : slots_) {
            // One mapped block per slot: input flag at byte 0, result flag at byte 64. The GPU
            // writes the input flag via the stream and waits for the host-written result flag.
            const auto flags = alloc_mapped(128, "flags");
            retired_.push_back(flags);
            slot.in_flag_host = static_cast<std::uint32_t*>(flags.host);
            slot.in_flag_dev  = reinterpret_cast<CUdeviceptr>(flags.dev);
            slot.out_flag_host = reinterpret_cast<std::uint32_t*>(
                static_cast<std::uint8_t*>(flags.host) + 64);
            slot.out_flag_dev  = reinterpret_cast<CUdeviceptr>(
                static_cast<std::uint8_t*>(flags.dev) + 64);
        }
        trace_ = std::getenv("NINFER_SPLIT_TIMING") != nullptr ||
                 std::getenv("NINFER_CPU_DOORBELL_TRACE") != nullptr;
        if (trace_) {
            std::fprintf(stderr,
                         "[doorbell] enabled: slots=%d cpu_team=%zu small_team=%zu mapped-pinned "
                         "hand-off\n",
                         kSlots, team, small_team);
            std::fflush(stderr);
        }
        service_ = std::thread([this] { service_loop(); });
        graph_enabled_ = graph_feature_enabled("NINFER_CPU_DOORBELL_GRAPH");
        if (graph_enabled_) {
            graph_ring_ = alloc_mapped(
                64 + ops::kMoeDoorbellGraphRingEntries * 4U * sizeof(std::uint32_t), "graph ring");
            if (trace_) {
                std::fprintf(stderr,
                             "[doorbell-graph] enabled: captured-body hand-off, ring=%u entries, "
                             "slot planes=%d\n",
                             ops::kMoeDoorbellGraphRingEntries, kSlots);
                std::fflush(stderr);
            }
        }
        seat_upload_active_ = graph_enabled_ && graph_feature_enabled("NINFER_POOL_UPLOAD");
        if (seat_upload_active_) {
            seat_mirror_ = alloc_mapped(kSeatMirrorWords * kSeatMirrorCount * sizeof(std::uint32_t),
                                        "seat mirrors");
            seat_upload_streams_.assign(kAdmitLayerSlots, nullptr);
            seat_upload_previous_.resize(kSeatMirrorCount);
            (void)cudaStreamCreateWithFlags(&seat_upload_side_stream_, cudaStreamNonBlocking);
        }
        ensure_graph_workers();
    }

    void record_failure(const char* message) {
        std::lock_guard<std::mutex> guard(failure_mutex_);
        if (failure_.empty()) { failure_ = message; }
    }
    void throw_if_failed() {
        std::string message;
        {
            std::lock_guard<std::mutex> guard(failure_mutex_);
            message = failure_;
        }
        if (!message.empty()) {
            throw std::runtime_error("cpu doorbell service failed: " + message);
        }
    }

    void service_loop() {
        for (;;) {
            Job job;
            {
                std::unique_lock<std::mutex> lock(queue_mutex_);
                queue_cv_.wait(lock, [this] { return stop_ || !queue_.empty(); });
                if (stop_ && queue_.empty()) { return; }
                job = std::move(queue_.front());
                queue_.pop_front();
            }
            try {
                process(job);
            } catch (const std::exception& error) {
                std::fprintf(stderr,
                             "[cpu-doorbell-fail] cols=%d tokens=%d top_k=%d banks=%u,%u,%u | %s\n",
                             job.cols, job.tokens, job.top_k, job.banks[0], job.banks[1],
                             job.banks[2], error.what());
                std::fflush(stderr);
                record_failure(error.what());
            } catch (...) {
                record_failure("unknown failure in the CPU doorbell service");
            }
            // Release the GPU wait even on failure, or a stream parked on this generation would
            // never make progress and the exception could never reach the layer thread.
            store_flag(job.out_flag, job.gen);
        }
    }

    void process(const Job& job) {
        const auto wait_begin = std::chrono::steady_clock::now();
        std::uint32_t spins = 0;
        while (!flag_reached(job.in_flag, job.gen)) {
            _mm_pause();
            if ((++spins & 0xfffU) == 0) { std::this_thread::yield(); }
        }
        const double wait_ms = std::chrono::duration<double, std::milli>(
                                   std::chrono::steady_clock::now() - wait_begin)
                                   .count();
        process_ready(job, wait_ms);
    }

    // The CPU half once the input is known to be published (the host-FIFO path waits on the slot
    // flag first; the captured-graph path reaches it from the work ring, which already carries the
    // system-scope fence of the signal kernel).
    void process_ready(const Job& job, double wait_ms) {
        const int cols = job.cols, tokens = job.tokens, top_k = job.top_k;
        const int count = job.experts;
        Tensor x_cpu(const_cast<std::uint16_t*>(job.x), Device::cpu(), DType::BF16, {cols, tokens});
        Tensor out_cpu(job.out, Device::cpu(), DType::FP32, {cols, tokens});
        Tensor ids_cpu(const_cast<std::int32_t*>(job.ids), Device::cpu(), DType::I32, {top_k, tokens});
        Tensor coef_cpu(const_cast<float*>(job.coefficients), Device::cpu(), DType::FP32,
                        {top_k, tokens});
        Tensor mask_cpu(const_cast<std::int32_t*>(job.mask.data()), Device::cpu(), DType::I32,
                        {count});
        ops::ExpertRoutes routes_cpu{ids_cpu, coef_cpu};
        std::vector<std::int32_t> wanted;
        {
            std::vector<bool> seen(static_cast<std::size_t>(count), false);
            const std::size_t values = static_cast<std::size_t>(top_k) * tokens;
            for (std::size_t i = 0; i < values; ++i) {
                const auto expert = job.ids[i];
                if (expert < 0 || expert >= count) { continue; }
                if (job.mask[static_cast<std::size_t>(expert)] != 0) { continue; }
                if (seen[static_cast<std::size_t>(expert)]) { continue; }
                seen[static_cast<std::size_t>(expert)] = true;
                wanted.push_back(expert);
            }
        }
        graph_last_wanted_ = static_cast<int>(wanted.size());
        using models::text_arch::execution::ExpertMatrixRole;
        const auto ensure_begin = std::chrono::steady_clock::now();
        for (const auto role : {ExpertMatrixRole::Gate, ExpertMatrixRole::Up,
                                ExpertMatrixRole::Down}) {
            const auto index =
                role == ExpertMatrixRole::Gate ? 0 : (role == ExpertMatrixRole::Up ? 1 : 2);
            job.host->ensure(ExpertBankId{job.banks[static_cast<std::size_t>(index)]}, wanted,
                             nullptr);
        }
        const double ensure_ms = std::chrono::duration<double, std::milli>(
                                     std::chrono::steady_clock::now() - ensure_begin)
                                     .count();
        double cpu_ms = 0.0;
        // The synchronous path gives the CPU op a zero-initialised vector every layer, and the op is
        // allowed to leave a token untouched; the mapped plane is reused, so it must be cleared here
        // for the two paths to agree for every subset/shape, not only for the current fast kernel.
        std::memset(job.out, 0, job.out_bytes);
        if (!wanted.empty()) {
            const auto bytes = ops::split_routed_swiglu_workspace_capacity_bytes(
                job.profile, ops::ExpertSubsetKind::MaskZeros, tokens, tokens);
            std::vector<std::byte> scratch(bytes + 256);
            const auto base    = reinterpret_cast<std::uintptr_t>(scratch.data());
            const auto aligned = (256 - (base & 255)) & 255;
            MemoryArena arena(MemorySpan{scratch.data() + aligned, bytes, Device::cpu()});
            ops::CpuSwiGLUExperts views;
            views.gate = job.host->experts(ExpertBankId{job.banks[0]}).gate_up;
            views.up   = job.host->experts(ExpertBankId{job.banks[1]}).gate_up;
            views.down = job.host->experts(ExpertBankId{job.banks[2]}).gate_up;
            const auto& cpu_view =
                wanted.size() <= kSmallExperts ? small_->execution_view() : wide_->execution_view();
            const auto cpu_begin = std::chrono::steady_clock::now();
            ops::routed_swiglu(x_cpu, job.profile, views, routes_cpu,
                               ops::ExpertSubset{ops::ExpertSubsetKind::MaskZeros, mask_cpu}, out_cpu,
                               arena, cpu_view);
            cpu_ms = std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - cpu_begin)
                         .count();
        }
        if (trace_) {
            // Decode and prefill have different service profiles; keep their averages apart so a
            // mixed window cannot attribute a prefill chunk's arithmetic to a decode layer.
            static double acc_wait[2] = {}, acc_fill[2] = {}, acc_cpu[2] = {}, acc_experts[2] = {};
            static std::uint64_t calls[2] = {};
            const int kind = tokens <= 2 ? 0 : 1;
            acc_wait[kind] += wait_ms;
            acc_fill[kind] += ensure_ms;
            acc_cpu[kind] += cpu_ms;
            acc_experts[kind] += static_cast<double>(wanted.size());
            if (++calls[kind] % 40 == 0) {
                std::fprintf(stderr,
                             "[doorbell-svc] %s input_wait=%.3fms fill=%.3fms compute=%.3fms "
                             "experts=%.2f per layer (%d tokens)\n",
                             kind == 0 ? "decode" : "prefill", acc_wait[kind] / 40.0,
                             acc_fill[kind] / 40.0, acc_cpu[kind] / 40.0, acc_experts[kind] / 40.0,
                             tokens);
                std::fflush(stderr);
                acc_wait[kind] = acc_fill[kind] = acc_cpu[kind] = acc_experts[kind] = 0.0;
            }
        }
    }

    CpuTopology topology_;
    std::unique_ptr<CpuExecutor> wide_;
    std::unique_ptr<CpuExecutor> small_;
    std::optional<CpuExecutionView::ActiveScope> active_wide_;
    Slot slots_[kSlots];
    std::vector<MappedBuffer> retired_;
    int next_slot_ = 0;
    std::uint32_t gen_ = 0;
    bool trace_ = false;
    std::mutex queue_mutex_;
    std::condition_variable queue_cv_;
    std::deque<Job> queue_;
    bool stop_ = false;
    std::thread service_;
    std::mutex failure_mutex_;
    std::string failure_;
    // captured-graph mode
    bool graph_enabled_ = false;
    Slot graph_slots_[kSlots];
    int next_graph_slot_ = 0;
    MappedBuffer graph_ring_;
    std::vector<std::array<std::unique_ptr<Job>, kSlots>> graph_jobs_;
    std::thread graph_service_;
    int graph_last_wanted_ = 0;
    // graph-native pool admission prototype (NINFER_POOL_ADMIT)
    std::vector<std::unique_ptr<AdmitLayer>> admit_layers_;
    std::vector<AdmitShadow> admit_shadow_;
    // NINFER_POOL_UPLOAD prototype: mapped seat mirrors for all 41 layer slots x 3 runs +
    // upload thread (the 41st is the fused MTP draft block).
    // Fixed-capacity layout shared with the device publisher (ninfer/ops/moe_pool_admit.h).
    // done_gen lives on its own cache line: the host writes it while the device writes gen/data in
    // the first lines, and sharing a line let the host's writeback clobber the device's gen update.
    static constexpr std::size_t kSeatMirrorWords = ops::kMoePoolSeatMirrorWords;
    static constexpr std::size_t kSeatMirrorDoneWord = ops::kMoePoolSeatMirrorDoneWord;
    static constexpr std::size_t kSeatMirrorValuesWord = ops::kMoePoolSeatMirrorValuesWord;
    static constexpr std::size_t kSeatMirrorIdWord = ops::kMoePoolSeatMirrorIdWord;
    static constexpr std::size_t kSeatMirrorCount = kAdmitLayerSlots * 3;
    MappedBuffer seat_mirror_;
    std::thread seat_upload_thread_;
    std::vector<ExpertStream*> seat_upload_streams_;                 // per layer_slot (gate/3)
    std::vector<std::vector<std::int32_t>> seat_upload_previous_;    // per layer_slot*3 + run
    cudaStream_t seat_upload_side_stream_ = nullptr;
    bool seat_upload_active_ = false;
    // Graph workers hold raw ExpertStream pointers, so their lifetime is tied to the model rather
    // than to the leaked process-lifetime runtime. stop_graph_workers() joins them before
    // ModelInstance tears those objects down; a later Engine restarts them through instance().
    std::mutex graph_workers_mutex_;
    std::atomic<bool> graph_workers_stop_{false};
};

// port (sm_89): the CPU half of a gate/up/down layer.
//
// The fused form's host half (host_routed_ffn) reads one bank: the pool run it complements, its
// completion mask and the tier's entry image for that run. This form has three of everything, so the
// same steps are taken per run: fill the tier with the experts this half will compute, then address
// each matrix through its own bank's view. Everything else - the CPU team, the FP32 term, the merge
// into the BF16 residual - is the same arithmetic and the same order, because a route served here
// must produce the value the Device half would have produced for it.
void split_host_routed_ffn(const HostRoutedFetch& fetch, const RoutedMoeParameters& moe,
                           const ops::ExpertSubset& subset, const Tensor& gpu_term,
                           Tensor& residual, DeviceExecutionView execution, void* host_term_device,
                           std::vector<float>* debug_host_out = nullptr) {
    auto* host = moe.stream->host();
    if (host == nullptr) { throw std::runtime_error("split host routed ffn: no host tier"); }
    const auto cols   = residual.ne[0];
    const auto tokens = residual.ne[1];
    const auto top_k  = moe.profile.routed.top_k;
    const auto stream = execution.stream;
    const auto count  = moe.stream->count();
    using models::text_arch::execution::ExpertMatrixRole;

    static const auto cpu_team = [] {
        static CpuTopology topology;
        const auto selectable = cpu_worker_order(topology.info(), false).size();
        const char* value     = std::getenv("NINFER_CPU_TEAM_SIZE");
        if (value != nullptr && *value != '\0') {
            const auto wanted = static_cast<std::size_t>(std::strtoul(value, nullptr, 10));
            return std::max<std::size_t>(1, std::min(wanted, selectable));
        }
        return std::max<std::size_t>(1, selectable);
    }();
    static CpuTopology topology;
    static CpuExecutor executor(topology,
                                plan_cpu_team(topology.info(), static_cast<std::uint32_t>(cpu_team)));
    // The wide team is sized for the prefill form (many routes per layer), the small one for the
    // decode half (a route or two). On this box the split makes the small team the common case, so
    // its width is the number the CPU half's whole cost is made of: measured 297.7 us per expert at
    // four lanes (33 GFLOPS) against 126 us for the upload it would replace. NINFER_CPU_SMALL_TEAM
    // is a measurement switch, not a policy - the default stays four.
    static constexpr std::size_t kSmallExperts = 4;
    static const std::size_t kSmallTeam        = [] {
        const char* value = std::getenv("NINFER_CPU_SMALL_TEAM");
        if (value != nullptr && *value != '\0') {
            const auto wanted = static_cast<std::size_t>(std::strtoul(value, nullptr, 10));
            return std::max<std::size_t>(1, wanted);
        }
        return std::size_t{4};
    }();
    static CpuExecutor small_executor(
        topology, plan_cpu_team(topology.info(),
                                static_cast<std::uint32_t>(std::min(kSmallTeam, cpu_team))));
    const auto cpu       = executor.execution_view();
    const auto cpu_small = small_executor.execution_view();
    static std::optional<CpuExecutionView::ActiveScope> sticky_team;
    if (std::getenv("NINFER_CPU_TEAM_ACTIVE") != nullptr && !sticky_team) {
        sticky_team.emplace(cpu.keep_active());
    }

    std::vector<float> host_out(static_cast<std::size_t>(cols) * tokens);
    std::vector<float> host_gpu(static_cast<std::size_t>(cols) * tokens);
    Tensor x_cpu(const_cast<std::uint16_t*>(fetch.x.data()), Device::cpu(), DType::BF16,
                 {cols, tokens});
    Tensor out_cpu(host_out.data(), Device::cpu(), DType::FP32, {cols, tokens});
    ops::ExpertRoutes routes_cpu{
        Tensor(const_cast<std::int32_t*>(fetch.ids.data()), Device::cpu(), DType::I32, {top_k, tokens}),
        Tensor(const_cast<float*>(fetch.coefficients.data()), Device::cpu(), DType::FP32,
               {top_k, tokens})};

    // The experts this half computes: the routes the mask excluded, which on this form means "no
    // address in any of the three runs".
    std::vector<std::int32_t> wanted;
    {
        const auto* mask = subset.kind == ops::ExpertSubsetKind::MaskZeros && subset.mask.data
                               ? static_cast<const std::int32_t*>(subset.mask.data)
                               : nullptr;
        std::vector<bool> seen(static_cast<std::size_t>(count), false);
        for (std::size_t i = 0; i < fetch.ids.size(); ++i) {
            const auto expert = fetch.ids[i];
            if (expert < 0 || static_cast<std::size_t>(expert) >= seen.size()) { continue; }
            if (mask != nullptr && mask[expert] != 0) { continue; }
            if (seen[static_cast<std::size_t>(expert)]) { continue; }
            seen[static_cast<std::size_t>(expert)] = true;
            wanted.push_back(expert);
        }
    }
    // One fill per run: each run's bank holds its own matrix, so the tier decides per bank what it
    // can keep. A tier addressed in place answers immediately (the artifact's pages already are the
    // image), which is why this costs nothing on an artifact that lives in one container.
    const auto ensure_begin = std::chrono::steady_clock::now();
    for (const auto role : {ExpertMatrixRole::Gate, ExpertMatrixRole::Up, ExpertMatrixRole::Down}) {
        host->ensure(ExpertBankId{moe.stream->split_bank(role)}, wanted, nullptr);
    }
    const auto ensure_ms = std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - ensure_begin).count();
    const bool timing = std::getenv("NINFER_SPLIT_TIMING") != nullptr;

    double cpu_ms = 0.0;
    if (!wanted.empty()) {
        const auto bytes = ops::split_routed_swiglu_workspace_capacity_bytes(
            moe.profile.routed, ops::ExpertSubsetKind::MaskZeros, tokens, tokens);
        std::vector<std::byte> scratch(bytes + 256);
        const auto base    = reinterpret_cast<std::uintptr_t>(scratch.data());
        const auto aligned = (256 - (base & 255)) & 255;
        MemoryArena arena(MemorySpan{scratch.data() + aligned, bytes, Device::cpu()});
        ops::CpuSwiGLUExperts views;
        views.gate = host->experts(ExpertBankId{moe.stream->split_bank(ExpertMatrixRole::Gate)})
                         .gate_up;
        views.up = host->experts(ExpertBankId{moe.stream->split_bank(ExpertMatrixRole::Up)}).gate_up;
        views.down =
            host->experts(ExpertBankId{moe.stream->split_bank(ExpertMatrixRole::Down)}).gate_up;
        const auto& cpu_view = wanted.size() <= kSmallExperts ? cpu_small : cpu;
        const auto cpu_begin = std::chrono::steady_clock::now();
        ops::routed_swiglu(x_cpu, moe.profile.routed, views, routes_cpu, subset, out_cpu, arena,
                           cpu_view);
        cpu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                          cpu_begin)
                     .count();
    }
    // The span the ratio is judged by: the fill plus the arithmetic, i.e. everything this layer did
    // on the CPU side of the split. Recorded even when it is zero, so "the half did nothing" is said
    // out loud instead of being indistinguishable from "the half was not measured".
    const double cpu_span_ms = ensure_ms + cpu_ms;
    // ledger 109: the CPU half split into its two halves per layer, in the same `[gap]` form as the
    // rest - fill (the tier read that makes the expert's bytes addressable on the host) against the
    // arithmetic. Observation only.
    if (std::getenv("NINFER_GAP_SPLIT") != nullptr) {
        std::fprintf(stderr, "[gap] cpu_half.fill us=%.0f layer=%d ffn=1 experts=%zu\n",
                     ensure_ms * 1000.0, moe.stream->bank_index(), wanted.size());
        std::fprintf(stderr, "[gap] cpu_half.compute us=%.0f layer=%d ffn=1 experts=%zu tokens=%d\n",
                     cpu_ms * 1000.0, moe.stream->bank_index(), wanted.size(), tokens);
        std::fflush(stderr);
    }
    // port (sm_89): the fill and the arithmetic, per layer, as they were measured. `[cpu-path]`
    // prints two EWMAs from different windows (`span` is a best-observation, `compute` an EWMA), so
    // their difference is not the fill - and the fill is exactly what decides whether the CPU half is
    // slow or the artifact is. This line is one observation, not an average.
    if (std::getenv("NINFER_SPLIT_TIMING") != nullptr) {
        static std::uint64_t cpu_half_calls = 0;
        if (++cpu_half_calls % 8 == 0) {
            std::fprintf(stderr,
                         "[cpu-half] experts=%zu tokens=%d fill=%.3fms compute=%.3fms per expert "
                         "fill=%.1fus compute=%.1fus\n",
                         wanted.size(), tokens, ensure_ms, cpu_ms,
                         wanted.empty() ? 0.0 : ensure_ms * 1000.0 / static_cast<double>(wanted.size()),
                         wanted.empty() ? 0.0 : cpu_ms * 1000.0 / static_cast<double>(wanted.size()));
            std::fflush(stderr);
        }
    }
    if (cpu_path_switch() == CpuPathSwitch::On) {
        auto& ledger = cpu_path_ledger();
        ledger.note_layer_cpu(static_cast<int>(wanted.size()), tokens, cpu_span_ms, cpu_ms);
        // Decision 5's port, assembled from what was measured THIS layer: the region is sized for the
        // shape the model actually has (banks, slots per bank, runs) and the share that is actually
        // cold. Nothing here is a constant, and nothing on the prediction side decides its own size -
        // the same rule as the KV and expert-pool budgets.
        {
            PrefetchSignals signals;
            signals.cold_share     = moe.stream->residency_rate();
            signals.hit_rate       = moe.stream->prefetch_rate();
            signals.cpu_share      = ledger.routes_seen != 0
                                         ? static_cast<double>(ledger.cpu_routes) /
                                               static_cast<double>(ledger.routes_seen)
                                         : -1.0;
            // False until the device-side placement exists: a region that nothing stages into earns
            // nothing, and the decisions below say so instead of paying for it.
            signals.staging_reachable   = false;
            signals.freeze_active       = moe.stream->frozen();
            signals.lanes = static_cast<int>(ninfer::current_dynamic_state_lanes());
            signals.top_k               = top_k;
            signals.runs_per_layer      = static_cast<int>(moe.stream->runs());
            signals.pool_slots_per_bank = static_cast<int>(moe.stream->pool_slots_per_bank());
            note_prefetch_signals(signals);
            const auto sizing = decide_prefetch_slots();
            static int reports = 0;
            if (++reports % 64 == 0) {
                std::fprintf(stderr,
                             "[ctl] prefetch port: cold=%.1f%% hit=%.1f%% cpu=%.1f%% runs=%d "
                             "banks=%u slots_bank=%u -> %d slot(s)/bank (reason=%d)\n",
                             signals.cold_share >= 0.0 ? 100.0 * signals.cold_share : -1.0,
                             signals.hit_rate >= 0.0 ? 100.0 * signals.hit_rate : -1.0,
                             signals.cpu_share >= 0.0 ? 100.0 * signals.cpu_share : -1.0,
                             signals.runs_per_layer,
                             static_cast<unsigned>(moe.stream->pool_banks()),
                             static_cast<unsigned>(moe.stream->pool_slots_per_bank()),
                             sizing.slots_per_bank, sizing.reason);
                std::fflush(stderr);
            }
        }
    }
    (void)ensure_ms;
    // NINFER_PREFILL_CPU_SHARE_EQ diagnostic: hand the CPU half's own FP32 term back to the caller
    // so it can be compared with the Device kernels on exactly the same route subset.
    if (debug_host_out != nullptr) { *debug_host_out = host_out; }
    if (host_term_device != nullptr) {
        const auto write_begin = std::chrono::steady_clock::now();
        core::copy_bytes(host_term_device, host_out.data(), host_out.size() * sizeof(float),
                         core::TransferDirection::HostToDevice, stream);
        ops::moe_merge_host_term(host_term_device, gpu_term.data, residual.data,
                                 static_cast<int>(host_out.size()), stream);
        if (timing) {
            static std::uint64_t calls = 0;
            static double acc[2]       = {0.0, 0.0};
            const auto write_ms        = std::chrono::duration<double, std::milli>(
                                             std::chrono::steady_clock::now() - write_begin)
                                             .count();
            acc[0] += cpu_ms;
            acc[1] += write_ms;
            timeline().host_cpu += cpu_ms;
            timeline().host_write += write_ms;
            if (++calls % 40 == 0) {
                const auto& stats = host->stats();
                std::fprintf(stderr,
                             "[host] cpu=%.2fms write=%.2fms (device merge) per token; split form; "
                             "arena=%u slots hit=%llu miss=%llu evict=%llu\n",
                             acc[0], acc[1], host->slot_capacity(),
                             static_cast<unsigned long long>(stats.hits),
                             static_cast<unsigned long long>(stats.misses),
                             static_cast<unsigned long long>(stats.evictions));
                // P3: the ratio this actuator reached, on its own line. The numerator is the routes
                // the CPU half computed, the denominator the routes the layers had; `span` and
                // `upload` are per token (40 layers), the two numbers the next decision is priced
                // with - what the CPU side cost and what the link was relieved of.
                static double acc_span = 0.0;
                static std::uint64_t acc_up = 0;
                acc_span += cpu_span_ms;
                acc_up += moe.stream->last_cost().upload_bytes;
                const auto& ledger = cpu_path_ledger();
                // `upload` is what the pool still moved, and it is a window figure. The relief is
                // CUMULATIVE, because the ratio takes a route about once in five hundred: a route
                // the CPU half computed never reaches the uploader, so a window of forty tokens
                // reads zero whether the half relieved a kilobyte or a gigabyte. One route is the
                // gate, up and down image, so it is three slots of the tier.
                const auto relieved = static_cast<std::uint64_t>(ledger.cpu_routes) * 3U *
                                      host->slot_bytes();
                std::fprintf(stderr,
                             "[host] cpu share=%.1f%% (%llu/%llu routes) span=%.2fms/token "
                             "upload=%llu KiB/token relieved=%llu MiB total\n",
                             ledger.routes_seen == 0
                                 ? 0.0
                                 : 100.0 * static_cast<double>(ledger.cpu_routes) /
                                       static_cast<double>(ledger.routes_seen),
                             static_cast<unsigned long long>(ledger.cpu_routes),
                             static_cast<unsigned long long>(ledger.routes_seen), acc_span,
                             static_cast<unsigned long long>(acc_up / 1024U),
                             static_cast<unsigned long long>(relieved >> 20U));
                acc_span = 0.0;
                acc_up   = 0;
                acc[0] = acc[1] = 0.0;
            }
        }
        return;
    }
    // No device merge: bring the Device term down and fold it here, in the same order the device
    // epilogue uses (BF16 residual, then the host term, then the Device term, one RNE rounding).
    const auto join_begin = std::chrono::steady_clock::now();
    core::copy_bytes(host_gpu.data(), gpu_term.data, host_gpu.size() * sizeof(float),
                     core::TransferDirection::DeviceToHost, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto join_ms = std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - join_begin).count();
    const auto merge_begin = std::chrono::steady_clock::now();
    std::vector<std::uint16_t> packed(host_out.size());
    for (std::size_t i = 0; i < host_out.size(); ++i) {
        const float sum = (__bfloat162float(__ushort_as_bfloat16(fetch.residual[i])) + host_out[i]) +
                          host_gpu[i];
        std::uint32_t bits = 0;
        std::memcpy(&bits, &sum, sizeof(bits));
        const std::uint32_t lsb = (bits >> 16) & 1u;
        bits += 0x7fffu + lsb;
        packed[i] = static_cast<std::uint16_t>(bits >> 16);
    }
    const auto merge_ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - merge_begin).count();
    const auto write_begin = std::chrono::steady_clock::now();
    core::copy_bytes(residual.data, packed.data(), packed.size() * sizeof(std::uint16_t),
                     core::TransferDirection::HostToDevice, stream);
    if (timing) {
        static std::uint64_t calls = 0;
        static double acc[5]       = {0.0, 0.0, 0.0, 0.0, 0.0};
        acc[0] += cpu_ms;
        acc[1] += join_ms;
        acc[2] += merge_ms;
        acc[3] += std::chrono::duration<double, std::milli>(
                      std::chrono::steady_clock::now() - write_begin).count();
        acc[4] += ensure_ms;
        if (++calls % 40 == 0) {
            std::fprintf(stderr,
                         "[host] cpu=%.2fms join=%.2fms merge=%.2fms write=%.2fms ensure=%.2fms "
                         "per token; split form\n",
                         acc[0], acc[1], acc[2], acc[3], acc[4]);
            for (double& value : acc) { value = 0.0; }
        }
    }
}

// Default-on switch for the single-column MoE fusions. Unset (or empty) means ON, which is the
// shipped default now that both arms measured a single-stream win on this artifact (+2.3% at 200
// tokens, +3.7% at 400) and bit-identical ids over 200 tokens. `=0` restores the pre-fusion form so
// the A/B stays reproducible without rebuilding. Only the decode width takes the fused legs; the
// `columns == 1` guard at the call sites is unchanged.
bool moe_fusion_default_on(const char* name) {
    const char* value = std::getenv(name);
    if (value == nullptr || value[0] == '\0') { return true; }
    return value[0] != '0';
}

// NINFER_PREFILL_CPU_SHARE (default unset / 0 = off): Strata-like prefill CPU share. A prefill
// layer's routed experts are sized by how many of the chunk's tokens route to them. The ones with at
// most this many routed rows are kept OFF the Device mask: the existing split-layer form then runs
// the Device half over the remaining experts and hands exactly these experts to the CPU half, both
// concurrently, and the one merge folds residual + host term + Device term. Unset keeps every route
// on the Device - the byte-for-byte pre-existing path.
//
// This is a prototype switch, not a winning lever yet: the CPU half is only a win if the GPU time
// its experts no longer cost exceeds the extra work the split form pays for them (the x / residual
// D2H, the CPU kernels, the host-term H2D and the merge). NINFER_PREFILL_CPU_SHARE_DIAG prints the
// per-layer n_e histogram the threshold is chosen from.
int prefill_cpu_share_threshold() {
    static const int value = [] {
        const char* v = std::getenv("NINFER_PREFILL_CPU_SHARE");
        if (v == nullptr || *v == '\0') { return 0; }
        const long parsed = std::strtol(v, nullptr, 10);
        return parsed > 0 ? static_cast<int>(parsed) : 0;
    }();
    return value;
}

bool prefill_cpu_share_diag() {
    static const bool value = std::getenv("NINFER_PREFILL_CPU_SHARE_DIAG") != nullptr;
    return value;
}

// port (sm_89): one layer of the Qwen4Exp form.
//
// The artifact keeps three routed banks (gate, up, down) and the shared expert as its own Linear
// triple, and the router and the shared logit in two parents - parameters.cpp has already copied
// those two into the one [E+1,H] control matrix the routing op reads. The layer is therefore:
//
//   routes, coefficient := topk_softmax_route(hidden, control)
//   residual            += routed_swiglu(gate, up, down, routes)
//   shared               = down( silu(gate*x) * up*x )
//   residual            += coefficient * shared
//
// The routed term has three shapes, exactly as the fused form's does:
//
//   resident    every run holds every expert: one masked-free pass into the residual;
//   split       the pool holds what it can, the pinned tier the rest and the CPU half the remainder
//               - the Device pass writes its FP32 term, the CPU half its own, and one merge folds
//               residual + cpu + device so the layer rounds once;
//   fallback    a run has no seat at all: the whole routed term is the CPU half's.
//
// The fused form folds the shared term into the routed epilogue's FP32 accumulator and rounds once.
// This form cannot: the shared expert is its own projection pair, so its result is a BF16 matrix that
// is added afterwards. That second rounding is the one numerical difference between the two forms,
// and it is stated here rather than hidden. It is also the same in all three shapes, which is why a
// route computed on the CPU and one computed on the Device still land in the same layer arithmetic.
void split_moe_ffn(const Tensor& hidden, const RoutedMoeParameters& moe, Tensor& residual,
                   WorkspaceArena& workspace, DeviceExecutionView execution,
                   const RoutedMoeParameters* predict_next, int loop_pass = -1,
                   int loop_layer = -1) {
    // port (sm_89): where a prefill FFN layer's 70-100 ms goes. The layer wall already proved it is
    // all FFN, the fill and the upload legs account for 17 ms of it and the kernels for 0.8 ms, so
    // the remaining sections are separated here: route read-back (which is the layer's one
    // synchronise), the expert-stream ensure, the routed GEMM plus the CPU half, and the shared pair.
    const auto ffn_t0     = std::chrono::steady_clock::now();
    auto ffn_t_fetch     = ffn_t0;
    auto ffn_t_ensure    = ffn_t0;
    auto ffn_t_mask      = ffn_t0;
    auto ffn_t_dev       = ffn_t0;
    auto ffn_t_gemm      = ffn_t0;
    // ledger 105: the `route` bucket split into what the host issued and what it waited for. The
    // bucket is ms(t0, t_fetch) and it is 485-1665 ms a layer at chunk 4096, which is far too much
    // for a 128 KiB D2H - so it is not a copy cost, it is the drain behind the copy. These four
    // numbers say which part it is. All four are observation only: no call, no ordering and no
    // synchronise differs from what it was.
    //   route.ids   the ids D2H *issue* only: one cudaMemcpyAsync out of the route tensor, or, on the
    //               four-buffer form, one pack kernel plus one block copy (per layer, not per chunk)
    //   route.mask  the host mask/placement build in this function: three split_mask_host reads and
    //               the missing-route count over top_k x columns
    //   route.table the publish leg of ensure_split from the stream: the host table build, the 2 KiB
    //               placement H2D and the moe_expand_expert_placements submission, all three runs
    //   route.wait  the cudaStreamSynchronize behind the ids copy (ffn.cpp, fetch_ids_only) - the
    //               layer's one sync, and the point where the previous layer's GEMM, the upload
    //               turns' stream-waits and the arena's in_flight_ settle guard are all drained
    // `route.pre` is the remainder of the bucket (allocations, the router launch, the ring and fill
    // submissions), derived by subtraction so the five numbers add up to the bucket.
    double route_ids_ms   = 0.0;
    double route_mask_ms  = 0.0;
    double route_table_ms = 0.0;
    double route_wait_ms  = 0.0;
    const auto stream       = execution.stream;
    // The MoE entry tensor by name: the probe hc-input dump is assumed to be this one, and
    // whether the two hashes match decides "epilogue coefficients" against "wrong tensor".
    verify_dump("moe-entry", hidden, hidden.ne[0],
                static_cast<std::int32_t>(hidden.nb[1]), hidden.ne[1], 0, stream);
    const auto columns      = hidden.ne[1];
    const auto& routed      = moe.profile.routed;
    const auto top_k        = routed.top_k;
    const auto hidden_rows  = routed.ffn.hidden;
    const auto intermediate = routed.ffn.intermediate;
    if (!moe.split.has_value()) {
        throw std::invalid_argument(moe.profile.routed.experts > 0
                                        ? "split MoE layer has no split description"
                                        : "split MoE layer has an empty routed profile");
    }

    Tensor ids          = workspace.alloc(DType::I32, {top_k, columns});
    Tensor coefficients = workspace.alloc(DType::FP32, {top_k, columns});
    Tensor shared_coeff = workspace.alloc(DType::FP32, {columns});
    ops::ExpertRoutes routes{ids, coefficients};
    const ops::RouteProfile route_profile{hidden_rows, routed.experts, top_k};
    // Process-level switches read once: with ~104 NINFER_* variables in the recipe environment a
    // per-layer std::getenv in these hot paths is a measurable host cost on its own.
    static const bool route_debug = std::getenv("NINFER_ROUTE_DEBUG") != nullptr;
    static const bool spec_trace_env = std::getenv("NINFER_SPEC_TRACE") != nullptr;
    static const bool route_adaptive_debug_env =
        std::getenv("NINFER_ROUTE_ADAPTIVE_DEBUG") != nullptr;
    static const bool split_timing_env = std::getenv("NINFER_SPLIT_TIMING") != nullptr;
    static const bool gap_split_env = std::getenv("NINFER_GAP_SPLIT") != nullptr;
    static const bool stage_timing_env = std::getenv("NINFER_STAGE_TIMING") != nullptr;
    static const bool route_split_env = std::getenv("NINFER_ROUTE_SPLIT") != nullptr;
    static const bool devroute_debug_env = std::getenv("NINFER_DEVROUTE_DEBUG") != nullptr;
    static const bool mask_count_env = std::getenv("NINFER_MASK_COUNT") != nullptr;
    static const bool pool_seat_allgpu_env =
        std::getenv("NINFER_POOL_SEAT_ALLGPU") != nullptr;
    static const char* const host_leg_prefill_env = std::getenv("NINFER_HOST_LEG_PREFILL");
    static const bool graph_trace_env = std::getenv("NINFER_GRAPH_TRACE") != nullptr;
    static const bool layer_graph_report_env =
        std::getenv("NINFER_LAYER_GRAPH_REPORT") != nullptr;
    static const bool host_merge_cpu_env = std::getenv("NINFER_HOST_MERGE_CPU") != nullptr;
    if (route_debug) {
        // Entry probe: is the MoE input already non-finite before this layer touches the arena?
        std::vector<std::uint16_t> entry(static_cast<std::size_t>(hidden.ne[0]) * columns);
        core::copy_bytes(entry.data(), hidden.data, entry.size() * sizeof(std::uint16_t),
                         core::TransferDirection::DeviceToHost, execution.stream);
        CUDA_CHECK(cudaStreamSynchronize(execution.stream));
        int first_bad = -1;
        std::size_t bad_tokens = 0;
        for (int t = 0; t < columns; ++t) {
            std::size_t bad = 0;
            for (int r = 0; r < hidden.ne[0]; ++r) {
                if ((entry[static_cast<std::size_t>(t) * hidden.ne[0] + r] & 0x7f80U) == 0x7f80U) {
                    ++bad;
                }
            }
            if (bad != 0) {
                ++bad_tokens;
                if (first_bad < 0) { first_bad = t; }
            }
        }
        std::fprintf(stderr, "[split-entry] columns=%d bad_tokens=%zu first=%d\n", columns,
                     bad_tokens, first_bad);
        std::fflush(stderr);
    }
    if (route_debug) {
        // Sentinel fill, so the dump below can tell "the router never wrote this token" from "the
        // router wrote a non-finite number": 12345 cannot come out of a softmax.
        const std::vector<float> sentinel(static_cast<std::size_t>(top_k) * columns, 12345.0F);
        const std::vector<std::int32_t> sentinel_ids(static_cast<std::size_t>(top_k) * columns, -777);
        core::copy_bytes(coefficients.data, sentinel.data(), sentinel.size() * sizeof(float),
                         core::TransferDirection::HostToDevice, execution.stream);
        core::copy_bytes(ids.data, sentinel_ids.data(), sentinel_ids.size() * sizeof(std::int32_t),
                         core::TransferDirection::HostToDevice, execution.stream);
        CUDA_CHECK(cudaStreamSynchronize(execution.stream));
    }
    // ledger 123: the placement vote and the pool's residency are known before the router runs, so
    // the ids read-back can be issued behind it here and consumed at the point that needs the ids.
    const bool streaming                = moe.stream != nullptr;
    // P4.2a: the permanent-partition form is the resident form for a split stream too. Once the pivot
    // has installed the fixed partition every route of a decode step has exactly one address - a pool
    // seat or a held tier page - so the pass can read the whole layer and add it into the residual
    // with no route ids on the host and no CPU half. Prefill keeps the split path: host_leg_decode()
    // is false for columns > 1, so the upload-turn prefill stays exactly on today's path.
    // Opt-in for the routed_swiglu (token-kernel) GGML MoE path: force the resident branch so
    // the layer runs through ops::routed_swiglu and its fast kernels; ensure() installs the
    // routed experts first. NINFER_MOE_RESIDENT=0 restores the split path.
    static const char* const resident_switch = std::getenv("NINFER_MOE_RESIDENT");
    const bool force_resident = resident_switch != nullptr && resident_switch[0] != '0';
    const bool resident = force_resident || !streaming || moe.stream->fully_resident() ||
                          moe.stream->host_leg_decode(columns);
    if (spec_trace_env && ::mtp_draft_block() && columns <= 8) {
        std::fprintf(stderr,
                     "[spec-mtp] split draft-block enter columns=%d bank=%u resident=%d host_leg=%d "
                     "fully=%d spec_graph=%d\n",
                     columns, moe.stream ? moe.stream->bank_index() : 0U, resident ? 1 : 0,
                     moe.stream && moe.stream->host_leg_decode(columns) ? 1 : 0,
                     moe.stream && moe.stream->fully_resident() ? 1 : 0,
                     spec_verify_graph() ? 1 : 0);
        std::fflush(stderr);
    }
    if (route_adaptive_debug_env && columns <= 8) {
        static std::atomic<int> entry_logs{0};
        if (entry_logs.fetch_add(1) < 16) {
            std::fprintf(stderr,
                         "[split-entry] columns=%d bank=%u streaming=%d fully_res=%d host_leg=%d "
                         "resident=%d adaptive_enabled=%d\n",
                         columns, moe.stream ? moe.stream->bank_index() : 0U, streaming ? 1 : 0,
                         moe.stream && moe.stream->fully_resident() ? 1 : 0,
                         moe.stream && moe.stream->host_leg_decode(columns) ? 1 : 0,
                         resident ? 1 : 0,
                         ninfer::expert_route_adaptive_enabled() ? 1 : 0);
            std::fflush(stderr);
        }
    }
    // P4.2c: the permanent-partition resident form (host_leg_decode) is the form the seat-preserve
    // recipe runs on decode. Its routed_swiglu call is a fixed device sequence for a fixed set of
    // buffer addresses, so it can ride the same per-bank LayerGraphs cache the split/fused forms
    // use, skipping routed_swiglu's whole host-side construction on a replay. Off by default:
    // NINFER_HOST_LEG_LAYER_GRAPH=1 opts in, and only the single-column host-leg form is wrapped.
    static const bool host_leg_layer_graph = [] {
        const char* value = std::getenv("NINFER_HOST_LEG_LAYER_GRAPH");
        return value != nullptr && value[0] != '\0' && value[0] != '0';
    }();
    // NINFER_HC_PRODUCT_WRITE (decode only): the layer loop skips its zero fill for this shape, so
    // the routed pass writes the product instead of adding into it. The shared expert still adds
    // afterwards, exactly as it did, so the summation order and every rounding are unchanged.
    static const bool hc_route_write_switch = [] {
        const char* value = std::getenv("NINFER_HC_PRODUCT_WRITE");
        return value == nullptr || value[0] != '0';
    }();
    const bool hc_route_write = hc_route_write_switch && !streaming && moe.split.has_value() &&
                                columns == 1 && resident;
    // NINFER_HC_PRODUCT_WRITE (A/B, decode only): the layer loop skips its zero fill for this shape,
    // so the routed pass writes the product instead of adding into it. The shared expert still adds
    // afterwards, exactly as before, so the summation order and every rounding are unchanged.
    static const bool hc_write_first = [] {
        const char* value = std::getenv("NINFER_HC_PRODUCT_WRITE");
        return value == nullptr || value[0] != '0';
    }();

    static const char* const ids_switch = std::getenv("NINFER_FETCH_IDS");
    const bool ids_requested            = ids_switch == nullptr || ids_switch[0] != '0';
    // NINFER_CPU_DOORBELL: the doorbell itself does not force ids_first. Forcing it on a high-miss
    // layer changed the pool/host partition and therefore the numerics (baseline with
    // NINFER_FETCH_IDS=0 reproduced the forced-ids doorbell text exactly), so the placement vote
    // stays the baseline's. In the single-shot form the read-back has already run by the time the
    // doorbell starts; the service thread still takes the CPU half off the layer thread.
    static const bool cpu_doorbell_on = [] {
        return graph_feature_enabled("NINFER_CPU_DOORBELL");
    }();
    // NINFER_CPU_DOORBELL_GRAPH: the captured split body uses the capture-safe doorbell handshake
    // (signal + mapped work ring + mapped-flag wait kernel) so misses go to the CPU service thread
    // inside the graph instead of triggering a whole-token replay.
    static const bool graph_doorbell_on = [] {
        if (!cpu_doorbell_on) { return false; }
        return graph_feature_enabled("NINFER_CPU_DOORBELL_GRAPH");
    }();
    const bool host_leg_graph_on = [] {
        const char* value = std::getenv("NINFER_HOST_LEG_GRAPH");
        return value != nullptr && value[0] != '\0' && value[0] != '0';
    }();
    // A wide step that already runs on the permanent host-leg partition (the opt-in multi-lane
    // decode batch, NINFER_HOST_LEG_GRAPH_BATCH) did not reset the pivot and must not arm the
    // prefill re-arm marker; otherwise every multi-lane decode would redo the 40-stream re-arm.
    const bool host_leg_wide = moe.stream != nullptr && moe.stream->host_leg_decode(columns);
    if (columns > 1 && (graph_doorbell_on || host_leg_graph_on) && !host_leg_wide &&
        !::verification_pass()) {
        // A prefill chunk reset the pivot and republished the split masks for its own window set;
        // the next decode step must re-arm the permanent partition (graph-doorbell runs that step
        // eagerly, the host-leg graph re-arms it outside the launch in decode.cpp).
        execution::o1_mark_prefill_rearm();
    }
    static double miss_fraction         = 0.0;
    const bool ids_first = ids_requested && !(miss_fraction >= 0.50);
    // The fill drain (P2.2) and the prediction ring (P1) read pinned bytes that only the blocking
    // read-back's stream synchronise lands, so a layer that has either keeps the old form.
    const bool ids_pipeline =
        (predict_next == nullptr || prefill_plan_enabled()) &&
        !(streaming && moe.stream->pred_ring_armed()) &&
        route_ids_pipeline().enabled;
    {
        const auto& loop_la = ninfer::loop::loop_adapter();
        const bool loop_armed = loop_pass >= 0 && loop_layer >= 0 && loop_la.loaded() &&
                                !loop_la.dual_coda && !ninfer::loop::loop_adapter_bypass();
        const bool loop_gate =
            loop_armed && loop_la.has_lora(loop_pass, loop_layer, ninfer::loop::LoopTarget::kMoeGate);
        if (loop_gate) {
            // v3 gated_workspace kMoeGate: expose the FP32 router logits, add the LoRA delta to the
            // E expert rows (the shared-score row E is untouched), then select from the result.
            const int score_rows = (routed.experts + 4) / 4 * 4;
            Tensor logits = workspace.alloc(DType::FP32, {score_rows, columns});
            ops::moe_router_logits(hidden, route_profile, moe.control, logits, execution);
            ninfer::loop::loop_lora_add_bf16_f32(hidden.data, hidden.ne[0],
                                                 static_cast<float*>(logits.data), score_rows,
                                                 loop_pass, loop_layer,
                                                 ninfer::loop::LoopTarget::kMoeGate, columns,
                                                 stream);
            ops::moe_route_select_from_logits(logits, route_profile, routes, shared_coeff,
                                              execution);
        } else {
            const auto block = workspace.alloc_bytes(ops::topk_softmax_route_workspace_capacity_bytes(
                route_profile, columns, columns));
            MemoryArena arena(MemorySpan{block.data, block.bytes, execution.device()});
            ops::topk_softmax_route(hidden, route_profile, moe.control, routes, shared_coeff, arena,
                                    execution);
        }
    }
    // ledger 123: the issue. It costs a submission and returns; the wait is the consumer's, and it
    // is the consumer's own event rather than a drain of the compute stream.
    double ids_issued_ms = -1.0;
    if (spec_trace_env && ::mtp_draft_block() && columns == 4) {
        std::fprintf(stderr, "[spec-mtp] after route-select columns=4\n");
        std::fflush(stderr);
    }
    if (!resident && ids_first && ids_pipeline) {
        ids_issued_ms = route_ids_pipeline().issue(routes.ids, stream);
    }
    if (route_debug) {
        std::vector<std::int32_t> h_ids(static_cast<std::size_t>(top_k) * columns);
        std::vector<float> h_coef(static_cast<std::size_t>(top_k) * columns);
        std::vector<std::uint16_t> h_x(static_cast<std::size_t>(hidden.ne[0]) * columns);
        core::copy_bytes(h_ids.data(), ids.data, h_ids.size() * sizeof(std::int32_t),
                         core::TransferDirection::DeviceToHost, execution.stream);
        core::copy_bytes(h_coef.data(), coefficients.data, h_coef.size() * sizeof(float),
                         core::TransferDirection::DeviceToHost, execution.stream);
        core::copy_bytes(h_x.data(), hidden.data, h_x.size() * sizeof(std::uint16_t),
                         core::TransferDirection::DeviceToHost, execution.stream);
        CUDA_CHECK(cudaStreamSynchronize(execution.stream));
        for (int t = 0; t < columns; ++t) {
            const auto row = static_cast<std::size_t>(t) * top_k;
            int finite     = 0;
            for (int j = 0; j < top_k; ++j) {
                if (std::isfinite(h_coef[row + j])) { ++finite; }
            }
            std::size_t x_bad = 0;
            for (int r = 0; r < hidden.ne[0]; ++r) {
                const auto bits = h_x[static_cast<std::size_t>(t) * hidden.ne[0] + r];
                if ((bits & 0x7f80U) == 0x7f80U) { ++x_bad; }
            }
            std::fprintf(stderr, "[route-dev] t=%d finite=%d/%d c0=%.9g ids=%d,%d x_bad=%zu\n", t,
                         finite, top_k, static_cast<double>(h_coef[row]), h_ids[row],
                         h_ids[row + 1], x_bad);
        }
        std::fflush(stderr);
    }

    {
        if (spec_trace_env && ::mtp_draft_block() && columns == 4) {
            std::fprintf(stderr, "[spec-mtp] before routed_swiglu ws alloc columns=4\n");
            std::fflush(stderr);
        }
        const auto block = workspace.alloc_bytes(ops::routed_swiglu_workspace_capacity_bytes(
            routed, ops::ExpertSubsetKind::All, DType::BF16, ops::MoeEpilogue::AddResidual, columns,
            columns));
        if (spec_trace_env && ::mtp_draft_block() && columns == 4) {
            std::fprintf(stderr, "[spec-mtp] after routed_swiglu ws alloc columns=4\n");
            std::fflush(stderr);
        }
        MemoryArena arena(MemorySpan{block.data, block.bytes, execution.device()});
        const auto& experts = streaming ? moe.stream->experts() : moe.routed;
        // Graph-doorbell mode: the eager decode steps (not capturing) prepare the four dedicated
        // mapped graph slots for this decode shape before the stream is captured.
        if (graph_doorbell_on && !resident && streaming && moe.stream->split_banks() &&
            columns == 1) {
            cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
            (void)cudaStreamIsCapturing(stream, &capture_status);
            if (capture_status == cudaStreamCaptureStatusNone) {
                CpuDoorbellRuntime::instance().prepare_graph_slots(hidden, residual, routes, routed);
            }
        }
        // task-57 P2: device-only verify placement. A captured speculative verify rectangle
        // (DFlash2 Finish / MTP Round) must not call ensure()'s host read-back: the host pre-stage
        // seeded the device admission/seat mirror for every routed stream and the CPU upload
        // service raises the mirrored done word this body waits on. The admission kernel advances
        // the wanted set from the live router ids, the seat kernel assigns slots, and the masks are
        // recomputed AFTER the seats moved (moe_split_mask_and3 reads the refreshed device masks,
        // not the ensure-time host copy).
        const bool spec_verify_place =
            !resident && streaming && moe.stream->split_banks() && spec_verify_graph() &&
            (::verification_pass() || ::mtp_draft_block()) && spec_verify_device_env_ready();
        if (spec_trace_env && ::mtp_draft_block() && columns == 4) {
            std::fprintf(stderr,
                         "[spec-mtp] pre-branch columns=%d spec_verify_place=%d o1_skip=%d "
                         "spec_graph=%d verify_pass=%d\n",
                         columns, spec_verify_place ? 1 : 0, o1_skip_armed() ? 1 : 0,
                         spec_verify_graph() ? 1 : 0, ::verification_pass() ? 1 : 0);
            std::fflush(stderr);
        }
        if (spec_verify_place) {
            const int count = static_cast<int>(moe.stream->count());
            const std::uint32_t layer = moe.stream->split_bank(ExpertMatrixRole::Gate);
            CpuDoorbellRuntime::instance().admit_launch(
                layer, *moe.stream, static_cast<const std::int32_t*>(routes.ids.data),
                top_k * columns, stream);
            const auto mask_span =
                workspace.alloc_bytes(static_cast<std::size_t>(count) * sizeof(std::int32_t));
            const auto* const mask_gate = static_cast<const std::int32_t*>(
                moe.stream->split_mask_device(ExpertMatrixRole::Gate));
            const auto* const mask_up = static_cast<const std::int32_t*>(
                moe.stream->split_mask_device(ExpertMatrixRole::Up));
            const auto* const mask_down = static_cast<const std::int32_t*>(
                moe.stream->split_mask_device(ExpertMatrixRole::Down));
            ops::moe_split_mask_and3(mask_gate, mask_up, mask_down, count, mask_span.data, stream);
            Tensor mask_device(mask_span.data, execution.device(), DType::I32, {count});
            ops::routed_swiglu(hidden, routed, experts, routes,
                               ops::ExpertSubset{ops::ExpertSubsetKind::MaskOnes, mask_device},
                               ops::MoeEpilogue::AddResidual, residual, arena, execution);
            ffn_t_mask = ffn_t_dev = ffn_t_gemm = std::chrono::steady_clock::now();
            static bool announced = false;
            if (!announced) {
                announced = true;
                std::fprintf(stderr,
                             "[spec-verify] captured verify split layer: admit->seat->expand->mask3->"
                             "masked routed_swiglu, bank=%u tokens=%d top_k=%d\n",
                             layer, columns, top_k);
                std::fflush(stderr);
            }
        } else if (!resident && streaming && moe.stream->split_banks() && o1_skip_armed()) {
            // O1 graph capture / replay on the split (gate/up/down) form. A captured body must not
            // read a route id back - the stream's cudaStreamSynchronize is illegal inside a capture -
            // so nothing here fetches or ensures. The masks published by the last eager ensure()
            // already name every expert with an address; the masked routed pass runs over exactly
            // that combined set.
            //
            // Without NINFER_CPU_DOORBELL_GRAPH the excluded routes are counted into the shared
            // step gate and decode.cpp replays a dirty token eagerly. With it, the captured body
            // instead hands the excluded routes to the CPU service thread through the mapped work
            // ring and waits on the mapped result flag with a device kernel, then merges the host
            // term into the residual - no whole-token replay and no stream memory wait.
            const int count = static_cast<int>(moe.stream->count());
            const auto mask_span =
                workspace.alloc_bytes(static_cast<std::size_t>(count) * sizeof(std::int32_t));
            const auto* const mask_gate =
                static_cast<const std::int32_t*>(moe.stream->split_mask_device(
                    models::text_arch::execution::ExpertMatrixRole::Gate));
            const auto* const mask_up =
                static_cast<const std::int32_t*>(moe.stream->split_mask_device(
                    models::text_arch::execution::ExpertMatrixRole::Up));
            const auto* const mask_down =
                static_cast<const std::int32_t*>(moe.stream->split_mask_device(
                    models::text_arch::execution::ExpertMatrixRole::Down));
            ops::moe_split_mask_and3(mask_gate, mask_up, mask_down, count, mask_span.data, stream);
            Tensor mask_device(mask_span.data, execution.device(), DType::I32, {count});
            if (graph_doorbell_on) {
                // Capture-safe CPU doorbell: GPU-resident routes run on the masked device pass, the
                // excluded routes go through the mapped work ring to the CPU service thread, a
                // device wait kernel parks on the mapped result flag, and the merge kernel folds
                // the host FP32 term into the residual (same arithmetic as the eager split form).
                std::vector<std::int32_t> addressable(static_cast<std::size_t>(count), 1);
                for (const auto role : {models::text_arch::execution::ExpertMatrixRole::Gate,
                                        models::text_arch::execution::ExpertMatrixRole::Up,
                                        models::text_arch::execution::ExpertMatrixRole::Down}) {
                    const auto mask = moe.stream->split_mask_host(role);
                    for (std::size_t e = 0; e < addressable.size() && e < mask.size(); ++e) {
                        if (mask[e] == 0) { addressable[e] = 0; }
                    }
                }
                const std::array<std::uint32_t, 3> banks{
                    moe.stream->split_bank(models::text_arch::execution::ExpertMatrixRole::Gate),
                    moe.stream->split_bank(models::text_arch::execution::ExpertMatrixRole::Up),
                    moe.stream->split_bank(models::text_arch::execution::ExpertMatrixRole::Down)};
                if (graph_feature_enabled("NINFER_POOL_SEAT") || pool_seat_allgpu_env) {
                    // The captured CPU-service mask cannot see the device seat state (job.mask is
                    // the capture-time addressable vector). With the device seat kernel every
                    // routed expert is admitted and placed before the masked GEMM, so the device
                    // mask is the only partition; a stale CPU mask would compute some routes a
                    // second time (double count) or let them go missing. Leave the CPU half empty.
                    std::fill(addressable.begin(), addressable.end(), 1);
                }
                if (graph_feature_enabled("NINFER_POOL_ADMIT")) {
                    CpuDoorbellRuntime::instance().admit_launch(
                        banks[0], *moe.stream,
                        static_cast<const std::int32_t*>(routes.ids.data), top_k * columns, stream);
                }
                auto ticket = CpuDoorbellRuntime::instance().begin_graph(
                    banks[0], hidden, residual, routes, routed, moe.stream->host(), banks, addressable);
                auto mixed_f32 = workspace.alloc(DType::FP32, {hidden.ne[0], columns});
                ops::moe_pack_host_fetch(hidden.data, residual.data, routes.ids.data,
                                         routes.coefficients.data,
                                         static_cast<int>(hidden.ne[0]) * columns, top_k * columns,
                                         ticket.input_dev, stream);
                ops::moe_doorbell_graph_signal(ticket.in_gen_dev, ticket.ring_tail_dev,
                                               ticket.ring_entries_dev, ticket.layer, ticket.slot,
                                               stream);
                ops::routed_swiglu(hidden, routed, experts, routes,
                                   ops::ExpertSubset{ops::ExpertSubsetKind::MaskOnes, mask_device},
                                   ops::MoeEpilogue::Write, mixed_f32, arena, execution);
                ops::moe_doorbell_graph_wait(ticket.in_gen_dev, ticket.out_flag_dev, stream);
                ops::moe_merge_host_term(ticket.out_dev, mixed_f32.data, residual.data,
                                         static_cast<int>(hidden.ne[0]) * columns, stream);
                ffn_t_mask = ffn_t_dev = ffn_t_gemm = std::chrono::steady_clock::now();
                static bool graph_announced = false;
                if (!graph_announced) {
                    graph_announced = true;
                    std::fprintf(stderr,
                                 "[doorbell-graph] split layer captured: pack->signal(ring)->masked "
                                 "Write->wait->merge, layer=%u slot=%u (tokens=%d)\n",
                                 ticket.layer, ticket.slot, columns);
                    std::fflush(stderr);
                }
            } else {
                ops::moe_route_miss_keys(static_cast<const std::int32_t*>(ids.data),
                                         top_k * columns, mask_gate, mask_up, mask_down, count,
                                         step_miss_device(), nullptr, 0, stream);
                ops::routed_swiglu(hidden, routed, experts, routes,
                                   ops::ExpertSubset{ops::ExpertSubsetKind::MaskOnes, mask_device},
                                   ops::MoeEpilogue::AddResidual, residual, arena, execution);
                ffn_t_mask = ffn_t_dev = ffn_t_gemm = std::chrono::steady_clock::now();
                static bool announced = false;
                if (!announced) {
                    announced = true;
                    std::fprintf(stderr,
                                 "[o1skip] split layer captured read-back-free: mask=and3(gate,up,down) "
                                 "masked routed_swiglu AddResidual + route miss gate (tokens=%d)\n",
                                 columns);
                    std::fflush(stderr);
                }
            }
        } else if (resident) {
            // Today's path, unchanged: every route is addressable, so the pass reads the whole layer
            // and adds it into the residual. A pool that holds the layer is bit-identical to the
            // behaviour before the layering existed.
            //
            // NINFER_HOST_LEG_PREFILL=1: the startup pivot has published one address per expert and
            // materialised every pool expert once, so ensure() would re-stream bytes that are already
            // resident. The resident prefill skips it and reads the published partition.
            // task-93: moe.stream is null when the experts are fully device-resident (q4native
            // clean-env CLI, ec_req=0). Only query host_leg_decode when the stream exists; the
            // pre-round-12 form checked NINFER_HOST_LEG_PREFILL first and short-circuited.
            const bool static_partition = moe_resident_static_partition(
                streaming, streaming ? moe.stream->host_leg_decode(columns) : false,
                host_leg_prefill_env, ::verification_pass(), verify_host_leg_enabled(), columns);
            if (streaming && !static_partition &&
                !moe.stream->ensure(routes.ids.data, top_k, columns, stream)) {
                throw std::runtime_error(moe.split->parameter +
                                         ": the expert pool refused this layer's placement "
                                         "(gate/up/down form)");
            }
            const bool host_leg_form = streaming && moe.stream->host_leg_decode(columns);
            if (host_leg_form && ::verification_pass() && columns > 1 &&
                verify_host_leg_enabled()) {
                static bool told_verify_host_leg = false;
                if (!told_verify_host_leg) {
                    told_verify_host_leg = true;
                    std::fprintf(stderr,
                                 "[verify-host-leg] wide verify uses the permanent host-leg "
                                 "partition (columns=%d top_k=%d; mapped host alias for complement "
                                 "experts, no ensure/admit/seat/upload)\n",
                                 columns, top_k);
                    std::fflush(stderr);
                }
            }
            // Task-11 adaptive route counts for the resident decode forms whose ensure() path does
            // not reach ensure_split's host-side route loop: NINFER_HOST_LEG_PREFILL plus
            // host_leg_decode makes static_partition true (the K-quant / GGML precision path), and
            // q4native's host-leg partition routes ensure() into ensure_split's early
            // host_leg_decode branch, which returns before that loop. In both cases the routed ids
            // never reach the host, so count here for the adaptive policy only: inside a capture
            // the device table is sampled by a recorded kernel (capture-safe, merged at the idle
            // boundary); eagerly the original tiny device-to-host copy and synchronise is used,
            // gated on columns <= 8 (prefill chunks are never sampled). q4native WITHOUT a
            // host-leg partition stays on the split path and keeps counting in ensure_split, so
            // requiring host_leg_form here cannot double count.
            // Dynamic bootstrap precision (no static pivot yet, host_leg_refused_) takes this
            // resident branch without static_partition; count there too so the state machine can
            // learn its first hot set from route samples (docs 255).
            const bool precision_variant =
                ninfer::expert_profile_selection().variant == "precision";
            const bool q4x_variant =
                ninfer::expert_profile_selection().variant.rfind("qwen4exp-", 0) == 0;
            const bool q4native_host_leg =
                host_leg_form && ninfer::expert_profile_selection().variant == "q4native";
            if (moe.stream != nullptr &&
                (columns <= 8 || (::verification_pass() && columns > 1)) &&
                ninfer::expert_route_adaptive_enabled() &&
                (static_partition || precision_variant || q4x_variant || q4native_host_leg)) {
                const auto route_count = static_cast<std::size_t>(top_k) * columns;
                const std::uint32_t layer = moe.stream->adaptive_layer_index();
                // A captured resident round consumes routes only on the Device. Counting them must
                // not read them back here: cudaMemcpyAsync(D2H) + cudaStreamSynchronize would
                // invalidate the capture, and even an eager sync would serialise every layer.
                // Record a counting kernel in the graph and let the controller merge the device
                // table in expert_route_adaptive_snapshot() at an idle boundary.
                const bool device_counted = ninfer::expert_route_adaptive_device_note(
                    static_cast<const std::int32_t*>(routes.ids.data),
                    static_cast<std::uint32_t>(route_count), layer, stream);
                if (!device_counted) {
                    // Degrade to the original host read-back only outside capture (allocation
                    // failure or an unsupported context). Inside capture a sync is never legal.
                    cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
                    const bool capturing =
                        cudaStreamIsCapturing(stream, &capture_status) == cudaSuccess &&
                        capture_status != cudaStreamCaptureStatusNone;
                    if (!capturing) {
                        static thread_local std::vector<std::int32_t> adaptive_route_ids;
                        adaptive_route_ids.resize(route_count);
                        if (cudaMemcpyAsync(adaptive_route_ids.data(), routes.ids.data,
                                            route_count * sizeof(std::int32_t),
                                            cudaMemcpyDeviceToHost, stream) == cudaSuccess &&
                            cudaStreamSynchronize(stream) == cudaSuccess) {
                            for (const auto expert : adaptive_route_ids) {
                                if (expert >= 0 && expert < routed.experts) {
                                    ninfer::expert_route_adaptive_note(
                                        layer, static_cast<std::uint32_t>(expert));
                                }
                            }
                        } else {
                            (void)cudaGetLastError();
                        }
                    }
                }
            }
            const auto resident_run = [&] {
                ops::routed_swiglu(hidden, routed, experts, routes, ops::ExpertSubset{},
                                   hc_route_write ? ops::MoeEpilogue::Write
                                                  : ops::MoeEpilogue::AddResidual,
                                   residual, arena, execution);
            };
            auto& graphs = LayerGraphs::instance();
            // Evidence for the whole-token capture: this layer is being recorded as the resident
            // host-leg form (the LayerGraphs cache is bypassed while window_capture() is set).
            if (host_leg_form && columns == 1 && window_capture() && graph_trace_env) {
                static bool capture_announced = false;
                if (!capture_announced) {
                    capture_announced = true;
                    std::fprintf(stderr,
                                 "[hl-graph] captured resident host-leg routed_swiglu: bank=%u "
                                 "columns=1 (ExpertSubset All, AddResidual, no host fetch)\n",
                                 moe.stream->bank_index());
                    std::fflush(stderr);
                }
            }
            if (host_leg_layer_graph && host_leg_form && columns == 1 && graphs.enabled() &&
                !window_capture()) {
                // The captured sequence bakes every buffer address routed_swiglu reads or writes:
                // the operands, the three expert views (device and mapped-host legs), the scratch
                // block and the epilogue variant. The mask is not part of this form (ExpertSubset
                // All), so only the views' addresses need mixing; a republished partition changes
                // them and therefore rebuilds the entry.
                std::uint64_t key = 1469598103934665603ULL;
                const auto mix    = [&key](std::uint64_t value) {
                    key ^= value;
                    key *= 1099511628211ULL;
                };
                const auto mix_ptr = [&mix](const void* pointer) {
                    mix(static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(pointer)));
                };
                mix_ptr(hidden.data);
                mix_ptr(residual.data);
                mix_ptr(routes.ids.data);
                mix_ptr(routes.coefficients.data);
                mix_ptr(block.data);
                mix(static_cast<std::uint64_t>(hc_route_write ? 1U : 0U));
                const auto mix_view = [&mix_ptr](const ExpertMatrixDeviceView& view) {
                    mix_ptr(view.codes);
                    mix_ptr(view.offsets);
                    mix_ptr(view.host_codes);
                    mix_ptr(view.host_offsets);
                    mix_ptr(view.host_flags);
                };
                mix_view(experts.gate);
                mix_view(experts.up);
                mix_view(experts.bank.gate_up);
                mix_view(experts.bank.down);
                graphs.run(moe.stream->bank_index(), key, execution.stream, resident_run);
                if (layer_graph_report_env) {
                    static std::uint64_t calls = 0;
                    if (++calls % 40 == 0) { graphs.report(); }
                }
            } else {
                resident_run();
            }
        } else {
            // Split layer. The tier's routes are the ones the pool cannot hold: fetch what the CPU
            // half needs first (it syncs), hand the ids to ensure() so the placement costs no second
            // read-back, then let the two halves run concurrently.
            if (spec_trace_env && ::mtp_draft_block()) {
                std::fprintf(stderr, "[spec-mtp] generic split branch enter columns=%d top_k=%d\n",
                             columns, top_k);
                std::fflush(stderr);
            }
            const std::size_t handoff_x    = static_cast<std::size_t>(hidden.ne[0]) * columns;
            const std::size_t handoff_ids  = static_cast<std::size_t>(top_k) * columns;
            static const bool pack_read_back = std::getenv("NINFER_DMA_PACK") == nullptr ||
                                               std::getenv("NINFER_DMA_PACK")[0] != '0';
            auto pack_span = workspace.alloc_bytes(ops::moe_pack_host_fetch_bytes(
                handoff_x * 2, handoff_x * 2, handoff_ids * 4, handoff_ids * 4));
            auto host_term_span = workspace.alloc_bytes(handoff_x * sizeof(float));
            void* host_term_device = host_merge_cpu_env ? nullptr : host_term_span.data;
            // P1: the prediction ring's copies are queued before the read-back below, so its
            // synchronise covers them and the drain needs no wait of its own.
            const bool ring_armed = moe.stream->pred_ring_armed();
            if (ring_armed) { moe.stream->pred_ring_begin_fetch(stream); }
            // P2.2: the fill's (expert, region) pairs ride the same wait. On this path phase one of
            // the read-back is the layer's synchronise, so the placement is applied right after it,
            // which is before ensure_split counts the region's hits and before it publishes the
            // tables the GEMM reads.
            moe.stream->prefetch_fill_begin_fetch(stream);
            if (spec_trace_env && ::mtp_draft_block()) {
                std::fprintf(stderr, "[spec-mtp] generic after prefetch_fill_begin_fetch\n");
                std::fflush(stderr);
            }
            // port (sm_89): the read-back is two phases, and which one a layer pays for is decided by
            // the placement rather than by a guess about it. Phase one brings down the 32 route ids
            // and synchronises - the placement decision needs nothing else, and the fill drain above
            // was waiting for this synchronise anyway. Phase two brings down x, the residual the
            // layer arrived with, and the coefficients, and only a layer that turns out to have
            // routes on the CPU half calls it.
            //
            // The single-shot form this replaces moved all four buffers on every split layer. That
            // was measured to be pure waste on this artifact: `[split-form] addressable=10.00 of
            // 10.00` means every route had a full address on every layer, so the CPU half computed
            // nothing while the layer still paid a pack kernel, a 10 KiB transfer and the round trip
            // to see it land. The two forms are one env apart so the comparison stays available.
            //
            // The vote is the previous layers' own measurement, not a constant: a pool that had to
            // hand most of a layer's routes over will do it again, and then the single-shot form is a
            // round trip cheaper because phase two is certain. NINFER_FETCH_IDS=0 forces that form.
            // port (sm_89): stage 1 of device-side routing (NINFER_DEVROUTE). A layer with a
            // prediction for this grid - this bank's ids from the previous decode step - is placed
            // from it, so no read-back and no synchronise is taken before the GEMM; the published
            // masks answer afterwards whether the prediction covered the router. Two outcomes and
            // both keep the baseline's numbers: a covered layer runs exactly the resident form's
            // call, and a layer with a miss is undone from the snapshot and redone on the exact
            // path. This is deliberately decode-only: a prefill chunk has a different grid and no
            // prediction, so it takes the path below unchanged.
            static const bool devroute_on = std::getenv("NINFER_DEVROUTE") != nullptr;
            const bool devroute_layer =
                devroute_on && moe.stream->devroute_prediction_ready(top_k * columns);
            HostRoutedFetch fetch;
            if (devroute_layer) {
                const std::size_t res_bytes = static_cast<std::size_t>(residual.ne[0]) *
                                              static_cast<std::size_t>(residual.ne[1]) * 2U;
                // A persistent scratch, not a workspace allocation: the layer arena is priced for
                // the baseline's own allocations, and taking a span in front of them shifts every
                // later buffer in the layer (measured: tokens diverge once every layer takes this
                // branch).
                static void* res_snapshot = nullptr;
                static std::size_t res_snapshot_bytes = 0;
                if (res_bytes > res_snapshot_bytes) {
                    if (res_snapshot != nullptr) { cudaFree(res_snapshot); }
                    cudaMalloc(&res_snapshot, res_bytes);
                    res_snapshot_bytes = res_bytes;
                }
                core::copy_bytes(res_snapshot, residual.data, res_bytes,
                                 core::TransferDirection::DeviceToDevice, stream);
                if (!moe.stream->ensure_predicted(ids.data, top_k, columns, stream)) {
                    throw std::runtime_error(moe.split->parameter +
                                             ": the expert pool refused this layer's placement "
                                             "(gate/up/down form)");
                }
                moe.stream->set_issue_hook({});
                ffn_t_fetch  = std::chrono::steady_clock::now();
                ffn_t_ensure = ffn_t_fetch;
                // NINFER_DEVROUTE_FORCE_EXACT turns every layer into the exact branch; and
                // NINFER_DEVROUTE_VERDICT_FIRST keeps the call but issues it after the verdict, so a
                // wrong number can be attributed to the predicted placement or to the speculation.
                static const bool devroute_force_exact =
                    std::getenv("NINFER_DEVROUTE_FORCE_EXACT") != nullptr;
                static const bool devroute_verdict_first =
                    std::getenv("NINFER_DEVROUTE_VERDICT_FIRST") != nullptr;
                // The verdict kernel reads the tables ensure() just published (same stream, so the
                // expand kernel is ordered in front of it), and the GEMM is issued before the host
                // waits: the event covers the kernel only, which is what keeps the Device busy.
                moe.stream->devroute_launch_miss(ids.data, top_k * columns, stream);
                if (!devroute_verdict_first) {
                    ops::routed_swiglu(hidden, routed, experts, routes, {},
                                       ops::MoeEpilogue::AddResidual, residual, arena, execution);
                }
                const auto verdict_begin = std::chrono::steady_clock::now();
                std::uint32_t devroute_missed = moe.stream->devroute_wait_verdict();
                std::uint32_t devroute_still  = 0;
                if (devroute_force_exact) {
                    devroute_missed = std::max<std::uint32_t>(devroute_missed, 1U);
                }
                if (devroute_missed == 0) {
                    route_wait_ms = std::chrono::duration<double, std::milli>(
                                        std::chrono::steady_clock::now() - verdict_begin)
                                        .count();
                    // Probe (NINFER_DEVROUTE_EQ): on the first no-miss layers, run the exact
                    // baseline form into the same residual and compare the two bit patterns. A
                    // zero diff says the predicted table's arithmetic is the baseline's and any
                    // token divergence lives elsewhere; a non-zero diff localises it to the place.
                    if (std::getenv("NINFER_DEVROUTE_EQ") != nullptr) {
                        static int eq_layers = 0;
                        if (eq_layers < 6) {
                            ++eq_layers;
                            static void* eq_spec = nullptr; static size_t eq_spec_bytes = 0; if (res_bytes > eq_spec_bytes) { if (eq_spec != nullptr) { cudaFree(eq_spec); } cudaMalloc(&eq_spec, res_bytes); eq_spec_bytes = res_bytes; }
                            core::copy_bytes(eq_spec, residual.data, res_bytes,
                                             core::TransferDirection::DeviceToDevice, stream);
                            auto eq_fetch = fetch_ids_only(routes, stream);
                            if (!moe.stream->ensure(ids.data, top_k, columns, stream,
                                                    eq_fetch.ids.data())) {
                                throw std::runtime_error(
                                    moe.split->parameter +
                                    ": the expert pool refused this layer's placement "
                                    "(gate/up/down form)");
                            }
                            moe.stream->set_issue_hook({});
                            core::copy_bytes(residual.data, res_snapshot, res_bytes,
                                             core::TransferDirection::DeviceToDevice, stream);
                            ops::routed_swiglu(hidden, routed, experts, routes, {},
                                               ops::MoeEpilogue::AddResidual, residual, arena,
                                               execution);
                            std::vector<std::uint16_t> got(res_bytes / 2), want(res_bytes / 2);
                            cudaMemcpy(got.data(), residual.data, res_bytes, cudaMemcpyDeviceToHost);
                            cudaMemcpy(want.data(), eq_spec, res_bytes,
                                       cudaMemcpyDeviceToHost);
                            std::size_t bad = 0;
                            double maxd     = 0;
                            for (std::size_t i = 0; i < got.size(); ++i) {
                                if (got[i] == want[i]) { continue; }
                                ++bad;
                                const auto decode = [](std::uint16_t h) {
                                    const std::uint32_t bits = static_cast<std::uint32_t>(h) << 16;
                                    float f;
                                    std::memcpy(&f, &bits, 4);
                                    return std::fabs(f);
                                };
                                maxd = std::max(maxd, static_cast<double>(decode(got[i]) - decode(want[i])));
                            }
                            std::fprintf(stderr,
                                         "[devroute-eq] n=%zu bad=%zu maxabs=%.6g "
                                         "(speculative vs exact placed form)\n",
                                         got.size(), bad, maxd);
                            std::fflush(stderr);
                        }
                    }
                    if (devroute_verdict_first) {
                        ops::routed_swiglu(hidden, routed, experts, routes, {},
                                           ops::MoeEpilogue::AddResidual, residual, arena, execution);
                    }
                } else {
                    // The speculative term read the wrong address for at least one route. Put the
                    // residual back the way the layer arrived, pay the read-back the baseline would
                    // have paid, place from the actual ids, and redo the SAME call - so the token
                    // comes out of the baseline's arithmetic, not a mix of two orders.
                    fetch        = fetch_ids_only(routes, stream);
                    route_ids_ms = fetch.ids_ms;
                    route_wait_ms = fetch.wait_ms;
                    if (!moe.stream->ensure(ids.data, top_k, columns, stream, fetch.ids.data())) {
                        throw std::runtime_error(moe.split->parameter +
                                                 ": the expert pool refused this layer's placement "
                                                 "(gate/up/down form)");
                    }
                    moe.stream->set_issue_hook({});
                    core::copy_bytes(residual.data, res_snapshot, res_bytes,
                                     core::TransferDirection::DeviceToDevice, stream);
                    // Whether the exact placement really made every route addressable is the one
                    // thing the verdict cannot report: if it did not, the redo reads a wrong table
                    // and the ids diverge for a reason that is not arithmetic.
                    if (devroute_debug_env) {
                        for (const auto id : fetch.ids) {
                            if (id < 0) { continue; }
                            for (const auto role : {models::text_arch::execution::ExpertMatrixRole::Gate,
                                                    models::text_arch::execution::ExpertMatrixRole::Up,
                                                    models::text_arch::execution::ExpertMatrixRole::Down}) {
                                const auto mask = moe.stream->split_mask_host(role);
                                if (static_cast<std::size_t>(id) < mask.size() && mask[id] == 0) {
                                    ++devroute_still;
                                    break;
                                }
                            }
                        }
                    }
                    ops::routed_swiglu(hidden, routed, experts, routes, {},
                                       ops::MoeEpilogue::AddResidual, residual, arena, execution);
                }
                ffn_t_mask = ffn_t_dev = ffn_t_gemm = std::chrono::steady_clock::now();
                if (devroute_debug_env) {
                    static std::uint64_t layers = 0, missed_layers = 0, missed_routes = 0;
                    static std::uint64_t still_routes = 0;
                    ++layers;
                    missed_routes += devroute_missed;
                    still_routes += devroute_still;
                    if (devroute_missed != 0) { ++missed_layers; }
                    if (layers <= 6 || layers % 48 == 0) {
                        std::fprintf(stderr,
                                     "[devroute] layer=%llu missed=%u still_missing=%u "
                                     "(totals: layers=%llu missed_layers=%llu misses=%llu still=%llu "
                                     "keys=%u)\n",
                                     static_cast<unsigned long long>(layers), devroute_missed,
                                     devroute_still, static_cast<unsigned long long>(layers),
                                     static_cast<unsigned long long>(missed_layers),
                                     static_cast<unsigned long long>(missed_routes),
                                     static_cast<unsigned long long>(still_routes),
                                     static_cast<unsigned>(moe.stream->devroute_miss_keys().size()));
                        std::fflush(stderr);
                    }
                }
            }
            if (!devroute_layer) {
            if (spec_trace_env && ::mtp_draft_block()) {
                std::fprintf(stderr,
                             "[spec-mtp] generic ids fetch begin ids_first=%d ids_pipeline=%d\n",
                             ids_first ? 1 : 0, ids_pipeline ? 1 : 0);
                std::fflush(stderr);
            }
            ninfer::detail::SpanClock clk_ids("route_ids");
    // P1 route-sync (ledger 153): the issue above was armed at the PREVIOUS ffn's end, so its
    // event covered the previous layer's upload DMA and the consume paid it (22-31 ms/layer).
    // Now the issue is armed HERE - after the router, before the upload leg - and the consume
    // waits only the D2H, which overlaps the upload leg.
    const bool use_pipeline = ids_first && ids_pipeline && ids_issued_ms >= 0.0;
    if (use_pipeline) {
        fetch.ids_only = true;
        fetch.ids.resize(static_cast<std::size_t>(top_k) * columns);
        const auto consume_begin = std::chrono::steady_clock::now();
        if (route_ids_pipeline().consume_now(fetch.ids.data(), fetch.ids.size())) {
            fetch.ids_ms = ids_issued_ms;
            fetch.wait_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - consume_begin)
                                .count();
        } else {
            fetch = fetch_ids_only(routes, stream);
        }
    } else if (ids_first) {
        fetch = fetch_ids_only(routes, stream);
            } else {
                fetch = fetch_host_routed(hidden, routes, residual, stream,
                                 pack_read_back ? pack_span.data : nullptr);
            }
            if (spec_trace_env && ::mtp_draft_block()) {
                std::fprintf(stderr, "[spec-mtp] generic ids fetch done ids=%zu ids0=%d\n",
                             fetch.ids.size(), fetch.ids.empty() ? -1 : fetch.ids[0]);
                std::fflush(stderr);
            }
            // Task-11 adaptive route counts are owned by ensure_split() (the single source; it
            // already scans host_ids for validation). This call passes adaptive_count_weight=2
            // so one scan there contributes the same two notes per route the old ffn loop plus
            // ensure_split loop produced; early host-leg/pinned ensures count weight 1 (the old
            // ffn-only total). No numeric/placement/heat-sample behavior changes.
            ffn_t_fetch = std::chrono::steady_clock::now();
            // ledger 105: the read-back's own two halves, taken inside the fetch. `wait` is this
            // layer's synchronise and the whole of the 485-1665 ms at chunk 4096 unless the numbers
            // say otherwise; `ids` is what the host spent getting the copy onto the stream.
            // ledger 123: on the pipelined form `ids` is the issue only and `wait` is the layer's own
            // slot event - the compute stream is not drained here, which is why the two are small.
            route_ids_ms  = fetch.ids_ms;
            route_wait_ms = fetch.wait_ms;
            moe.stream->prefetch_fill_apply();
            // P1-C (ledger 145): the streaming ring. Workspace + device bitmap allocated before
            // ensure(); the mirror starts EMPTY (the placement masks here are the previous
            // layer's - trusting them marks experts that left the pool as ready). The tables
            // are grouped ONCE per layer and frozen. The upload leg publishes one bit per
            // expert as its matrices land and the hook issues that segment's GEMM - each
            // segment call runs the EXISTING layer-end reduce (defer=false), which is what
            // the plan's "contrib 与 reduce 完全不动" requires. The hook's captures live at
            // function scope - storing block-local ones crashed every run (ledger 144).
            // Ledger 279: the ring path used to build its grouped tables with a hard-coded H2560
            // shape, which is wrong for the 35B (H2048) artifact. The tables now use
            // shape_kind(routed); the serve-config A/B (ring on/off with
            // NINFER_GGML_GROUPED_H2048=1) produces identical outputs with the ring active. It stays
            // opt-in on 35B because row_block_applies requires NINFER_GGML_GROUPED_H2048=1 and that
            // grouped path is not performance-qualified; NINFER_EXPERT_RING=1 + grouped env is the
            // explicit experiment override.
            static const int expert_ring_env = [] {
                const char* v = std::getenv("NINFER_EXPERT_RING");
                if (v == nullptr || *v == '\0') { return -1; }
                return std::strcmp(v, "0") == 0 ? 0 : 1;
            }();
            const bool expert_ring = expert_ring_env >= 0
                                         ? (expert_ring_env != 0)
                                         : ninfer::prediction_expert_ring_auto();
            static bool ring_env_reported = false;
            if (!ring_env_reported && expert_ring_env >= 0) {
                ring_env_reported = true;
                std::fprintf(stderr,
                             "[expert-ring] env=%d columns=%d top_k=%d experts=%d hidden=%d "
                             "intermediate=%d\n",
                             expert_ring_env, columns, top_k, routed.experts, routed.ffn.hidden,
                             routed.ffn.intermediate);
                std::fflush(stderr);
            }
            std::unique_ptr<ops::detail::ggml::MoeStreamWorkspace> ring_ws;
            std::int32_t* ring_bitmap_dev = nullptr;
            int ring_issued = 0;
            std::int32_t* seg_mask_dev = nullptr;
            std::vector<std::int32_t> seg_mask;
            if (expert_ring) {
                const std::size_t ring_bytes = ops::detail::ggml::moe_stream_workspace_bytes(
                    top_k, routed.ffn.intermediate, routed.ffn.hidden, routed.experts, columns);
                if (ring_bytes > 0) {
                    const auto ring_span = workspace.alloc_bytes(ring_bytes, 1);
                    ring_ws = std::make_unique<ops::detail::ggml::MoeStreamWorkspace>(
                        ops::detail::ggml::carve_moe_stream_workspace(
                            ring_span.data, top_k, routed.ffn.intermediate, routed.ffn.hidden,
                            routed.experts, columns));
                    ring_bitmap_dev = reinterpret_cast<std::int32_t*>(
                        workspace.alloc_bytes(sizeof(std::int32_t) * routed.experts, 4).data);
                    std::vector<std::int32_t> mirror(static_cast<std::size_t>(routed.experts), 0);
                    moe.stream->set_ring_bitmap(ring_bitmap_dev, mirror);
                    // Group once for the whole layer, before the upload leg, and freeze the tables.
                    {
                        const int block = 64; // NINFER_MOE_ROW_BLOCK, as the launch uses it
                        auto groups = ops::detail::ggml::carve_grouped_tables(
                            ring_ws->tables, top_k, routed.experts, columns);
                        ninfer::ops::detail::moe_cuda::groupwise_int::GroupedPlan plan;
                        plan.columns = block;
                        const ops::ExpertRoutes ring_routes{routes.ids, routes.coefficients};
                        // The ring's grouped tables must use the artifact's actual 35B geometry
                        // (H2048), not the legacy H2560 constant. With H2560 the stream kernel
                        // read tables built for the wrong hidden width and the short-prompt
                        // 24-id gate came back all zeros (ledger 279).
                        const auto ring_shape =
                            ninfer::ops::detail::moe_cuda::shape_kind(routed);
                        static bool ring_announced = false;
                        if (!ring_announced) {
                            ring_announced = true;
                            std::fprintf(stderr,
                                         "[expert-ring] streaming ring enabled: shape=%s "
                                         "hidden=%d intermediate=%d experts=%d top_k=%d columns=%d\n",
                                         ring_shape ==
                                                 ninfer::ops::detail::moe_cuda::ShapeKind::H2048
                                             ? "H2048"
                                             : "H2560",
                                         routed.ffn.hidden, routed.ffn.intermediate,
                                         routed.experts, top_k, columns);
                            std::fflush(stderr);
                        }
                        ninfer::ops::detail::moe_cuda::groupwise_int::launch_group_count_scan(
                            ring_routes, {}, plan, ring_shape, groups, execution, nullptr);
                        ninfer::ops::detail::moe_cuda::groupwise_int::launch_group_index(
                            ring_routes, ring_shape, groups, execution);
                    }
                    ring_ws->tables_grouped = true;
                    ring_ws->ready = ring_bitmap_dev;
                    seg_mask_dev = reinterpret_cast<std::int32_t*>(
                        workspace.alloc_bytes(sizeof(std::int32_t) * routed.experts, 4).data);
                    seg_mask.assign(static_cast<std::size_t>(routed.experts), 0);
                    moe.stream->set_issue_hook(
                        [&](std::span<const std::int32_t> segment) {
                            std::fill(seg_mask.begin(), seg_mask.end(), 0);
                            for (const auto e : segment) {
                                if (e >= 0 && e < routed.experts) {
                                    seg_mask[static_cast<std::size_t>(e)] = 1;
                                }
                            }
                            core::copy_bytes(seg_mask_dev, seg_mask.data(),
                                             seg_mask.size() * sizeof(std::int32_t),
                                             core::TransferDirection::HostToDevice, stream);
                            const ops::ExpertSubset ring_subset{
                                ops::ExpertSubsetKind::MaskOnes,
                                Tensor(seg_mask_dev, execution.device(), DType::I32,
                                       {static_cast<std::int32_t>(routed.experts)})};
                            // P1-C fix: rebuild the banks from the CURRENT views on every firing -
                            // the install moves experts between slots mid-ensure and the offsets
                            // table is refreshed by rebase_split, so banks built before ensure()
                            // would name the previous layer's slots.
                            const ops::detail::ggml::ExpertBanks cur_banks{
                                ops::detail::ggml::bank_from(moe.stream->experts().gate,
                                                             routed.ffn.hidden,
                                                             routed.ffn.gate_up_type),
                                ops::detail::ggml::bank_from(moe.stream->experts().up,
                                                             routed.ffn.hidden,
                                                             routed.ffn.gate_up_type),
                                ops::detail::ggml::bank_from(moe.stream->experts().bank.down,
                                                             routed.ffn.intermediate,
                                                             routed.ffn.down_type)};
                            ops::detail::ggml::launch_routed_swiglu_stream(
                                hidden, cur_banks, routed.ffn.hidden, routed.ffn.intermediate,
                                routed.experts, top_k, ring_subset, ops::MoeEpilogue::AddResidual,
                                routes.ids, routes.coefficients, nullptr, residual, arena, stream,
                                *ring_ws, false);
                            ++ring_issued;
                        });
                } else {
                    static bool ring_zero_reported = false;
                    if (!ring_zero_reported) {
                        ring_zero_reported = true;
                        std::fprintf(stderr,
                                     "[expert-ring] workspace bytes=0 (ring not engaged): "
                                     "columns=%d top_k=%d experts=%d\n",
                                     columns, top_k, routed.experts);
                        std::fflush(stderr);
                    }
                }
            }
            // NINFER_PREFILL_SEGMENTED=1 (default off): two masked GEMMs instead of one. The
            // first runs on the wanted experts every run already holds (mask A: no upload),
            // launched BEFORE ensure() - so its GPU work overlaps the copies ensure submits for
            // the remaining experts. The second (mask B) runs after ensure() once those copies
            // have landed. Only taken when prefill_segment_masks() says the pool's window covers
            // the wanted set (no place_window growth while mask A's GEMM is in flight) and the
            // host alias keeps every wanted route addressable (missing == 0).
            std::vector<std::int32_t> prefill_seg_a;
            std::vector<std::int32_t> prefill_seg_b;
            bool prefill_segmented = false;
            void* prefill_seg_mask_dev = nullptr;
            void* prefill_seg_a_f32 = nullptr;
            // NINFER_PREFILL_CPU_SHARE: a share makes some wanted experts deliberately not
            // addressable, which is incompatible with the segmented pass's "every wanted route is
            // addressable" assertion (and with its A mask covering only the untouched experts).
            const int prefill_share_rows =
                columns > 8 ? prefill_cpu_share_threshold() : 0;
            if (!expert_ring && prefill_share_rows == 0) {
                prefill_segmented = moe.stream->prefill_segment_masks(
                    fetch.ids.data(), top_k, columns, prefill_seg_a, prefill_seg_b);
            }
            if (prefill_segmented) {
                const std::size_t mask_count = static_cast<std::size_t>(moe.stream->count());
                const auto seg_mask_span = workspace.alloc_bytes(mask_count * sizeof(std::int32_t));
                prefill_seg_mask_dev = seg_mask_span.data;
                core::copy_bytes(prefill_seg_mask_dev, prefill_seg_a.data(),
                                 mask_count * sizeof(std::int32_t),
                                 core::TransferDirection::HostToDevice, stream);
                Tensor seg_mask(prefill_seg_mask_dev, execution.device(), DType::I32,
                                {static_cast<std::int32_t>(mask_count)});
                Tensor seg_a = workspace.alloc(DType::FP32, {hidden.ne[0], columns});
                prefill_seg_a_f32 = seg_a.data;
                ops::routed_swiglu(hidden, routed, experts, routes,
                                   ops::ExpertSubset{ops::ExpertSubsetKind::MaskOnes, seg_mask},
                                   ops::MoeEpilogue::Write, seg_a, arena, execution);
            }
            ninfer::detail::SpanClock clk_ensure("ensure");
            if (spec_trace_env && ::mtp_draft_block()) {
                std::fprintf(stderr,
                             "[spec-mtp] draft-block ensure before tokens=%d top_k=%d ids0=%d\n",
                             columns, top_k, fetch.ids.empty() ? -1 : fetch.ids[0]);
                std::fflush(stderr);
            }
            const bool ensure_ok = moe.stream->ensure(ids.data, top_k, columns, stream,
                                                      fetch.ids.data(), false, 2U);
            if (spec_trace_env && ::mtp_draft_block()) {
                std::fprintf(stderr, "[spec-mtp] draft-block ensure after ok=%d\n",
                             ensure_ok ? 1 : 0);
                std::fflush(stderr);
            }
            if (!ensure_ok) {
                throw std::runtime_error(moe.split->parameter +
                                         ": the expert pool refused this layer's placement "
                                         "(gate/up/down form)");
            }
            ffn_t_ensure = std::chrono::steady_clock::now();
            if (graph_doorbell_on && columns == 1 &&
                graph_feature_enabled("NINFER_POOL_ADMIT")) {
                // Eager ensure_split() has just rebuilt the host admission set: seed the device
                // admission state from it (also the only seed after prefill/rearm eager steps).
                if (spec_trace_env && ::mtp_draft_block()) {
                    std::fprintf(stderr, "[spec-mtp] draft-block admit_seed begin\n");
                    std::fflush(stderr);
                }
                (void)CpuDoorbellRuntime::instance().admit_seed(
                    moe.stream->split_bank(models::text_arch::execution::ExpertMatrixRole::Gate),
                    *moe.stream);
                if (spec_trace_env && ::mtp_draft_block()) {
                    std::fprintf(stderr, "[spec-mtp] draft-block admit_seed done\n");
                    std::fflush(stderr);
                }
            }
            if (mask_count_env && columns == 1) {
                int ones = 0;
                std::uint64_t mask_hash = 1469598103934665603ULL;
                for (const auto value : moe.stream->split_mask_host(
                         models::text_arch::execution::ExpertMatrixRole::Gate)) {
                    ones += value != 0 ? 1 : 0;
                    mask_hash ^= static_cast<std::uint32_t>(value);
                    mask_hash *= 1099511628211ULL;
                }
                const auto host_snap = moe.stream->host_slot_snapshot(
                    models::text_arch::execution::ExpertMatrixRole::Gate);
                std::size_t host_placed = 0;
                for (const auto slot : host_snap) {
                    if (slot != 0xffffffffU) { ++host_placed; }
                }
                std::fprintf(stderr,
                             "[maskcount] layer=%u ones=%d hash=%016llx host_placed=%zu "
                             "pool_resident=%u\n",
                             moe.stream->split_bank(
                                 models::text_arch::execution::ExpertMatrixRole::Gate),
                             ones, static_cast<unsigned long long>(mask_hash), host_placed,
                             moe.stream->split_resident(
                                 models::text_arch::execution::ExpertMatrixRole::Gate));
            }
            // The hook's lambda references this layer's locals, so it must not survive the call -
            // the next layer's ensure would invoke a dangling closure. Its work is done here.
            moe.stream->set_issue_hook({});
            // P1: drain behind the layer's own ids read-back, after ensure() so the region's hit count
            // (taken at the top of ensure_split) still measures what the region held when the layer
            // arrived, and before the routed GEMM so a fill is ordered in front of it. No new
            // synchronise: the copies were queued before fetch_host_routed()'s own wait.
            if (ring_armed) {
                std::vector<std::int32_t> drained;
                const auto delivered =
                    moe.stream->pred_ring_complete(drained, top_k * columns);
                if (delivered > 0) {
                    moe.stream->set_predicted(std::move(drained));
                    if (moe.stream->prefetch_region_slots() != 0) {
                        moe.stream->stage_predicted(stream);
                    }
                }
            }
            // Addressable = every run has it. A route whose gate is in the pool and whose down is
            // not has no address for the down GEMM, so the expert is the CPU half's - and the CPU
            // reads all three matrices from the tier, which is what makes that answer complete.
            const auto mask_begin = std::chrono::steady_clock::now();
            std::vector<std::int32_t> addressable(static_cast<std::size_t>(moe.stream->count()), 1);
            const auto mask_of = [&](models::text_arch::execution::ExpertMatrixRole role) {
                return moe.stream->split_mask_host(role);
            };
            for (const auto role : {models::text_arch::execution::ExpertMatrixRole::Gate,
                                    models::text_arch::execution::ExpertMatrixRole::Up,
                                    models::text_arch::execution::ExpertMatrixRole::Down}) {
                const auto mask = mask_of(role);
                for (std::size_t expert = 0; expert < addressable.size() && expert < mask.size();
                     ++expert) {
                    if (mask[expert] == 0) { addressable[expert] = 0; }
                }
            }
            std::uint64_t missing = 0;
            for (const auto id : fetch.ids) {
                if (id >= 0 && static_cast<std::size_t>(id) < addressable.size() &&
                    addressable[static_cast<std::size_t>(id)] == 0) {
                    ++missing;
                }
            }
            if (!fetch.ids.empty()) {
                const double fraction = static_cast<double>(missing) /
                                        static_cast<double>(fetch.ids.size());
                miss_fraction += (fraction - miss_fraction) / 8.0;
            }
            if (spec_trace_env && ::mtp_draft_block()) {
                std::fprintf(stderr, "[spec-mtp] draft-block missing=%llu values=%zu\n",
                             static_cast<unsigned long long>(missing), fetch.ids.size());
                std::fflush(stderr);
            }
            // NINFER_PREFILL_CPU_SHARE: the load-balancing mask, decided from the routes the host
            // already holds. The Genuine miss count above is the pool's; the share below is a
            // deliberate re-classification of experts that DO have an address, so the miss vote is
            // not disturbed by it. Empty when the switch is unset -> the pre-existing path unchanged.
            std::vector<std::int32_t> cpu_share_mask; // 1 = expert handed to the CPU (diagnostic mask)
            if (columns > 8 && (prefill_share_rows > 0 || prefill_cpu_share_diag())) {
                std::vector<int> expert_rows(static_cast<std::size_t>(routed.experts), 0);
                for (const auto id : fetch.ids) {
                    if (id >= 0 && id < routed.experts) {
                        ++expert_rows[static_cast<std::size_t>(id)];
                    }
                }
                if (prefill_cpu_share_diag()) {
                    std::uint64_t distinct = 0, device_distinct = 0, device_jobs = 0;
                    std::uint64_t small_experts[5] = {0, 0, 0, 0, 0};
                    std::uint64_t small_rows[5]    = {0, 0, 0, 0, 0};
                    const int cuts[5]              = {8, 16, 32, 64, 128};
                    int buckets[6]                 = {0, 0, 0, 0, 0, 0};
                    for (int e = 0; e < routed.experts; ++e) {
                        const int n = expert_rows[static_cast<std::size_t>(e)];
                        if (n == 0) { continue; }
                        ++distinct;
                        if (addressable[static_cast<std::size_t>(e)] != 0) {
                            ++device_distinct;
                            device_jobs += static_cast<std::uint64_t>((n + 63) / 64);
                        }
                        for (int k = 0; k < 5; ++k) {
                            if (n <= cuts[k]) {
                                ++small_experts[k];
                                small_rows[k] += static_cast<std::uint64_t>(n);
                            }
                        }
                        const int bucket = n <= 8 ? 0 : n <= 16 ? 1 : n <= 32 ? 2
                                           : n <= 64 ? 3 : n <= 128 ? 4 : 5;
                        ++buckets[bucket];
                    }
                    std::fprintf(stderr,
                                 "[cpu-share-diag] layer=%u tokens=%d distinct=%llu device=%llu "
                                 "jobs=%llu | <=8 %llu/%llu <=16 %llu/%llu <=32 %llu/%llu "
                                 "<=64 %llu/%llu <=128 %llu/%llu | hist %d,%d,%d,%d,%d,%d\n",
                                 moe.stream->bank_index(), columns,
                                 static_cast<unsigned long long>(distinct),
                                 static_cast<unsigned long long>(device_distinct),
                                 static_cast<unsigned long long>(device_jobs),
                                 static_cast<unsigned long long>(small_experts[0]),
                                 static_cast<unsigned long long>(small_rows[0]),
                                 static_cast<unsigned long long>(small_experts[1]),
                                 static_cast<unsigned long long>(small_rows[1]),
                                 static_cast<unsigned long long>(small_experts[2]),
                                 static_cast<unsigned long long>(small_rows[2]),
                                 static_cast<unsigned long long>(small_experts[3]),
                                 static_cast<unsigned long long>(small_rows[3]),
                                 static_cast<unsigned long long>(small_experts[4]),
                                 static_cast<unsigned long long>(small_rows[4]), buckets[0], buckets[1],
                                 buckets[2], buckets[3], buckets[4], buckets[5]);
                    std::fflush(stderr);
                }
                if (prefill_share_rows > 0) {
                    std::uint64_t shared_experts = 0, shared_rows = 0;
                    cpu_share_mask.assign(addressable.size(), 0);
                    for (int e = 0; e < routed.experts &&
                                    static_cast<std::size_t>(e) < addressable.size();
                         ++e) {
                        const int n = expert_rows[static_cast<std::size_t>(e)];
                        if (n > 0 && n <= prefill_share_rows &&
                            addressable[static_cast<std::size_t>(e)] != 0) {
                            addressable[static_cast<std::size_t>(e)] = 0;
                            cpu_share_mask[static_cast<std::size_t>(e)] = 1;
                            ++shared_experts;
                            shared_rows += static_cast<std::uint64_t>(n);
                        }
                    }
                    missing = 0;
                    for (const auto id : fetch.ids) {
                        if (id >= 0 && static_cast<std::size_t>(id) < addressable.size() &&
                            addressable[static_cast<std::size_t>(id)] == 0) {
                            ++missing;
                        }
                    }
                    static std::uint64_t share_layers = 0, share_experts = 0, share_rows_total = 0;
                    ++share_layers;
                    share_experts += shared_experts;
                    share_rows_total += shared_rows;
                    if (share_layers % 40 == 0) {
                        std::fprintf(stderr,
                                     "[cpu-share] layers=%llu threshold=%d experts/layer=%.1f "
                                     "rows/layer=%.1f\n",
                                     static_cast<unsigned long long>(share_layers), prefill_share_rows,
                                     static_cast<double>(share_experts) / 40.0,
                                     static_cast<double>(share_rows_total) / 40.0);
                        share_experts = 0;
                        share_rows_total = 0;
                    }
                }
            }
            // ledger 105: pure host work, closed here. The addressable-mask H2D below is not in it.
            route_mask_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                          mask_begin)
                    .count();
            if (missing == 0) {
                // port (sm_89): every route this layer published has a full address, so the CPU half
                // has nothing to compute and the merge below would add exactly zero. The layer is
                // the resident form: the same call the fully resident branch makes, so it is
                // bit-identical by construction - which is what the token dump and the PPL gate
                // check. What it removes is the rest of the split apparatus: the 10 KiB read-back,
                // the masked device run into FP32, the merge kernel and the CPU team's wake.
                // P1-A': the one number that has to be compared across kernel shapes. The routed
                // GEMM is asynchronous, so a span around the call measures host submit and not the
                // layer's kernel time; the probe brackets the call with events and drains on the
                // first three layers, which is what shows whether one layer is a sample or a band.
                // Behind NINFER_FFN_SPLIT like the other spans, and it stops after three, so no
                // other layer pays the synchronise.
                static int moe_probe_count = 0;
                const bool probe_layer0 =
                    moe_probe_count < 3 && std::getenv("NINFER_FFN_SPLIT") != nullptr;
                static cudaEvent_t probe_begin = nullptr, probe_end = nullptr;
                if (probe_layer0 && probe_begin == nullptr) {
                    (void)cudaEventCreate(&probe_begin);
                    (void)cudaEventCreate(&probe_end);
                }
                if (probe_layer0) { (void)cudaEventRecord(probe_begin, stream); }
                if (ring_issued > 0 && ring_ws != nullptr) {
                    // P1-C: defer=false - each segment call already ran its own reduce.
                } else if (prefill_segmented) {
                    // Mask B: the experts that were not resident before this layer's install
                    // (the ones ensure just uploaded / the host alias now addresses). It writes
                    // its own FP32 term; ONE merge folds residual + A + B in the same order the
                    // missing>0 path uses (moe_merge_host_term: RNE_bf16(residual + host + gpu)),
                    // so the residual is read and rounded exactly once, like the single-GEMM form.
                    const std::size_t mask_count = static_cast<std::size_t>(moe.stream->count());
                    core::copy_bytes(prefill_seg_mask_dev, prefill_seg_b.data(),
                                     mask_count * sizeof(std::int32_t),
                                     core::TransferDirection::HostToDevice, stream);
                    Tensor seg_mask(prefill_seg_mask_dev, execution.device(), DType::I32,
                                    {static_cast<std::int32_t>(mask_count)});
                    Tensor seg_b = workspace.alloc(DType::FP32, {hidden.ne[0], columns});
                    ops::routed_swiglu(hidden, routed, experts, routes,
                                       ops::ExpertSubset{ops::ExpertSubsetKind::MaskOnes, seg_mask},
                                       ops::MoeEpilogue::Write, seg_b, arena, execution);
                    ops::moe_merge_host_term(seg_b.data, prefill_seg_a_f32, residual.data,
                                             static_cast<int>(hidden.ne[0]) * columns, stream);
                } else {
                    ops::routed_swiglu(hidden, routed, experts, routes, {},
                                       ops::MoeEpilogue::AddResidual, residual, arena, execution);
                }
                ffn_t_mask = std::chrono::steady_clock::now();
                ffn_t_dev  = ffn_t_mask;
                ffn_t_gemm = ffn_t_mask;
                if (probe_layer0) {
                    // Events, not a stream drain: a drain would also wait for the layer's expert
                    // fill, which is queued before this call and is not part of the GEMM.
                    (void)cudaEventRecord(probe_end, stream);
                    (void)cudaEventSynchronize(probe_end);
                    float ms = 0.0f;
                    (void)cudaEventElapsedTime(&ms, probe_begin, probe_end);
                    std::fprintf(stderr, "[ffn-split] moe_layer%d %.3f ms (tokens=%d)\n",
                                 moe_probe_count, double(ms), columns);
                    std::fflush(stderr);
                    ++moe_probe_count;
                }
            } else {
                if (prefill_segmented) {
                    throw std::runtime_error(
                        moe.split->parameter +
                        ": NINFER_PREFILL_SEGMENTED expected every wanted route addressable via "
                        "the host alias (the first masked pass already ran)");
                }
                // The host half has work, so this is the layer that pays phase two. The copy is
                // ordered before the masked device run below, which is the only thing that writes a
                // term this layer's residual merge reads - and the residual it copies is still the
                // one the layer arrived with, which is the constraint that keeps this call above the
                // kernels rather than below them.
                bool doorbell = cpu_doorbell_on && host_term_device != nullptr && streaming &&
                                moe.stream->host() != nullptr;
                if (spec_trace_env && ::mtp_draft_block()) {
                    std::fprintf(stderr, "[spec-mtp] draft-block doorbell=%d host_term=%d host=%d\n",
                                 doorbell ? 1 : 0, host_term_device != nullptr ? 1 : 0,
                                 moe.stream->host() != nullptr ? 1 : 0);
                    std::fflush(stderr);
                }
                if (doorbell) {
                    // The prototype is non-graph: a stream memory wait cannot be captured, so a
                    // captured stream falls back to the synchronous read-back / CPU half.
                    cudaStreamCaptureStatus capturing = cudaStreamCaptureStatusNone;
                    if (cudaStreamIsCapturing(stream, &capturing) != cudaSuccess ||
                        capturing != cudaStreamCaptureStatusNone) {
                        doorbell = false;
                    }
                }
                CpuDoorbellRuntime::Ticket doorbell_ticket;
                if (doorbell) {
                    // Publish x/residual/ids/coefficients to mapped-pinned slots and park the
                    // service thread on the input generation. The stream-ordered input gate is
                    // queued here, before the Device half writes residual/mixed_f32, so the CPU
                    // reads exactly the layer's arrival state.
                    const std::array<std::uint32_t, 3> banks{
                        moe.stream->split_bank(models::text_arch::execution::ExpertMatrixRole::Gate),
                        moe.stream->split_bank(models::text_arch::execution::ExpertMatrixRole::Up),
                        moe.stream->split_bank(models::text_arch::execution::ExpertMatrixRole::Down)};
                    doorbell_ticket = CpuDoorbellRuntime::instance().begin(
                        hidden, residual, routes, routed, moe.stream->host(), banks, addressable,
                        stream);
                    if (spec_trace_env && ::mtp_draft_block()) {
                        std::fprintf(stderr, "[spec-mtp] draft-block doorbell begin done\n");
                        std::fflush(stderr);
                    }
                } else if (fetch.ids_only) {
                    fetch_host_routed_rest(fetch, hidden, residual, routes, stream,
                                           pack_read_back ? pack_span.data : nullptr);
                }
                const auto mask_span =
                    workspace.alloc_bytes(addressable.size() * sizeof(std::int32_t));
                Tensor addressable_device(mask_span.data, execution.device(), DType::I32,
                                          {static_cast<std::int32_t>(addressable.size())});
                core::copy_bytes(addressable_device.data, addressable.data(),
                                 addressable.size() * sizeof(std::int32_t),
                                 core::TransferDirection::HostToDevice, stream);
                ffn_t_mask = std::chrono::steady_clock::now();
                // The Device half writes the routed term of the experts it can address (FP32, no
                // residual); the CPU half computes the rest; one merge folds both into the residual.
                auto mixed_f32 = workspace.alloc(DType::FP32, {hidden.ne[0], columns});
                const bool any_addressable = missing < fetch.ids.size();
                // P1-C: the ring already computed the addressable experts (its segments are
                // disjoint and bit-identical to the one-shot form), so only the CPU half runs for
                // the missing experts; the `None` branch still zeroes the term the merge adds.
                if (any_addressable && ring_issued == 0) {
                    ops::routed_swiglu(hidden, routed, experts, routes,
                                       ops::ExpertSubset{ops::ExpertSubsetKind::MaskOnes,
                                                         addressable_device},
                                       ops::MoeEpilogue::Write, mixed_f32, arena, execution);
                } else {
                    // Nothing to run on the Device; `None` still has to leave a zero term because
                    // the merge below adds it.
                    ops::routed_swiglu(hidden, routed, experts, routes,
                                       ops::ExpertSubset{ops::ExpertSubsetKind::None, {}},
                                       ops::MoeEpilogue::Write, mixed_f32, arena, execution);
                }
                if (spec_trace_env && ::mtp_draft_block()) {
                    std::fprintf(stderr, "[spec-mtp] draft-block masked device done\n");
                    std::fflush(stderr);
                }
                Tensor host_mask(addressable.data(), Device::cpu(), DType::I32,
                                 {static_cast<std::int32_t>(addressable.size())});
                ffn_t_dev = std::chrono::steady_clock::now();
                ninfer::detail::SpanClock clk_host("host_routed");
                if (doorbell) {
                    // No H2D and no host wait: the existing merge kernel runs directly over the
                    // mapped-pinned host_out plane once the service thread has raised its flag.
                    CpuDoorbellRuntime::instance().finish(
                        doorbell_ticket, mixed_f32.data, residual.data,
                        static_cast<int>(mixed_f32.ne[0]) * columns, stream);
                    if (spec_trace_env && ::mtp_draft_block()) {
                        std::fprintf(stderr, "[spec-mtp] draft-block doorbell finish done\n");
                        std::fflush(stderr);
                    }
                } else {
                    // NINFER_PREFILL_CPU_SHARE_EQ (diagnostic, default off, one layer per process):
                    // after the share's own layer arithmetic has been queued, run the Device kernels
                    // over exactly the CPU half's route subset and compare the two FP32 terms bit
                    // for bit. This is the arithmetic-parity question the "CPU writes the per-slot
                    // down values, Device reduces in the original j order" variant stands on.
                    static const bool share_eq = std::getenv("NINFER_PREFILL_CPU_SHARE_EQ") != nullptr;
                    static bool share_eq_done  = false;
                    const bool run_eq = share_eq && !share_eq_done && !cpu_share_mask.empty() &&
                                        columns >= 768; // the grouped regime the 262k recipe runs
                    std::vector<float> eq_host_out;
                    split_host_routed_ffn(
                        fetch, moe,
                        ops::ExpertSubset{ops::ExpertSubsetKind::MaskZeros, host_mask}, mixed_f32,
                        residual, execution, host_term_device, run_eq ? &eq_host_out : nullptr);
                    if (run_eq && host_term_device != nullptr) {
                        share_eq_done = true;
                        const std::size_t eq_values = eq_host_out.size();
                        auto eq_mask_span =
                            workspace.alloc_bytes(cpu_share_mask.size() * sizeof(std::int32_t));
                        core::copy_bytes(eq_mask_span.data, cpu_share_mask.data(),
                                         cpu_share_mask.size() * sizeof(std::int32_t),
                                         core::TransferDirection::HostToDevice, stream);
                        Tensor eq_mask(eq_mask_span.data, execution.device(), DType::I32,
                                       {static_cast<std::int32_t>(cpu_share_mask.size())});
                        auto eq_gpu = workspace.alloc(DType::FP32, {hidden.ne[0], columns});
                        ops::routed_swiglu(
                            hidden, routed, experts, routes,
                            ops::ExpertSubset{ops::ExpertSubsetKind::MaskOnes, eq_mask},
                            ops::MoeEpilogue::Write, eq_gpu, arena, execution);
                        std::vector<float> eq_gpu_host(eq_values);
                        core::copy_bytes(eq_gpu_host.data(), eq_gpu.data, eq_values * sizeof(float),
                                         core::TransferDirection::DeviceToHost, stream);
                        CUDA_CHECK(cudaStreamSynchronize(stream));
                        std::size_t eq_same = 0, eq_nonzero = 0;
                        double eq_max = 0.0;
                        for (std::size_t i = 0; i < eq_values; ++i) {
                            if (eq_host_out[i] != 0.0f || eq_gpu_host[i] != 0.0f) { ++eq_nonzero; }
                            if (std::memcmp(&eq_host_out[i], &eq_gpu_host[i], sizeof(float)) == 0) {
                                ++eq_same;
                            } else {
                                const double d = static_cast<double>(eq_host_out[i]) -
                                                 static_cast<double>(eq_gpu_host[i]);
                                eq_max = std::max(eq_max, std::abs(d));
                            }
                        }
                        std::fprintf(stderr,
                                     "[cpu-share-eq] layer=%u tokens=%d values=%zu nonzero=%zu "
                                     "bit_equal=%zu maxabs=%.9g\n",
                                     moe.stream->bank_index(), columns, eq_values, eq_nonzero, eq_same,
                                     eq_max);
                        std::fflush(stderr);
                    }
                }
                ffn_t_gemm = std::chrono::steady_clock::now();
            }
            if (split_timing_env) {
                static std::uint64_t layers = 0, routes = 0, covered = 0;
                routes += fetch.ids.size();
                covered += fetch.ids.size() - missing;
                if (++layers % 40 == 0) {
                    std::fprintf(stderr,
                                 "[split-form] addressable=%.2f of %.2f routes/layer (host_routes=%u)\n",
                                 static_cast<double>(covered) / 40.0,
                                 static_cast<double>(routes) / 40.0,
                                 moe.stream->split_host_routes());
                    routes = covered = 0;
                }
            }
            }
        }
    }
    // The shared expert, as its own BF16 projection pair. Its coefficient is the sigmoid of the
    // shared logit the routing op just wrote, applied to the term as it enters the residual.
    const auto& shared_gate = moe.split->shared_gate;
    const auto& shared_up   = moe.split->shared_up;
    const auto& shared_down = moe.split->shared_down;
    Tensor act  = workspace.alloc(DType::BF16, {intermediate, columns});
    Tensor term = workspace.alloc(DType::BF16, {hidden_rows, columns});
    // v3 gated_workspace shared-expert hooks (kShGate/kShUp/kShDown): the fused ggml tails stage
    // the gate/up projections and the down epilogue inside one kernel, which leaves nowhere for a
    // LoRA delta to land. A hooked layer therefore takes the unfused five-launch form below and
    // adds its deltas at each projection's output; every other layer keeps the fused tails.
    const auto& loop_la = ninfer::loop::loop_adapter();
    const bool loop_armed = loop_pass >= 0 && loop_layer >= 0 && loop_la.loaded() &&
                            !loop_la.dual_coda && !ninfer::loop::loop_adapter_bypass();
    const bool loop_sh = loop_armed && loop_la.has_sh_lora(loop_pass, loop_layer);
    // NINFER_FUSED_MOE_TAIL takes the same tail as one cooperative launch: gate/up/SiLU, a grid-wide
    // barrier, then the down projection with the sigmoid-scaled residual fold. Same arithmetic and
    // roundings as the pair below, one submission instead of two. Default ON (see
    // moe_fusion_default_on); decode widths only, and it declines (returns false) for a geometry the
    // GGML block-decoder cannot express or a grid the device cannot hold co-resident, which falls
    // back to the pair and then to the five launches.
    const bool fused_tail =
        !loop_sh && moe_fusion_default_on("NINFER_FUSED_MOE_TAIL") && columns == 1 &&
        ops::detail::ggml::launch_swiglu_pair_tail(hidden, shared_gate.weight, shared_up.weight,
                                                   shared_down.weight, shared_coeff, act, residual,
                                                   stream);
    // NINFER_FUSED_MOE_OUT folds the shared expert's five launches into two: SiLU(gate)*up with both
    // projections side by side in one warp, and the down projection with the sigmoid-scaled residual
    // fold in its lane-0 epilogue. Default ON (see moe_fusion_default_on); decode widths only, and it
    // declines (returns false) for any geometry the GGML block-decoder cannot express, which falls
    // back to the five launches unchanged.
    const bool fused_shared =
        !loop_sh && !fused_tail && moe_fusion_default_on("NINFER_FUSED_MOE_OUT") && columns == 1 &&
        ops::detail::ggml::launch_swiglu_pair(hidden, shared_gate.weight, shared_up.weight, act,
                                              stream);
    if (fused_tail) {
        // The cooperative launch above already folded the down projection and the residual.
    } else if (fused_shared) {
        if (!ops::detail::ggml::launch_linear_scaled_add(act, shared_down.weight, shared_coeff,
                                                         residual, stream)) {
            ops::linear(act, shared_down.weight, term, stream);
            ops::scaled_add(term, shared_coeff, residual, stream);
        }
    } else {
        Tensor gate = workspace.alloc(DType::BF16, {intermediate, columns});
        Tensor up   = workspace.alloc(DType::BF16, {intermediate, columns});
        ops::linear(hidden, shared_gate.weight, gate, stream);
        if (loop_sh) {
            ninfer::loop::loop_lora_add_bf16(hidden.data, hidden_rows, gate.data, intermediate,
                                             loop_pass, loop_layer,
                                             ninfer::loop::LoopTarget::kShGate, columns, stream);
        }
        ops::linear(hidden, shared_up.weight, up, stream);
        if (loop_sh) {
            ninfer::loop::loop_lora_add_bf16(hidden.data, hidden_rows, up.data, intermediate,
                                             loop_pass, loop_layer,
                                             ninfer::loop::LoopTarget::kShUp, columns, stream);
        }
        ops::silu_mul(gate, up, act, stream);
        ops::linear(act, shared_down.weight, term, stream);
        if (loop_sh) {
            ninfer::loop::loop_lora_add_bf16(act.data, intermediate, term.data, hidden_rows,
                                             loop_pass, loop_layer,
                                             ninfer::loop::LoopTarget::kShDown, columns, stream);
        }
        ops::scaled_add(term, shared_coeff, residual, stream);
    }
    verify_dump("shared-coeff", shared_coeff, static_cast<std::int32_t>(columns),
                static_cast<std::int32_t>(columns * 4), 1, 0, stream);
    // The residual is final here - the routed term, the CPU half and the shared pair have all been
    // folded in - so this is the only place on the gate/up/down path where the next layer's router
    // can be scored against it. Until S3 this hook existed only on the streamed (fused) path, so the
    // 125B split form produced no prediction at all: `[pf-region] hits=0 calls=0` and every
    // `[pfv] skip ... predicted_ is empty` came from that, not from a wrong region size.
    if (predict_next != nullptr) { predict_next_layer(residual, *predict_next, workspace, execution, moe.stream.get()); }
    // P3.3: the panel was unreachable on this form. `report()` is only ever called from
    // streamed_ffn(), and `PolicyController::layers` was only advanced by step() on the same fused
    // path - so an e2 run printed 816 `[cpu-path]` lines and zero `[ctl] fetch=/cpu share` lines.
    // One layer is finished at this point on BOTH branches above (resident and split), so this is
    // the single place it is counted, exactly once per layer. Printing stays behind the same
    // NINFER_SPLIT_TIMING switch the fused path uses; report() itself is read-only.
    {
        auto& control = policy_controller();
        if (moe.stream != nullptr) {
            // The gate/up/down split path (q4native / e2 / precision) also has GH1 rates, but this
            // block previously only advanced layers; with NINFER_SPLIT_TIMING it printed
            // `cov static=n/a no_miss=n/a capt=n/a capt_ready=n/a` for every report. Feed the same
            // coverage and freeze state the streamed_ffn path feeds so the panel and every
            // controller rule (freeze/graph) see real data on this path too.
            const auto rates = moe.stream->gh1_rates();
            control.observe_coverage(rates.static_pct, rates.no_miss_pct, rates.capturable_pct,
                                     rates.capt_free_pct, rates.capt_ready_pct);
            control.observe_freeze_state(moe.stream->frozen());
            const auto cost = moe.stream->last_cost();
            control.observe_fetch(
                std::chrono::duration<double, std::milli>(ffn_t_fetch - ffn_t0).count() * 1000.0);
            control.observe_upload(cost.upload_ms * 1000.0, cost.uploaded);
            control.observe_misses(cost.uploaded);
            // task-20: the split form now feeds the same controller clock the streamed form
            // uses. The slow pool dial reads decode_tps and the 32-layer window; before this the
            // split path only advanced layers (so every pool window stayed blocked at tps=0).
            {
                static std::chrono::steady_clock::time_point last_tick{};
                static double ewma_layer_ms = 0.0;
                const auto tick = std::chrono::steady_clock::now();
                if (last_tick.time_since_epoch().count() != 0) {
                    const double ms =
                        std::chrono::duration<double, std::milli>(tick - last_tick).count();
                    if (ms > 0.0) {
                        ewma_layer_ms =
                            ewma_layer_ms == 0.0 ? ms : ewma_layer_ms + (ms - ewma_layer_ms) / 16.0;
                        control.observe_decode(1000.0 / (ewma_layer_ms * 40.0));
                    }
                }
                last_tick = tick;
            }
            // task-19: expose host_routes_gate / values to the controller as a relative prefill
            // host-alias signal (the future memory trade reads the excess over its own EWMA).
            if (const auto route_values = moe.stream->split_route_values(); route_values != 0) {
                control.observe_host_alias(moe.stream->split_host_routes(), route_values);
            }
        }
        control.note_layer();
        // Same bus tick and 32-layer slow-pool window the fused path gets from step(); the split
        // form has no step() call. in_prefill is set by the engine dispatch for both path
        // families, so it is not inferred from a split cost heuristic here.
        control.split_path_window();
        if (split_timing_env) { control.report(); }
    }
    // ledger 109: the same stamps the `[ffn]` line averages, printed per layer as deltas under
    // NINFER_GAP_SPLIT so one stalled layer shows up as one number instead of an 8-layer mean. No
    // timestamp is added here - these are the ones the function already keeps.
    if (gap_split_env) {
        const auto end  = std::chrono::steady_clock::now();
        const auto us   = [](auto from, auto to) {
            return std::chrono::duration<double, std::micro>(to - from).count();
        };
        const auto at   = static_cast<std::size_t>(moe.stream != nullptr ? moe.stream->bank_index()
                                                                        : 0);
        const auto line = [&](const char* name, double value) {
            std::fprintf(stderr, "[gap] %s us=%.0f layer=%zu ffn=1\n", name, value, at);
        };
        line("ffn.route", us(ffn_t0, ffn_t_fetch));
        line("ffn.ensure", us(ffn_t_fetch, ffn_t_ensure));
        line("ffn.mask", us(ffn_t_ensure, ffn_t_mask));
        line("ffn.device", us(ffn_t_mask, ffn_t_dev));
        line("ffn.cpu", us(ffn_t_dev, ffn_t_gemm));
        line("ffn.shared", us(ffn_t_gemm, end));
        std::fflush(stderr);
    }
    if (stage_timing_env) {
        const auto end = std::chrono::steady_clock::now();
        const auto ms  = [](auto from, auto to) {
            return std::chrono::duration<double, std::milli>(to - from).count();
        };
        static double sum[8] = {};
        static std::uint64_t ran = 0;
        sum[0] += ms(ffn_t0, ffn_t_fetch);
        sum[1] += ms(ffn_t_fetch, ffn_t_ensure);
        sum[2] += ms(ffn_t_ensure, ffn_t_gemm);
        sum[3] += ms(ffn_t_gemm, end);
        sum[4] += ms(ffn_t0, end);
        sum[5] += ms(ffn_t_ensure, ffn_t_mask);
        sum[6] += ms(ffn_t_mask, ffn_t_dev);
        sum[7] += ms(ffn_t_dev, ffn_t_gemm);
        // ledger 105: the route split, accumulated over the same 8-layer window as the line below.
        // route.table is read here rather than at the call site because ensure() has returned by
        // now, and it is the call that publishes.
        route_table_ms = moe.stream != nullptr ? moe.stream->last_cost().publish_ms : 0.0;
        double route_pre_ms = ms(ffn_t0, ffn_t_fetch) - route_ids_ms - route_wait_ms;
        if (route_pre_ms < 0.0) { route_pre_ms = 0.0; }
        static double rsum[5] = {};
        rsum[0] += route_ids_ms;
        rsum[1] += route_mask_ms;
        rsum[2] += route_table_ms;
        rsum[3] += route_wait_ms;
        rsum[4] += route_pre_ms;
        if (++ran % 8 == 0) {
            std::fprintf(stderr,
                         "[ffn] %.1f ms/layer columns=%d (route %.1f | ensure %.1f | mask %.1f | "
                         "device %.1f | cpu %.1f | shared %.1f)\n",
                         sum[4] / 8.0, columns, sum[0] / 8.0, sum[1] / 8.0, sum[5] / 8.0,
                         sum[6] / 8.0, sum[7] / 8.0, sum[3] / 8.0);
            // ledger 105: which part of `route` a layer is paying. ids/mask/table are what the host
            // issued, wait is the drain behind it, pre is the rest of the bucket; ids+mask+wait+pre
            // is the bucket itself and table is inside ensure (it is the publish leg of layout).
            // `gemm` is not printed as a number: this form stamps the submit (ffn_t_dev) but has no
            // complete timestamp, and the only pair that exists (timeline_gpu_begin/end) is recorded
            // on the fused path, not this one. Adding one would be a GPU timer, which this change
            // is not allowed to add.
            if (route_split_env) {
                std::fprintf(stderr,
                             "[ffn] route split %.3f ms/layer (ids %.3f | mask %.3f | wait %.3f | "
                             "pre %.3f | table %.3f [inside ensure] | gemm n/a) columns=%d\n",
                             (rsum[0] + rsum[1] + rsum[3] + rsum[4]) / 8.0, rsum[0] / 8.0,
                             rsum[1] / 8.0, rsum[3] / 8.0, rsum[4] / 8.0, rsum[2] / 8.0, columns);
            }
            std::fflush(stderr);
            for (double& v : sum) { v = 0.0; }
            for (double& v : rsum) { v = 0.0; }
        }
    }
}

void streamed_ffn(const Tensor& hidden, const RoutedMoeParameters& moe, Tensor& residual,
  WorkspaceArena& workspace, DeviceExecutionView execution,
  const Tensor* predictor_input, const RoutedMoeParameters* predict_next) {
  if (std::getenv("NINFER_ROUTE_ADAPTIVE_DEBUG") != nullptr && hidden.ne[1] <= 8) {
    static std::atomic<int> streamed_logs{0};
    if (streamed_logs.fetch_add(1) < 16) {
      std::fprintf(stderr, "[streamed-ffn] columns=%d adaptive_enabled=%d\n", hidden.ne[1],
                   ninfer::expert_route_adaptive_enabled() ? 1 : 0);
      std::fflush(stderr);
    }
  }
  const bool layer_timing = std::getenv("NINFER_SPLIT_TIMING") != nullptr;
    // port (sm_89): the 19.4 GiB pool latches cudaErrorInvalidValue somewhere before this layer's
    // routing launch, and the routing check is only the first one that asks. This asks earlier: on
    // the FFN's own entry, before anything in it is queued. Off unless NINFER_DEBUG_LATCH is set.
    if (std::getenv("NINFER_DEBUG_LATCH") != nullptr) {
        static std::uint64_t shown = 0;
        const cudaError_t latched  = cudaGetLastError();
        if (latched != cudaSuccess && shown++ < 6) {
            std::fprintf(stderr, "[latch] ffn entry (bank=%u): %s\n", moe.stream->bank_index(),
                         cudaGetErrorString(latched));
            std::fflush(stderr);
        }
    }
    // Last layer's Device pair is certainly finished by now, so this read is free. Doing it here,
    // before any work is queued, is what keeps the measurement out of the thing being measured.
    timeline_gpu_collect();
    LayerScope layer_scope(layer_timing);
    // Four-way split of a layer, so "unaccounted" can be attributed instead of shrugged at: what the
    // layer spent before the read-back, the read-back itself, ensure, and everything after the kernel
    // launch. The ids-only experiment moved 85 us into "unaccounted" and this is what says where.
    const auto t_layer_begin = std::chrono::steady_clock::now();
    double seg_pre_ms = 0.0;
    StageSample stage_sample(execution.stream);
    StageSample::state().calls++;
    const auto columns       = hidden.ne[1];
    const auto& routed       = moe.profile.routed;
    auto ids                 = workspace.alloc(DType::I32, {routed.top_k, columns});
    auto coefficients        = workspace.alloc(DType::FP32, {routed.top_k, columns});
    auto shared_coefficients = workspace.alloc(DType::FP32, {columns});
    const auto scratch = workspace.alloc_bytes(std::max(stream_route_bytes(moe, columns, columns),
                                                        stream_expert_bytes(moe, columns, columns)));
    const ops::RouteProfile route_profile{routed.ffn.hidden, routed.experts, routed.top_k};
    ops::ExpertRoutes routes{ids, coefficients};
    try {
        MemoryArena arena(MemorySpan{scratch.data, scratch.bytes, execution.device()});
        ops::topk_softmax_route(hidden, route_profile, moe.fused_control(), routes,
                                shared_coefficients,
                                arena, execution);
    } catch (const std::exception& error) {
        throw std::invalid_argument(std::string("expert stream route: ") + error.what());
    }
    // port (sm_89): Q68b. Two uses of one prediction - what this layer's routes would be if its
    // router saw the *previous* layer's residual stream:
    //   * NINFER_LAYER_PROBE=2 measures it against the real routes;
    //   * NINFER_PREFETCH_PREDICT=1 hands it to the stream, which is where the read-ahead decision
    //     lives, so the queue can fetch "predicted and not resident" instead of "historically hot".
    // The prediction is computed here because only this scope has both the router and the stream.
    static const bool predict_routes = router_predict_enabled();
    if (predictor_input != nullptr && columns == 1 && (router_probe_enabled() || predict_routes)) {
        auto guess_ids    = workspace.alloc(DType::I32, {routed.top_k, 1});
        auto guess_coeffs = workspace.alloc(DType::FP32, {routed.top_k, 1});
        auto guess_shared = workspace.alloc(DType::FP32, {1});
        auto guess_scratch = workspace.alloc_bytes(stream_route_bytes(moe, 1, 1));
        MemoryArena guess_arena(
            MemorySpan{guess_scratch.data, guess_scratch.bytes, execution.device()});
        ops::ExpertRoutes guessed{guess_ids, guess_coeffs};
        ops::topk_softmax_route(*predictor_input, route_profile, moe.fused_control(), guessed,
                                guess_shared,
                                guess_arena, execution);
        std::vector<std::int32_t> guess(routed.top_k);
        const std::size_t bytes = static_cast<std::size_t>(routed.top_k) * sizeof(std::int32_t);
        (void)core::try_copy_bytes(guess.data(), guess_ids.data, bytes,
                                   core::TransferDirection::DeviceToHost, execution.stream);
        if (predict_routes) {
            (void)cudaStreamSynchronize(execution.stream);
            moe.stream->set_predicted(guess);
        }
        if (router_probe_enabled()) {
            // Diagnostic: two 32-byte read-backs and a sync per layer, which is why the probe is not
            // the mechanism.
            std::vector<std::int32_t> actual(routed.top_k);
            (void)core::try_copy_bytes(actual.data(), ids.data, bytes,
                                       core::TransferDirection::DeviceToHost, execution.stream);
            (void)cudaStreamSynchronize(execution.stream);
            std::size_t hit = 0;
            for (const auto id : actual) {
                for (const auto other : guess) {
                    if (id == other) { ++hit; break; }
                }
            }
            static double recall_sum = 0.0;
            static std::uint64_t probes = 0;
            recall_sum += static_cast<double>(hit) / static_cast<double>(routed.top_k);
            if (++probes % 40 == 0) {
                std::fprintf(stderr, "[probe2] recall_pred=%.3f layers=%llu\n", recall_sum / 40.0,
                             static_cast<unsigned long long>(probes));
                std::fflush(stderr);
                recall_sum = 0.0;
            }
        }
    }
    // port (sm_89): one read-back per layer. The residency decision needs the 32 route ids and the
    // CPU half needs the layer inputs; they come down in the same batch with one stream synchronise.
    // The split path used to pay two - a 32-byte copy inside ensure and the inputs here - and that
    // was 40 x ~0.3 ms of the token on this driver.
    // One device block for the read-back and one for the CPU term, so the split path pays one
    // transfer per layer and the merge needs no read-back at all.
    const std::size_t handoff_x    = static_cast<std::size_t>(hidden.ne[0]) * columns;
    const std::size_t handoff_ids  = static_cast<std::size_t>(routed.top_k) * columns;
    const std::size_t handoff_term = handoff_x;
    auto pack_span      = workspace.alloc_bytes(ops::moe_pack_host_fetch_bytes(
        handoff_x * 2, handoff_x * 2, handoff_ids * 4, handoff_ids * 4));
    auto host_term_span = workspace.alloc_bytes(handoff_term * sizeof(float));
    // port (sm_89): the merged read-back measured 4.66/4.88 ms per token against 4.05 for the four
    // copies, so it stays behind a switch; the device merge replaces join+merge+write and is on.
    // port (sm_89): on by default. It trades three submissions for one pack kernel plus one
    // transfer, which is less work even where the wall clock is inside this box's noise.
    // NINFER_DMA_PACK=0 keeps the four copies for A/B.
    static const bool pack_read_back = std::getenv("NINFER_DMA_PACK") == nullptr ||
                                       std::getenv("NINFER_DMA_PACK")[0] != '0';
    void* pack_device = pack_read_back ? pack_span.data : nullptr;
    void* host_term_device = std::getenv("NINFER_HOST_MERGE_CPU") != nullptr ? nullptr
                                                                           : host_term_span.data;
    std::optional<HostRoutedFetch> early;
    const auto fetch_begin = std::chrono::steady_clock::now();
    seg_pre_ms = std::chrono::duration<double, std::milli>(fetch_begin - t_layer_begin).count();
    // Input probe, same counter as the output one: tells whether a differing output layer already
    // had a differing input (then the MoE is innocent and the difference is upstream).
    if (std::getenv("NINFER_LAYER_OUT_PROBE") != nullptr &&
        moe.stream->bank_index() == 0) {
        static std::uint32_t shown_in = 0;
        if (shown_in < 400) {
            const auto bytes = static_cast<std::size_t>(hidden.ne[0]) *
                               static_cast<std::size_t>(hidden.ne[1]) * 2U;
            std::vector<std::uint8_t> host(bytes);
            if (core::try_copy_bytes(host.data(), hidden.data, bytes,
                                     core::TransferDirection::DeviceToHost, execution.stream)) {
                (void)cudaStreamSynchronize(execution.stream);
                std::uint64_t h = 1469598103934665603ULL;
                for (const auto byte : host) {
                    h ^= byte;
                    h *= 1099511628211ULL;
                }
                std::fprintf(stderr, "[in] n=%u bank=0 hash=%016llx cols=%d\n", shown_in,
                             static_cast<unsigned long long>(h), hidden.ne[0]);
                // Same layer, the other two inputs the MoE reads: the residual it adds into, and
                // the route ids.
                const auto res_bytes = static_cast<std::size_t>(residual.ne[0]) *
                                       static_cast<std::size_t>(residual.ne[1]) * 2U;
                std::vector<std::uint8_t> res_host(res_bytes);
                const auto id_bytes = static_cast<std::size_t>(routes.ids.ne[0]) *
                                      static_cast<std::size_t>(routes.ids.ne[1]) * 4U;
                std::vector<std::uint8_t> id_host(id_bytes);
                auto fnv = [](const std::vector<std::uint8_t>& bytes) {
                    std::uint64_t value = 1469598103934665603ULL;
                    for (const auto byte : bytes) {
                        value ^= byte;
                        value *= 1099511628211ULL;
                    }
                    return value;
                };
                if (core::try_copy_bytes(res_host.data(), residual.data, res_bytes,
                                         core::TransferDirection::DeviceToHost, execution.stream) &&
                    core::try_copy_bytes(id_host.data(), routes.ids.data, id_bytes,
                                         core::TransferDirection::DeviceToHost, execution.stream)) {
                    (void)cudaStreamSynchronize(execution.stream);
                    std::fprintf(stderr, "[pre] n=%u residual=%016llx ids=%016llx top_k=%d tok=%d\n",
                                 shown_in, static_cast<unsigned long long>(fnv(res_host)),
                                 static_cast<unsigned long long>(fnv(id_host)), routes.ids.ne[0],
                                 routes.ids.ne[1]);
                    // The shared-gate coefficients are the last input of the layer. If these match
                    // too, the kernel call is identical and the difference is inside the kernel.
                    const auto sc_bytes = static_cast<std::size_t>(shared_coefficients.ne[0]) *
                                          static_cast<std::size_t>(shared_coefficients.ne[1]) * 4U;
                    std::vector<std::uint8_t> sc_host(sc_bytes);
                    if (core::try_copy_bytes(sc_host.data(), shared_coefficients.data, sc_bytes,
                                             core::TransferDirection::DeviceToHost,
                                             execution.stream)) {
                        (void)cudaStreamSynchronize(execution.stream);
                        std::fprintf(stderr, "[pre] n=%u shared_coeff=%016llx elems=%d\n", shown_in,
                                     static_cast<unsigned long long>(fnv(sc_host)),
                                     shared_coefficients.ne[0] * shared_coefficients.ne[1]);
                    } else {
                        (void)cudaGetLastError();
                    }
                    std::fflush(stderr);
                } else {
                    (void)cudaGetLastError();
                }
                std::fflush(stderr);
            } else {
                (void)cudaGetLastError();
            }
            ++shown_in;
        }
    }
    // On by default wherever the freeze holds: `static_covered()` is a promise that every route has
    // an address, and since the boundary materialises the set (`pool_unready == 0`) it is now also a
    // promise that those addresses hold the right bytes. Measured at 12 GiB, 256 tokens: same hash and
    // the same PPL as the full path, 6.25 s against 8.02 s. The switch stays so the comparison is one
    // env away, and so the controller can still turn it off per deployment.
    static const bool static_fast_off = std::getenv("NINFER_STATIC_FAST_OFF") != nullptr;
    const bool static_covered = !static_fast_off && moe.stream->static_covered();
    // Bisect switch: with PARTIAL set, ffn still skips its own read-back but ensure() runs its full
    // path (and does the copy itself). If that matches the baseline, the divergence is in what
    // ensure() was skipping (pool refresh / placement); if it does not, it is the empty id list the
    // all_resident branch now decides on.
    const bool static_skip_ensure =
        static_covered && std::getenv("NINFER_STATIC_FAST_PARTIAL") == nullptr;
    if (!o1_skip_armed() && !moe.stream->fully_resident() && !static_covered) {
        // Which shape to ask for is a measurement, not a policy: the controller already tracks how
        // many experts a layer has to move, and a pool that misses almost nothing only needs the ids.
        // A pool that misses often would pay the second transfer on top of the first, so it gets the
        // full read-back in one go, exactly as before.
        const double misses = policy_controller().signals.miss_per_layer;
        // port (sm_89): the two-phase read-back is the default now, and the reason it is not the
        // ids-only guess this file used to describe is that the second phase is decided by data:
        // phase one brings the ids down, ensure() places them, and only a layer that actually has
        // routes on the CPU half calls fetch_host_routed_rest(). The old shape made that decision
        // from the controller's miss estimate BEFORE the placement existed, which is why a pool that
        // missed 21% of its routes took the expensive transfer on every layer while a layer that
        // ended up fully covered still paid for it.
        //
        // Measured at 16 GiB, 512 then 1024 tokens in one session: ids-only read-back cost 0.022-0.031
        // ms a layer against 0.070 and decode came out 136.8 against 148.1, with the saved time
        // reappearing as ~85 us of unaccounted time a layer. That measurement was of the SHAPE
        // (fetch the ids and stop), not of this change: a layer that then needed the rest still had
        // to fetch it, and the run had no way to tell whether the second phase paid. The flag below
        // therefore keeps the single-shot form one env away, so the two can be compared.
        //
        // The controller keeps one real vote: a pool that misses essentially every route is going to
        // need phase two on essentially every layer, and then the single-shot form is a round trip
        // cheaper. That is a decision from the stream's own measurement rather than a hidden
        // constant, and it only fires on a pool that is far from holding the model.
        static const char* const ids_switch = std::getenv("NINFER_FETCH_IDS");
        const bool ids_requested            = ids_switch == nullptr || ids_switch[0] != '0';
        const bool ids_only                 = ids_requested && !(misses >= 0.50);
        // P1: the ring's three copies are queued here, in front of the read-back this branch is about
        // to do anyway, so the synchronise inside fetch_host_routed() covers them too. The drain
        // (pred_ring_complete) happens after ensure(), where the pinned bytes are final.
        const bool ring_armed = moe.stream->pred_ring_armed();
        if (ring_armed) { moe.stream->pred_ring_begin_fetch(execution.stream); }
        early.emplace(ids_only
                          ? fetch_ids_only(routes, execution.stream)
                          : fetch_host_routed(hidden, routes, residual, execution.stream,
                                              pack_device));
    }
    const double fetch_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - fetch_begin)
                                .count();
    // port (sm_89): O1's verdict, read from the previous call of this same bank. The read-back above
    // has synchronised the stream, so the word - and the mask copy behind it - this bank's last layer
    // wrote are final, and the host scans exactly the array the kernel read.
    if (coverage_probe().enabled) {
        auto& probe     = coverage_probe();
        const auto bank = static_cast<std::size_t>(moe.stream->bank_index());
        probe.build(static_cast<std::uint32_t>(bank), moe.stream->count());
        if (probe.pending[bank] != 0) {
            probe.pending[bank] = 0;
            // The host's answer, over the same array and the same routes: the mask copy the kernel's
            // layer enqueued, scanned by the ids that layer routed to.
            const auto* seen = probe.seen(static_cast<std::uint32_t>(bank));
            const auto& ids  = probe.ids[bank];
            std::uint64_t uncovered = 0, extra = 0;
            for (std::size_t i = 0; i < probe.mask_size; ++i) {
                extra += seen[i] != 0 && moe.stream->resident_mask_host()[i] == 0 ? 1 : 0;
            }
            for (const auto expert : ids) {
                const bool inside = expert >= 0 && expert < static_cast<std::int32_t>(probe.mask_size);
                if (!inside || seen[expert] == 0) { ++uncovered; }
            }
            const std::uint32_t now = moe.stream->route_coverage_read();
            probe.mask_extra += extra;
            probe.device_total += now;
            probe.host_total += uncovered;
            if (now != uncovered) { ++probe.mismatch; }
            if (now != 0) { ++probe.uncovered; }
            if (++probe.compared % 40 == 0) {
                std::fprintf(stderr,
                             "[o1v] compared=%llu mismatch=%llu | device=%llu host=%llu | "
                             "uncovered layers=%llu | mask extra over host set=%llu\n",
                             static_cast<unsigned long long>(probe.compared),
                             static_cast<unsigned long long>(probe.mismatch),
                             static_cast<unsigned long long>(probe.device_total),
                             static_cast<unsigned long long>(probe.host_total),
                             static_cast<unsigned long long>(probe.uncovered),
                             static_cast<unsigned long long>(probe.mask_extra));
                std::fflush(stderr);
            }
        }
    }
    try {
        // `assume_covered` is O1's arm: inside a step whose last verdict was clean, every layer is
        // expected to be covered, and taking ensure()'s covered path without its own read-back is
        // what removes the 0.06 ms a layer the skip path still paid after the fetch was gone. A wrong
        // claim is caught by the step gate, not trusted.
        static const bool device_verdict = std::getenv("NINFER_O1_DEVICE") != nullptr;
        const bool assume_covered        = device_verdict && o1_skip_armed();
        if (!moe.stream->ensure(ids.data, routed.top_k, columns, execution.stream,
                                early ? early->ids.data() : nullptr,
                                assume_covered || static_skip_ensure)) {
            // The pool cannot hold this layer: the shared expert still runs on the device (subset
            // None touches only the shared term), and the routed term moves to the host tier.
            // Keep the shared term in FP32 so that the host fallback can fold it into the same
            // residual rounding the device epilogue performs once per layer.
            // Take the inputs the CPU half needs before the Device half is launched, so the two
            // can then run concurrently.
            // The pool refused the whole layer, so the CPU half has work by construction: whatever
            // phase one brought down, the rest is needed now. A layer that reached here without a
            // phase one (the skip path, a frozen set, the static-covered promise) still takes the
            // single-shot form, exactly as before. Either way the copy is ordered in front of the
            // shared-term launch below, which is the only thing that could touch these buffers.
            HostRoutedFetch fetch;
            if (early) {
                fetch = std::move(*early);
                if (fetch.ids_only) {
                    fetch_host_routed_rest(fetch, hidden, residual, routes, execution.stream,
                                           pack_device);
                }
            } else {
                fetch = fetch_host_routed(hidden, routes, residual, execution.stream, pack_device);
            }
            auto shared_f32 = workspace.alloc(DType::FP32, {hidden.ne[0], columns});
            MemoryArena shared_arena(MemorySpan{scratch.data, scratch.bytes, execution.device()});
            ops::routed_swiglu(hidden, routed, moe.stream->experts(), routes,
                               ops::ExpertSubset{ops::ExpertSubsetKind::None, {}},
                               ops::ScaledSwiGLUTerm{moe.fused_shared(), shared_coefficients},
                               ops::MoeEpilogue::Write, shared_f32, shared_arena, execution);
            host_routed_ffn(fetch, moe, ops::ExpertSubset{ops::ExpertSubsetKind::All, {}},
                            shared_f32, residual, execution, host_term_device);
            return;
        }
    } catch (const std::exception& error) {
        throw std::invalid_argument(std::string("expert stream upload: ") + error.what());
    }
    // P1: the prediction ring's entry, read where the layer's own ids were just read. The order is the
    // measurement's correctness, and it is the same order ensure_split uses:
    //
    //   * after ensure(), so the region's hit count (taken at the top of ensure_split) measures what the
    //     region held when the layer ARRIVED, and does not count the bytes this very call just queued;
    //   * before the routed GEMM is launched, so the fill's copies are ordered in front of the kernels
    //     that would otherwise read a cold slot.
    //
    // It adds no synchronise: the copies were enqueued before fetch_host_routed()'s own wait.
    if (moe.stream->pred_ring_armed()) {
        std::vector<std::int32_t> drained;
        const auto delivered =
            moe.stream->pred_ring_complete(drained, routed.top_k * columns);
        if (delivered > 0) {
            moe.stream->set_predicted(std::move(drained));
            if (moe.stream->prefetch_region_slots() != 0) { moe.stream->stage_predicted(execution.stream); }
        }
    }
    // port (sm_89): O1's verdict, written after ensure() so it describes the mask this layer will run
    // under. The word is mapped, so the host reads it a step later at a synchronise it already pays -
    // no read-back of the ids is added to the layer, which is the property that makes this worth
    // building at all.
    if (coverage_probe().enabled) {
        auto& probe = coverage_probe();
        Tensor coverage_mask(const_cast<void*>(moe.stream->resident_mask()), execution.device(),
                             DType::I32, {static_cast<std::int32_t>(moe.stream->count())});
        ops::route_coverage(ids, coverage_mask, 1, moe.stream->route_coverage_device(), execution);
        // The same 256 words, copied to pinned memory on the same stream right behind the kernel: the
        // host scan that checks it happens a step later and must see the array the kernel saw, not
        // whatever the placement has done since.
        core::copy_bytes(probe.mask_staging[moe.stream->bank_index()]->data(),
                         coverage_mask.data, probe.mask_size * sizeof(std::int32_t),
                         core::TransferDirection::DeviceToHost, execution.stream);
    }
    // port (sm_89): O1's skip, after ensure rather than instead of it. ensure() is what publishes the
    // mask and the offset table and rebases the window onto the current resident set - a layer that
    // returned before it ran with the previous layer's addressing, which is why the first version of
    // this branch differed from the normal path on 42 of 48 tokens. ensure() takes the ids on the
    // device, so it costs no read-back; only the ids and the inputs stay on the device.
    if (o1_skip_armed()) {
        const auto skip_mask_size = static_cast<std::int32_t>(moe.stream->count());
        Tensor skip_mask(const_cast<void*>(moe.stream->resident_mask()), execution.device(),
                         DType::I32, {skip_mask_size});
        try {
            MemoryArena arena(MemorySpan{scratch.data, scratch.bytes, execution.device()});
            timeline_gpu_begin(execution.stream);
            ops::routed_swiglu(hidden, routed, moe.stream->experts(), routes,
                               ops::ExpertSubset{ops::ExpertSubsetKind::MaskOnes, skip_mask},
                               ops::ScaledSwiGLUTerm{moe.fused_shared(), shared_coefficients},
                               ops::MoeEpilogue::AddResidual, residual, arena, execution,
                               step_miss_device());
            timeline_gpu_end(execution.stream);
        } catch (const std::exception& error) {
            throw std::invalid_argument(std::string("expert stream skip run: ") + error.what());
        }
        // Same nodes as the normal path. Without this the branch returns before the block that
        // accumulates them and everything ensure() just spent lands in "unaccounted" - which is what
        // made the first skip measurement look like the read-back's cost had merely moved.
        if (layer_timing) {
            const auto cost = moe.stream->last_cost();
            auto& state     = timeline();
            state.seg_pre += seg_pre_ms;
            state.seg_ensure += std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - fetch_begin)
                                    .count();
            state.ens_route += cost.route_ms;
            state.ens_layout += cost.layout_ms;
            state.ens_upload += cost.upload_ms;
        }
        return;
    }
    // port (sm_89): O5, first half - keep a RAM copy of every expert this step routes to.
    //
    // A split layer's upload reads the image out of the artifact and copies it into the pool: 211 us
    // per expert at 8 GiB, of which roughly two thirds is that read. The host tier already exists and
    // the cache already prefers it as a source when the expert is there; what was missing is anyone
    // filling it on the split path (the tier is only touched by the whole-layer CPU fallback). With a
    // copy in RAM, a repeat miss becomes one DMA instead of a read plus a DMA.
    if (std::getenv("NINFER_HOST_MIRROR") != nullptr && early && !moe.stream->fully_resident()) {
        if (auto* host_tier = moe.stream->host()) {
            static thread_local std::vector<std::int32_t> routes;
            static thread_local std::vector<std::int32_t> warm_list;
            routes.clear();
            routes.reserve(early->ids.size());
            for (const auto id : early->ids) {
                if (id >= 0) { routes.push_back(static_cast<TokenId>(id)); }
            }
            // Admission by probability, not by contact: only an expert that has already been routed
            // a few times is worth a RAM slot. Everything else stays on disk, which is what keeps the
            // warm tier a partition instead of a second copy of the model.
            // Admission on eviction (1y.7 step 3b): what the Device pool just dropped is exactly the
            // set with a demonstrated short reuse distance. Admission on routes flooded the tier -
            // 7.3 of 8 per layer across 40 banks rolled a 3200-slot arena over in ~10 steps, and the
            // hit rate stayed at zero.
            const auto demoted = moe.stream->demoted_this_step();
            warm_list.assign(demoted.begin(), demoted.end());
            if (!warm_list.empty()) {
                const auto fill_begin = std::chrono::steady_clock::now();
                host_tier->ensure(ExpertBankId{moe.stream->bank_index()}, warm_list, nullptr);
                const double fill_us = std::chrono::duration<double, std::micro>(
                                           std::chrono::steady_clock::now() - fill_begin)
                                           .count();
                // What one admitted expert costs to keep, so the controller can weigh it against
                // what one hit saves (1y.7 step 3f).
                auto& policy = policy_controller();
                const double per_expert = fill_us / static_cast<double>(warm_list.size());
                policy.signals.mirror_fill_us_per_expert +=
                    (per_expert - policy.signals.mirror_fill_us_per_expert) / 16.0;
                // Does the tier actually answer for what it was just given? A zero hit rate in the
                // cache is ambiguous between "the policy admits the wrong experts" and "the tier
                // cannot hand them back"; this one probe separates them.
                if (moe.stream->bank_index() == 0) {
                    std::uint64_t probe_bytes = 0;
                    const bool probe_slot = host_tier->arena_probe_image(
                        moe.stream->bank_index(), static_cast<std::uint32_t>(warm_list.front()),
                        probe_bytes);
                    static std::uint64_t probes = 0, answered = 0;
                    ++probes;
                    if (probe_slot && probe_bytes != 0) { ++answered; }
                    if (probes % 40 == 0) {
                        std::fprintf(stderr, "[mirror] tier answers %.0f%% (bytes=%llu)\n",
                                     100.0 * static_cast<double>(answered) / 40.0,
                                     static_cast<unsigned long long>(probe_bytes));
                        std::fflush(stderr);
                        answered = 0;
                    }
                }
            }
            // One line per token: how many experts the admission rule let into the warm tier. A zero
            // here means the policy filtered everything (the tier is empty for a reason we can name);
            // a healthy number with an empty arena means the tier is not answering instead.
            static std::uint64_t mirror_layers = 0;
            static std::uint64_t mirror_admitted = 0;
            static std::uint64_t mirror_routes = 0;
            mirror_admitted += warm_list.size();
            mirror_routes += routes.size();
            if (++mirror_layers % 40 == 0) {
                std::fprintf(stderr, "[mirror] admitted=%.1f/layer of %.1f routes\n",
                             static_cast<double>(mirror_admitted) / 40.0,
                             static_cast<double>(mirror_routes) / 40.0);
                std::fflush(stderr);
                mirror_admitted = 0;
                mirror_routes = 0;
            }
        }
    }
    if (layer_timing) {
        const auto cost = moe.stream->last_cost();
        auto& state     = timeline();
        state.seg_pre += seg_pre_ms;
        state.seg_ensure += std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - fetch_begin)
                                .count() - fetch_ms;
        state.ens_route += cost.route_ms;
        state.ens_layout += cost.layout_ms;
        state.ens_upload += cost.upload_ms;
    }
    if (!moe.stream->fully_resident()) {
        // Split layer: the pool holds the experts this layer routes to most, the host tier covers
        // the rest. Both halves land in FP32 and are folded into the residual once, so a split
        // layer rounds exactly like a resident or a fully hosted one.
        auto fetch           = early ? std::move(*early) : HostRoutedFetch{};
        const auto mask_host = moe.stream->resident_mask_host();
        // A layer that only brought the ids down has to fetch the rest now: the host half needs x,
        // the residual before the layer, and the coefficients. This is the case the two-phase shape
        // was betting against, so it is the one place that pays a second transfer - and it is also
        // the place the single-shot form paid for unconditionally.
        //
        // The read-back cannot be moved below this point to save the ids round trip: it has to be
        // enqueued before the Device half's kernel writes the routed term, and the residual it copies
        // must be the one the layer arrived with. Moving the call down was measured and it changed
        // the golden tokens. The two read-backs also cannot disagree about the ids any more - the
        // ids are read once, in phase one, and this phase does not touch them - which is why the
        // "ids changed between the two read-backs" warning that guarded the old re-fetch is gone.
        if (fetch.ids_only) {
            fetch_host_routed_rest(fetch, hidden, residual, routes, execution.stream, pack_device);
        }
        // Task-11 lightweight counts for the streamed fused/GGML host-leg decode path. Count
        // AFTER the ids-only early fetch has materialised fetch.ids: Q4X/Flash-Next dynamic
        // window decode uses early=false/ids_only path, so the old placement before this call
        // counted an empty vector (route_samples stayed 0). Decode only; prefill excluded.
        if ((columns <= 8 || (::verification_pass() && columns > 1)) &&
            ninfer::expert_route_adaptive_enabled()) {
            const std::uint32_t layer = moe.stream->adaptive_layer_index();
            if (std::getenv("NINFER_ROUTE_ADAPTIVE_DEBUG") != nullptr) {
                static std::atomic<int> debug_logs{0};
                if (debug_logs.fetch_add(1) < 16) {
                    std::fprintf(stderr,
                                 "[route-adaptive] layer=%u columns=%d fetch_ids=%zu bank=%u\n",
                                 layer, columns, fetch.ids.size(), moe.stream->bank_index());
                    std::fflush(stderr);
                }
            }
            for (const auto expert : fetch.ids) {
                if (expert >= 0 && expert < routed.experts) {
                    ninfer::expert_route_adaptive_note(layer,
                                                       static_cast<std::uint32_t>(expert));
                }
            }
        }
        // The pool decides how a layer MAY run; the routing decides how it HAS to run. When every
        // route this step publishes is already resident, the host half is empty and the whole split
        // apparatus - the masked subset kernel, the FP32 intermediate, the merge - computes what the
        // resident path computes directly. Measured at 12 GiB: coverage is already 100% there and
        // decode was still 45.9 tok/s against 214-235 when the layer is fully resident, because the
        // split path was taken on the pool's shape alone.
        bool all_resident = true;
        std::uint64_t missing = 0;
        for (std::size_t i = 0; i < fetch.ids.size(); ++i) {
            const auto expert = fetch.ids[i];
            if (expert < 0 ||
                static_cast<std::size_t>(expert) >= mask_host.size() || !mask_host[expert]) {
                ++missing;
                all_resident = false;
            }
        }
        if (layer_timing) { timeline().missing += missing; }
        // Which shape this layer takes. The all_resident tail is only equivalent when every route is
        // pool resident; a route served from the host set needs the split shape (FP32 term + merge).
        // A fast path that forces the tail over host routes changes the arithmetic, not just the cost.
        {
            static std::uint64_t ar_layers = 0, split_layers = 0;
            if (all_resident) { ++ar_layers; } else { ++split_layers; }
            if ((ar_layers + split_layers) % 40 == 0) {
                std::fprintf(stderr, "[shape] all_resident=%llu split=%llu\n",
                             static_cast<unsigned long long>(ar_layers),
                             static_cast<unsigned long long>(split_layers));
                std::fflush(stderr);
            }
        }
        // The routes this layer handed the Device, kept until the next call of this bank so the check
        // above can ask what they cost against the mask the kernel actually read.
        if (coverage_probe().enabled) {
            auto& probe     = coverage_probe();
            const auto bank = static_cast<std::size_t>(moe.stream->bank_index());
            probe.build(static_cast<std::uint32_t>(bank), moe.stream->count());
            probe.ids[bank].assign(fetch.ids.begin(), fetch.ids.end());
            probe.pending[bank] = 1;
        }
        // O1 step 2's decision numbers. The prediction the plan wants to act on is "the previous
        // step was clean, so this one is too", and it is taken for a whole step: a layer that skips
        // its read-back cannot hand its routes to the host half, so a wrong prediction costs a
        // whole-step replay. That makes the per-layer rate (88.7% at 16 GiB, 3c930cb7) the wrong
        // number to plan on - what decides the design is how often a STEP is predicted clean and is
        // clean. Per bank, the prediction is this same layer's answer on the previous step.
        if (std::getenv("NINFER_O1_PREDICT") != nullptr && hidden.ne[1] == 1) {
            auto& stream = *moe.stream;
            static StepPrediction tally;
            // Banks appear in pipeline order, one call per layer per step, so a bank 0 after a
            // non-empty step closes the previous one.
            if (stream.bank_index() == 0 && tally.layers > 0) {
                ++tally.steps;
                if (tally.predicted) {
                    ++tally.candidates;
                    if (tally.actual) {
                        ++tally.hits;
                    } else {
                        ++tally.replays;
                        tally.dropped += tally.missing;
                    }
                }
                if (tally.steps % 8 == 0) {
                    std::fprintf(stderr,
                                 "[o1p] steps=%llu cand=%llu hit=%llu replay=%llu dropped=%llu\n",
                                 static_cast<unsigned long long>(tally.steps),
                                 static_cast<unsigned long long>(tally.candidates),
                                 static_cast<unsigned long long>(tally.hits),
                                 static_cast<unsigned long long>(tally.replays),
                                 static_cast<unsigned long long>(tally.dropped));
                    std::fflush(stderr);
                }
                tally.layers  = 0;
                tally.predicted = true;
                tally.actual    = true;
                tally.missing   = 0;
            }
            ++tally.layers;
            const bool covered = missing == 0;
            tally.predicted = tally.predicted && stream.predicted_covered();
            tally.actual    = tally.actual && covered;
            tally.missing += missing;
            stream.note_layer_covered(covered);
        }
        // port (sm_89): O1's counter. The Device half counted the routes its mask dropped; the host
        // just counted the same routes from the ids it fetched, and that host count is the only one
        // that can be checked - it comes from data, not from the mask the placement itself wrote.
        // The reading is one layer behind (the fetch that synchronised only covered the layers before
        // this one), which is what observe_missed compares against. Off unless NINFER_O1_MISS_COUNT.
        if (moe.stream->miss_count_enabled()) {
            // Diagnostic: on a prefill layer the Device count and the host count are the same
            // quantity only if both looked at the same mask. Compare the mask the kernel will read
            // with the host's copy, once.
            static bool mask_compared = false;
            if (!mask_compared && hidden.ne[1] > 1 && std::getenv("NINFER_O1_DEBUG") != nullptr) {
                mask_compared = true;
                std::vector<std::int32_t> device_mask(mask_host.size());
                CUDA_CHECK(cudaMemcpy(device_mask.data(), moe.stream->resident_mask(),
                                      device_mask.size() * sizeof(std::int32_t),
                                      cudaMemcpyDeviceToHost));
                std::size_t host_ones = 0, dev_ones = 0, differ = 0;
                for (std::size_t i = 0; i < device_mask.size(); ++i) {
                    const bool h = mask_host[i] != 0;
                    const bool d = device_mask[i] != 0;
                    host_ones += h;
                    dev_ones += d;
                    differ += h != d;
                }
                std::fprintf(stderr, "[o1m] bank=%u host_ones=%llu dev_ones=%llu differ=%llu\n",
                             moe.stream->bank_index(),
                             static_cast<unsigned long long>(host_ones),
                             static_cast<unsigned long long>(dev_ones),
                             static_cast<unsigned long long>(differ));
                std::fflush(stderr);
            }
            moe.stream->observe_missed(moe.stream->missed_routes_total(), missing,
                                       hidden.ne[1] == 1);
            const auto& tally = moe.stream->miss_tally();
            if ((tally.compared + tally.prefill_compared) % 40 == 0) {
                std::fprintf(stderr,
                             "[o1] decode=%llu mismatch=%llu | prefill=%llu mismatch=%llu | "
                             "routes device=%llu host=%llu\n",
                             static_cast<unsigned long long>(tally.compared),
                             static_cast<unsigned long long>(tally.mismatch),
                             static_cast<unsigned long long>(tally.prefill_compared),
                             static_cast<unsigned long long>(tally.prefill_mismatch),
                             static_cast<unsigned long long>(tally.device),
                             static_cast<unsigned long long>(tally.host));
                std::fflush(stderr);
            }
        }
        // The controller reads the same nodes the panel shows, one layer at a time. It used to run
        // only under NINFER_SPLIT_TIMING, which made every actuator conditional on a debug switch;
        // it now runs every layer, and only the debug printing below stays behind the switch -
        // a policy that only exists while someone is watching is not a policy.
        {
            auto& control = policy_controller();
            // Guarded by the value, not by a layer counter: `control.layers` is only advanced on this
            // path (the split form is a different entry), so keying the probe on it would probe every
            // layer of a split run and never re-probe a fused one. A probed link is a fact until the
            // process changes it, and `probe_link` already returns without setting it on failure - so
            // "not probed yet" is exactly `link_gbps == 0`.
            if (!(control.link_gbps > 0.0)) {
                control.probe_link(static_cast<std::uint64_t>(2U << 20));
            }
            control.observe_fetch(fetch_ms * 1000.0);
            // `missing` here is the empty half of the mask, which the placement itself decided, so it
            // is always zero on a covered step. The controller needs what actually moved.
            const auto moved = moe.stream->last_cost().uploaded;
            control.observe_upload(moe.stream->last_cost().upload_ms * 1000.0, moved);
            control.observe_misses(moved);
            // P2 (cpu in-place path): the expert copy-vs-CPU-half decision point, fed by the
            // same measured upload the panel prints.
            // Decision 2, layer form: the copy-versus-half choice priced the way a layer pays it -
            // the transfer per miss plus the route read-back a clean layer would have skipped. The
            // per-expert form that used to sit here compared 42 us against 45 us and could never see
            // that crossing; the layer form puts it at the p99 of the miss histogram.
            //
            // The actuator sits in ensure_split, BEFORE the copy, because the question only has two
            // possible answers if it is asked before the bytes move. So this is now the shadow of a
            // decision the stream may already have taken: when it acted, the misses are on the CPU
            // mask and the ledger's own note came from there - counting this one too would be the
            // same layer twice.
            if (moved > 0 && !moe.stream->layer_leg_acted()) {
                CpuLayerLegQuery leg;
                leg.misses  = static_cast<int>(moved);
                leg.copy_us = control.signals.upload_us_per_expert;
                leg.cpu_us  = cpu_route_us_estimate();
                cpu_path_ledger().note_layer_leg(decide_cpu_layer_leg(leg), leg.misses);
            }
            // Layer cost, for the actuator guardrail: a change that costs >3% gets reverted.
            control.observe_layer(moe.stream->last_cost().route_ms +
                                      moe.stream->last_cost().layout_ms +
                                      moe.stream->last_cost().upload_ms,
                                  timeline().last_gpu, timeline().last_wall);
            // GH1 has a source now: the same counters the [gh1] panel prints. Prefetch usefulness
            // still has none (the queue has no consumer), so it stays "not measured".
            const auto rates = moe.stream->gh1_rates();
            control.observe_coverage(rates.static_pct, rates.no_miss_pct, rates.capturable_pct,
                                     rates.capt_free_pct, rates.capt_ready_pct);
            // O1's expected hit rate: how often a covered layer follows a covered one. Printed with
            // the rest so the speculative design is judged by a number before it is built.
            static std::uint64_t pred_reports = 0;
            if (layer_timing && ++pred_reports % 40 == 0) {
                std::fprintf(stderr, "[pred] covered-after-covered=%.1f%% trials=%llu\n",
                             100.0 * moe.stream->covered_predictor_rate(),
                             static_cast<unsigned long long>(pred_reports));
                std::fflush(stderr);
            }
            // Warm-tier sides: what a cold read costs (measured in upload_one) and how often the
            // pinned copy answers instead. The mirror decision is the ratio between them.
            {
                const auto sources = moe.stream->upload_source_stats();
                if (sources.file_experts > 0) {
                    const double cold = sources.read_us / static_cast<double>(sources.file_experts);
                    control.signals.cold_read_us_per_expert +=
                        (cold - control.signals.cold_read_us_per_expert) / 16.0;
                }
                const auto total = sources.arena_experts + sources.file_experts;
                static std::uint64_t last_probes = 0;
                static std::uint64_t last_file   = 0;
                // Q55: the line used to be gated on `arena_probes` alone, so a run with the warm
                // mirror off (the default) never printed it even while every fill was a cold read -
                // exactly the number the cold-read decision needs. A cold read is a change in
                // `file_experts`, so either side moving is a reason to print.
                if (layer_timing &&
                    (sources.arena_probes != last_probes || sources.file_experts != last_file)) {
                    std::fprintf(stderr, "[warm] probes=%llu file_experts=%llu read_us=%.0f\n",
                                 static_cast<unsigned long long>(sources.arena_probes),
                                 static_cast<unsigned long long>(sources.file_experts),
                                 sources.read_us);
                    std::fflush(stderr);
                    last_probes = sources.arena_probes;
                    last_file   = sources.file_experts;
                }
                if (total > 0) {
                    const double ratio =
                        static_cast<double>(sources.arena_experts) / static_cast<double>(total);
                    control.signals.mirror_hit_ratio += (ratio - control.signals.mirror_hit_ratio) / 16.0;
                }
            }
            // The guardrail's input: every actuator is judged by throughput, and until now nothing fed
            // it (`tps=0.0` in every [ctl] line), which made "revert if the next window is 3% slower"
            // unreachable. Timed here from the layer interval, not from the request loop, so it works
            // without NINFER_SPLIT_TIMING and covers prefill as well as decode.
            {
                static std::chrono::steady_clock::time_point last_tick{};
                static double ewma_layer_ms = 0.0;
                const auto tick             = std::chrono::steady_clock::now();
                if (last_tick.time_since_epoch().count() != 0) {
                    const double ms =
                        std::chrono::duration<double, std::milli>(tick - last_tick).count();
                    if (ms > 0.0) {
                        ewma_layer_ms = ewma_layer_ms == 0.0 ? ms : ewma_layer_ms + (ms - ewma_layer_ms) / 16.0;
                        // Forty layers make one token on this model; the estimate is the decoder's own
                        // clock, not a wall-clock figure taken from outside.
                        control.observe_decode(1000.0 / (ewma_layer_ms * 40.0));
                    }
                }
                last_tick = tick;
            }
            // The read-ahead's side of the same controller (Q70). The queue measures; this decides,
            // and the decision is pushed back down after step(), so there is exactly one place that
            // says whether the read-ahead runs. Usefulness is asked-for bytes against used bytes.
            {
                auto& queue = ExpertPrefetchQueue::instance();
                const auto pf = queue.stats();
                if (pf.queue.bytes_requested > 0) {
                    control.signals.prefetch_usefulness = pf.queue.usefulness();
                }
            }
            // `wired` is "there is a queue to control": without NINFER_PREFETCH no residency attaches
            // and the actuator stays in shadow, which keeps [ctl] honest about what is real.
            const bool pf_attached = ExpertPrefetchQueue::instance().users() > 0;
            // v8 12.2, phase two: the queue's gate becomes a bus executor. The model code runs on
            // the engine worker thread - the same thread-local bus the worker attached its
            // concurrency executor to - so registering here is race-free by the same argument.
            // The initial value is what the mechanism holds (retain() gates NINFER_PREFETCH=0
            // off before the first layer ever runs), so attaching cannot itself flip anything.
            if (pf_attached && !param_bus().has_applier("prefetch_on")) {
                param_bus().attach_applier(
                    "prefetch_on", ExpertPrefetchQueue::instance().gate_open() ? 1.0 : 0.0, 0.0,
                    1.0, [](double value) {
                        // The accepted executor: one decision, every worker - set_enabled
                        // already fans the gate out across the queue's workers.
                        ExpertPrefetchQueue::instance().set_enabled(value > 0.5);
                        return true;
                    });
            }
            const bool pf_wired = param_bus().has_applier("prefetch_on");
            // v8 9.2 row 3: with the freeze mechanism armed (rule or mode) the stream owns the real
            // freeze - 32 clean layers, keep only if static rose or tps held - so the controller
            // mirrors that state and marks the actuator live instead of shadow-deciding for it.
            const bool freeze_armed = moe.stream->freeze_armed();
            control.observe_freeze_state(moe.stream->frozen());
            // v8 12.2/12.4: the bus ticks before the step, so a change made at layer N is
            // re-settable at the earliest at N+32 - one decision window between writes of the
            // same parameter. The concurrency actuator is live exactly when the engine worker has
            // attached its executor to the bus.
            param_bus().tick();
            control.step(false, pf_wired, false, freeze_armed,
                         param_bus().has_applier("concurrency"));
            // The read-ahead's on/off is applied by the bus executor attached above; the direct
            // call the first phase used is gone, so the queue's gate has exactly one writer.
            // Printing stays behind the timing switch (4096 lines per 1024 tokens otherwise); the
            // decision above does not.
            if (layer_timing) {
                control.report();
                param_bus().report();
            }
        }
        if (all_resident) {
            // Same call as the fully resident tail: empty subset, BF16 accumulation into the
            // residual. Bit-identical by construction, which is what the PPL gate checks.
            //
            // port (sm_89): O1's skip path runs this same layer with the mask on - it has no ids on
            // the host, so it can only run "everything the mask keeps" into the residual. That is a
            // third shape ({MaskOnes, AddResidual}) next to the two the gate already covers, so
            // NINFER_O1_SKIP_ARITH forces it here and lets the gate and the token dump say whether
            // it is the same number.
            const bool masked_shape = std::getenv("NINFER_O1_SKIP_ARITH") != nullptr;
            try {
                MemoryArena arena(MemorySpan{scratch.data, scratch.bytes, execution.device()});
                Tensor masked_mask(const_cast<void*>(moe.stream->resident_mask()), execution.device(),
                                   DType::I32,
                                   {static_cast<std::int32_t>(mask_host.size())});
                const auto all_resident_run = [&] {
                    // Probe: is the tail reading scratch it assumes is zeroed? The fast path has a
                    // different history in the arena, so stale bytes would show up as a different
                    // result with identical inputs.
                    if (std::getenv("NINFER_ZERO_SCRATCH") != nullptr) {
                        (void)cudaMemsetAsync(scratch.data, 0, scratch.bytes, execution.stream);
                    }
                    ops::routed_swiglu(
                        hidden, routed, moe.stream->experts(), routes,
                        masked_shape
                            ? ops::ExpertSubset{ops::ExpertSubsetKind::MaskOnes, masked_mask}
                            : ops::ExpertSubset{},
                        ops::ScaledSwiGLUTerm{moe.fused_shared(), shared_coefficients},
                        ops::MoeEpilogue::AddResidual, residual, arena, execution);
                };
                // The freeze route lands HERE, not on the split path: every route has an address
                // (pool or host), so the layer takes the all-resident tail. The per-bank graph had
                // only ever covered the split branch, which is why a fully frozen run reported
                // enabled=1 and no captures. The key is the same idea - the buffers a replay reads -
                // and the mask contents are deliberately excluded: ensure() rewrites them through a
                // fixed device pointer every layer.
                auto& graphs = LayerGraphs::instance();
                if (graphs.enabled() && !window_capture()) {
                    std::uint64_t key = 1469598103934665603ULL;
                    const auto mix    = [&key](std::uint64_t value) {
                        key ^= value;
                        key *= 1099511628211ULL;
                    };
                    mix(reinterpret_cast<std::uintptr_t>(hidden.data));
                    mix(reinterpret_cast<std::uintptr_t>(residual.data));
                    mix(reinterpret_cast<std::uintptr_t>(moe.stream->resident_mask()));
                    mix(reinterpret_cast<std::uintptr_t>(shared_coefficients.data));
                    mix(masked_shape ? 1U : 0U);
                    if (std::getenv("NINFER_LAYER_GRAPH_DEBUG") != nullptr &&
                        moe.stream->bank_index() == 0) {
                        static std::uint32_t shown = 0;
                        if (shown++ < 24) {
                            std::fprintf(stderr,
                                         "[ar-key] bank=0 h=%p res=%p mask=%p sh=%p key=%016llx\n",
                                         static_cast<const void*>(hidden.data),
                                         static_cast<const void*>(residual.data),
                                         moe.stream->resident_mask(),
                                         static_cast<const void*>(shared_coefficients.data),
                                         static_cast<unsigned long long>(key));
                            std::fflush(stderr);
                        }
                    }
                    graphs.run(moe.stream->bank_index(), key, execution.stream, all_resident_run);
                    if (std::getenv("NINFER_LAYER_GRAPH_REPORT") != nullptr) {
                        static std::uint64_t calls = 0;
                        if (++calls % 40 == 0) { graphs.report(); }
                    }
                } else {
                    timeline_gpu_begin(execution.stream);
                    all_resident_run();
                    timeline_gpu_end(execution.stream);
                }
                // Probe: the fast path removes the per-layer D2H barrier, so the host can run ahead
                // of the Device. A sync after the launch says whether that run-ahead is what changes
                // the result (it would mean a buffer reused before its reader finished).
                if (std::getenv("NINFER_STATIC_FAST_TAIL_SYNC") != nullptr) {
                    (void)cudaStreamSynchronize(execution.stream);
                }
                // Layer-level localisation: hash this layer's output for bank 0. Comparing two runs
                // line by line names the first layer whose arithmetic differs, which is the only
                // thing that can distinguish "wrong table" from "wrong input" from "wrong shape".
                if (std::getenv("NINFER_LAYER_OUT_PROBE") != nullptr &&
                    moe.stream->bank_index() == 0) {
                    static std::uint32_t shown = 0;
                    if (shown < 400) {
                        const auto bytes = static_cast<std::size_t>(residual.ne[0]) *
                                           static_cast<std::size_t>(residual.ne[1]) * 2U;
                        std::vector<std::uint8_t> host(bytes);
                        if (core::try_copy_bytes(host.data(), residual.data, bytes,
                                                 core::TransferDirection::DeviceToHost,
                                                 execution.stream)) {
                            (void)cudaStreamSynchronize(execution.stream);
                            std::uint64_t h = 1469598103934665603ULL;
                            for (const auto byte : host) {
                                h ^= byte;
                                h *= 1099511628211ULL;
                            }
                            std::fprintf(stderr, "[out] n=%u bank=0 hash=%016llx cols=%d\n", shown,
                                         static_cast<unsigned long long>(h), residual.ne[0]);
                            std::fflush(stderr);
                        } else {
                            (void)cudaGetLastError();
                        }
                        ++shown;
                    }
                }
            } catch (const std::exception& error) {
                throw std::invalid_argument(std::string("expert stream run: ") + error.what());
            }
            if (std::getenv("NINFER_SPLIT_TIMING") != nullptr) {
                static std::uint64_t fast = 0;
                if (++fast % 40 == 0) {
                    std::fprintf(stderr, "[split] all-resident fast path x%llu\n",
                                 static_cast<unsigned long long>(fast));
                    std::fflush(stderr);
                }
            }
            // The covered-layer fast path finishes here too, and it is the one most layers take: a
            // prediction hook only on the split branch would run on the minority of layers.
            if (predict_next != nullptr) { predict_next_layer(residual, *predict_next, workspace, execution, moe.stream.get()); }
            return;
        }
        auto mixed_f32 = workspace.alloc(DType::FP32, {hidden.ne[0], columns});
        MemoryArena mixed_arena(MemorySpan{scratch.data, scratch.bytes, execution.device()});
        const auto mask_size = static_cast<std::int32_t>(mask_host.size());
        Tensor device_mask(const_cast<void*>(moe.stream->resident_mask()), execution.device(),
                           DType::I32, {mask_size});
        const auto moe_run = [&] {
            // A capture cannot record an event, so the Device clock is only taken when the graph is
            // off. With it on the panel would be wrong rather than missing, which is worse.
            const bool timed = layer_timing && !LayerGraphs::instance().enabled();
            if (timed) { timeline_gpu_begin(execution.stream); }
            // The step gate counts into one word for the whole model, which is what a replay reads at
            // the sampling boundary; the per-bank counter exists to validate that count layer by
            // layer. Whichever is on gets the pointer, so no kernel ever counts into a word nobody
            // reads.
            std::uint32_t* const miss_target =
                step_miss_device() != nullptr ? step_miss_device() : moe.stream->missed_routes_device();
            ops::routed_swiglu(hidden, routed, moe.stream->experts(), routes,
                               ops::ExpertSubset{ops::ExpertSubsetKind::MaskOnes, device_mask},
                               ops::ScaledSwiGLUTerm{moe.fused_shared(), shared_coefficients},
                               ops::MoeEpilogue::Write, mixed_f32, mixed_arena, execution,
                               miss_target);
            if (timed) { timeline_gpu_end(execution.stream); }
        };
        const auto dev_begin = std::chrono::steady_clock::now();
        auto& graphs = LayerGraphs::instance();
        // A capture records the work; it cannot run a host fetch, and the split path's fetch waits
        // on cudaStreamSynchronize (the branch above this one, `ffn.cpp:372`), which a capture
        // forbids. Only a bank that holds its whole layer is capturable. Measured on the Qwen4Exp
        // artifact: 48 banks, windows=0, `NINFER_LAYER_GRAPH` on by default, and the first scored
        // window died with cudaErrorStreamCaptureUnsupported.
        if (graphs.enabled() && moe.stream->fully_resident() && !window_capture()) {
            // What the capture baked in is the argument list, so the key is the set of buffer
            // addresses the kernels read and write. A moved buffer changes an argument the capture
            // recorded and the graph has to be rebuilt.
            //
            // port (sm_89): the mask bytes are deliberately NOT part of the key. The kernels read
            // the resident mask through one fixed device pointer that `ensure` rewrites every
            // layer, so a capture stays valid whatever the mask holds; the contents are not an
            // argument, only the pointer is. Mixing in all 256 bits is what made the key change on
            // every layer and sent the graph down its rebuild branch every time - measured
            // captures=40 replays=0, i.e. the graph never ran from a cached instantiation at all,
            // which is why it was slower than plain launches instead of faster.
            std::uint64_t key = 1469598103934665603ULL;
            const auto mix    = [&key](std::uint64_t value) {
                key ^= value;
                key *= 1099511628211ULL;
            };
            mix(reinterpret_cast<std::uintptr_t>(hidden.data));
            mix(reinterpret_cast<std::uintptr_t>(residual.data));
            mix(reinterpret_cast<std::uintptr_t>(mixed_f32.data));
            mix(reinterpret_cast<std::uintptr_t>(routes.ids.data));
            mix(reinterpret_cast<std::uintptr_t>(routes.coefficients.data));
            mix(reinterpret_cast<std::uintptr_t>(moe.stream->resident_mask()));
            mix(reinterpret_cast<std::uintptr_t>(shared_coefficients.data));
            if (std::getenv("NINFER_LAYER_GRAPH_DEBUG") != nullptr) {
                static std::size_t shown = 0;
                if (shown++ < 160) {
                    std::fprintf(stderr,
                                 "[graph-key] bank=%u cols=%d key=%016llx h=%p res=%p mix=%p ids=%p "
                                 "coef=%p sh=%p\n",
                                 moe.stream->bank_index(), columns, (unsigned long long)key,
                                 static_cast<const void*>(hidden.data),
                                 static_cast<const void*>(residual.data),
                                 static_cast<const void*>(mixed_f32.data),
                                 static_cast<const void*>(routes.ids.data),
                                 static_cast<const void*>(routes.coefficients.data),
                                 static_cast<const void*>(shared_coefficients.data));
                }
            }
            graphs.run(moe.stream->bank_index(), key, execution.stream, moe_run);
            if (std::getenv("NINFER_LAYER_GRAPH_REPORT") != nullptr) {
                static std::uint64_t calls = 0;
                if (++calls % 40 == 0) { graphs.report(); }
            }
        } else {
            moe_run();
        }
        const auto dev_end = std::chrono::steady_clock::now();
        Tensor host_mask(const_cast<std::int32_t*>(mask_host.data()), Device::cpu(), DType::I32,
                         {mask_size});
        host_routed_ffn(fetch, moe,
                        ops::ExpertSubset{ops::ExpertSubsetKind::MaskZeros, host_mask}, mixed_f32,
                        residual, execution, host_term_device);
        // The residual for this layer is final: score the next layer's router on it and hand it over.
        if (predict_next != nullptr) { predict_next_layer(residual, *predict_next, workspace, execution, moe.stream.get()); }
        if (std::getenv("NINFER_SPLIT_TIMING") != nullptr) {
            // Where the split path's per-layer time actually goes. Without this the 4x gap against
            // full residency could only be guessed at: the expert bookkeeping measures ~0.01 ms, so
            // the cost has to be in the device subset run or the host merge - and which one decides
            // what to remove.
            static double dev_ms = 0.0;
            static double host_ms = 0.0;
            static std::uint64_t layers = 0;
            const auto host_end = std::chrono::steady_clock::now();
            dev_ms += std::chrono::duration<double, std::milli>(dev_end - dev_begin).count();
            host_ms += std::chrono::duration<double, std::milli>(host_end - dev_end).count();
            if (++layers % 40 == 0) {
                std::fprintf(stderr, "[split] layer dev=%.3fms host=%.3fms\n", dev_ms / 40.0,
                             host_ms / 40.0);
                std::fflush(stderr);
                dev_ms = 0.0;
                host_ms = 0.0;
            }
        }
        return;
    }
    try {
        // streamed bank reproduces for this artifact.
        MemoryArena arena(MemorySpan{scratch.data, scratch.bytes, execution.device()});
        // port (sm_89): routed and shared run in one combined plan - measured closest to the
        // resident path (7.094349 vs 7.096182 for two additive passes).
        ops::routed_swiglu(hidden, routed, moe.stream->experts(), routes, {},
                           ops::ScaledSwiGLUTerm{moe.fused_shared(), shared_coefficients},
                           ops::MoeEpilogue::AddResidual, residual, arena, execution);
        // Same hand-over on the streamed path: the residual is final here too.
        if (predict_next != nullptr) { predict_next_layer(residual, *predict_next, workspace, execution, moe.stream.get()); }
    } catch (const std::exception& error) {
        throw std::invalid_argument(std::string("expert stream run: ") + error.what());
    }
    if (std::getenv("NINFER_HOST_DEBUG")) {
        std::uint16_t host_hidden[4] = {};
        CUDA_CHECK(cudaMemcpy(host_hidden, hidden.data, sizeof(host_hidden),
                              cudaMemcpyDeviceToHost));
        std::fprintf(stderr, "[hidden] bank=%u x0..3=%.6f %.6f %.6f %.6f\n",
                     moe.stream->bank_index(),
                     __bfloat162float(__ushort_as_bfloat16(host_hidden[0])),
                     __bfloat162float(__ushort_as_bfloat16(host_hidden[1])),
                     __bfloat162float(__ushort_as_bfloat16(host_hidden[2])),
                     __bfloat162float(__ushort_as_bfloat16(host_hidden[3])));
        const auto count = static_cast<std::size_t>(hidden.ne[0]) * hidden.ne[1];
        std::vector<std::uint16_t> all(count);
        CUDA_CHECK(cudaMemcpy(all.data(), residual.data, count * sizeof(std::uint16_t),
                              cudaMemcpyDeviceToHost));
        double sum = 0.0, square = 0.0;
        for (const auto word : all) {
            const double value = __bfloat162float(__ushort_as_bfloat16(word));
            sum += value;
            square += value * value;
        }
        std::fprintf(stderr, "[residual] bank=%u r0..3=%.6f %.6f %.6f %.6f sum=%.9f sq=%.9f\n",
                     moe.stream->bank_index(),
                     __bfloat162float(__ushort_as_bfloat16(all[0])),
                     __bfloat162float(__ushort_as_bfloat16(all[1])),
                     __bfloat162float(__ushort_as_bfloat16(all[2])),
                     __bfloat162float(__ushort_as_bfloat16(all[3])), sum, square);
    }
}

} // namespace

// port (sm_89), resize safety (ffn.h has the contract): the engine's resize path calls this
// after a successful ExpertCache::resize. Deliberately OUTSIDE the anonymous namespaces above:
// inside one it would have internal linkage and the engine would not link (found the hard way).
void discard_layer_graph_captures() noexcept { LayerGraphs::instance().discard_all(); }

void graph_pool_admit_check(cudaStream_t stream) {
    if (!graph_feature_enabled("NINFER_POOL_ADMIT") ||
        std::getenv("NINFER_POOL_ADMIT_CHECK") == nullptr) {
        return;
    }
    CpuDoorbellRuntime::instance().admit_check(stream);
}

// ---- task-57 P2: device-only verify placement (host half) --------------------------------
bool spec_verify_device_columns_covered(const Parameters& parameters, std::int32_t columns) {
    if (columns <= 0) { return false; }
    // task-57 P2g (opt-in, NOT default): the worst-case bound assumes a rectangle's distinct union
    // equals its route-value count. Measured per-bank verify unions are far lower (k12, 104 values:
    // max 82 / p95 56; k6, 56 values: max 53 / p95 39), so a caller that has measured a geometry may
    // allow capture with a capped need. This only admits a captured profile; it does not make an
    // over-capacity round safe (an admit kernel would still drop a route it cannot seat) -- there is
    // no device drop check / round rollback yet. Default 0 keeps the worst-case refusal.
    static const std::uint32_t union_bound = [] {
        const char* v = std::getenv("NINFER_SPEC_VERIFY_UNION_BOUND");
        if (v == nullptr || *v == '\0') { return std::uint32_t{0}; }
        const long n = std::strtol(v, nullptr, 10);
        return n > 0 ? static_cast<std::uint32_t>(n) : std::uint32_t{0};
    }();
    const auto covered = [&](const RoutedMoeParameters& moe) {
        if (!moe.stream || !moe.stream->split_banks()) { return true; }
        // The admission kernel keeps the wanted set within the per-run seat capacity and replaces
        // non-routed tail members; it can cover the rectangle only when the worst-case distinct
        // route count (values, capped by the expert count) fits that capacity.
        const auto values = static_cast<std::uint64_t>(moe.profile.routed.top_k) *
                            static_cast<std::uint64_t>(columns);
        std::uint32_t need = static_cast<std::uint32_t>(
            std::min<std::uint64_t>(values, static_cast<std::uint64_t>(moe.stream->count())));
        if (union_bound != 0) {
            need = std::min(need, std::min(union_bound, moe.stream->count()));
        }
        for (const auto role : {ExpertMatrixRole::Gate, ExpertMatrixRole::Up,
                                ExpertMatrixRole::Down}) {
            if (moe.stream->split_resident_capacity(role) < need) { return false; }
        }
        return true;
    };
    for (const auto& layer : parameters.text.layers) {
        if (const auto* moe = std::get_if<RoutedMoeParameters>(&layer.ffn)) {
            if (!covered(*moe)) { return false; }
        }
    }
    if (parameters.mtp.has_value()) {
        if (const auto* moe = std::get_if<RoutedMoeParameters>(&parameters.mtp->ffn)) {
            if (!covered(*moe)) { return false; }
        }
    }
    return true;
}

bool spec_verify_device_prepare(const Parameters& parameters, cudaStream_t stream) {
    if (!spec_verify_device_env_ready()) { return false; }
    struct Entry {
        ExpertStream* stream;
        std::int32_t top_k;
    };
    std::vector<Entry> streams;
    const auto add = [&](const RoutedMoeParameters& moe) {
        if (!moe.stream || !moe.stream->split_banks()) { return; }
        for (const auto& entry : streams) {
            if (entry.stream == moe.stream.get()) { return; }
        }
        streams.push_back(Entry{moe.stream.get(), moe.profile.routed.top_k});
    };
    for (const auto& layer : parameters.text.layers) {
        if (const auto* moe = std::get_if<RoutedMoeParameters>(&layer.ffn)) { add(*moe); }
    }
    if (parameters.mtp.has_value()) {
        if (const auto* moe = std::get_if<RoutedMoeParameters>(&parameters.mtp->ffn)) {
            add(*moe);
        }
    }
    if (streams.empty()) { return true; }
    static const bool prepare_timing = std::getenv("NINFER_POOL_UPLOAD_TIMING") != nullptr;
    const auto prepare_t0 = std::chrono::steady_clock::now();
    // The device seat kernels move the pool's slots without ensure_split; bring the cached static
    // sets back in line with what the seats really hold before an ensure() may reuse them.
    for (const auto& entry : streams) { entry.stream->resync_split_set_from_seats(); }
    const auto prepare_t_resync1 = std::chrono::steady_clock::now();
    // 1. Arm the permanent pool partition (text layers: host_leg_decode(1) takes the pivot) and the
    //    fused MTP draft block's planned static set (planned_tier, from the installed seat plan).
    static const std::int32_t zero_routes[32] = {};
    bool host_leg_armed = false;
    for (const auto& entry : streams) {
        auto* s = entry.stream;
        if (s->host_leg_decode(1)) {
            // The first ensure() validates the permanent partition for every registered stream;
            // repeating it for all 40 streams is O(streams^2) per round (measured ~2 ms/round).
            // The remaining streams only need the cheap view rebase.
            if (!host_leg_armed) {
                if (!s->ensure(nullptr, entry.top_k, 1, stream)) { return false; }
                host_leg_armed = true;
            } else {
                s->rebase_host_leg_partition();
            }
        } else if (s->draft_block()) {
            // The draft block is not part of the permanent host-leg partition. A synthetic host
            // route list lets the planned_tier branch build its static set without a device read.
            if (!s->ensure(nullptr, entry.top_k, 1, stream, zero_routes)) { return false; }
        } else {
            return false;
        }
    }
    const auto prepare_t_ensure = std::chrono::steady_clock::now();
    // 2. Re-derive the static sets from the seats the pool holds now and seed the device
    //    admission/seat mirror (per run, incl. the MTP draft banks 120-122) from that exact state.
    for (const auto& entry : streams) { entry.stream->resync_split_set_from_seats(); }
    const auto prepare_t_resync2 = std::chrono::steady_clock::now();
    {
        static const bool spec_prepare_debug = std::getenv("NINFER_SEAT_DEBUG") != nullptr;
        if (spec_prepare_debug) {
            static std::uint64_t prepare_seq = 0;
            ++prepare_seq;
            for (const auto& entry : streams) {
                const std::uint32_t bank =
                    entry.stream->split_bank(ExpertMatrixRole::Gate);
                if (bank != 0 && bank != 120) { continue; }
                std::fprintf(stderr,
                             "[spec-prepare] n=%llu bank=%u bias=%llu stride=%llu cap=%u "
                             "set=%zu role_bias=%llu/%llu/%llu\n",
                             static_cast<unsigned long long>(prepare_seq), bank,
                             static_cast<unsigned long long>(
                                 entry.stream->split_slot_bias(ExpertMatrixRole::Gate)),
                             static_cast<unsigned long long>(
                                 entry.stream->split_slot_stride(ExpertMatrixRole::Gate)),
                             entry.stream->split_resident_capacity(ExpertMatrixRole::Gate),
                             entry.stream->split_set_host(ExpertMatrixRole::Gate).size(),
                             static_cast<unsigned long long>(
                                 entry.stream->split_slot_bias(ExpertMatrixRole::Gate)),
                             static_cast<unsigned long long>(
                                 entry.stream->split_slot_bias(ExpertMatrixRole::Up)),
                             static_cast<unsigned long long>(
                                 entry.stream->split_slot_bias(ExpertMatrixRole::Down)));
                std::fflush(stderr);
            }
        }
    }
    bool staged = false;
    for (const auto& entry : streams) {
        if (!CpuDoorbellRuntime::instance().admit_seed(
                entry.stream->split_bank(ExpertMatrixRole::Gate), *entry.stream, stream, false)) {
            // Complete the copies that earlier streams queued before falling back to eager.
            if (staged) { (void)cudaStreamSynchronize(stream); }
            return false;
        }
        staged = true;
    }
    const auto prepare_t_seed = std::chrono::steady_clock::now();
    if (staged && cudaStreamSynchronize(stream) != cudaSuccess) {
        return false;
    }
    if (prepare_timing) {
        const auto prepare_t_done = std::chrono::steady_clock::now();
        const auto prepare_ms = [](auto a, auto b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        static std::uint64_t prepare_calls = 0;
        std::fprintf(stderr,
                     "[poolupload-prepare] call=%llu streams=%zu per-round ms=%.3f "
                     "(resync1 %.3f ensure %.3f resync2 %.3f seed %.3f sync %.3f)\n",
                     static_cast<unsigned long long>(++prepare_calls), streams.size(),
                     prepare_ms(prepare_t0, prepare_t_done),
                     prepare_ms(prepare_t0, prepare_t_resync1),
                     prepare_ms(prepare_t_resync1, prepare_t_ensure),
                     prepare_ms(prepare_t_ensure, prepare_t_resync2),
                     prepare_ms(prepare_t_resync2, prepare_t_seed),
                     prepare_ms(prepare_t_seed, prepare_t_done));
        std::fflush(stderr);
    }
    return true;
}

std::size_t ffn_workspace_bytes(const FfnParameters& parameters, std::int32_t first,
                                std::int32_t last, bool mtp) {
    if (first <= 0 || last < first) { throw std::invalid_argument("FFN: invalid column interval"); }
    if (const auto* moe = std::get_if<ops::SparseMoeWeights>(&parameters)) {
        return ops::sparse_moe_workspace_capacity_bytes(moe->routed_gate_up.qtype,
                                                        moe->routed_down.qtype, first, last);
    }
    if (const auto* moe = std::get_if<RoutedMoeParameters>(&parameters)) {
        if (moe->split) {
            // port (sm_89): three expert banks and the shared expert as its own projection pair.
            return split_moe_workspace_bytes(*moe, first, last);
        }
        if (moe->stream) {

            // port (sm_89): the host fallback keeps the shared term in FP32 so that a layer
            // rounds the residual once, exactly like the device epilogue.
            const auto shared_f32 = static_cast<std::size_t>(moe->profile.routed.ffn.hidden) *
                                    static_cast<std::size_t>(last) * sizeof(float);
            // streamed_ffn() also allocates the read-back pack and the CPU merge term straight from
            // the arena, and this formula used to leave both out. Measured consequence: the plan
            // reported 72,097,792 for a 1024-column chunk while a 921-column prefill already needed
            // 72,195,840, so anything above ~900 columns died in layer 0 with std::bad_alloc. The
            // merge term alone is hidden x columns x 4 -- 8.4 MB at 1024 -- which is the size of the
            // gap that was measured.
            const std::size_t handoff_x =
                static_cast<std::size_t>(moe->profile.routed.ffn.hidden) *
                static_cast<std::size_t>(last);
            const std::size_t handoff_ids =
                static_cast<std::size_t>(moe->profile.routed.top_k) *
                static_cast<std::size_t>(last);
            const std::size_t pack = ops::moe_pack_host_fetch_bytes(
                handoff_x * 2, handoff_x * 2, handoff_ids * 4, handoff_ids * 4);
            const std::size_t host_term = handoff_x * sizeof(float);
            return stream_route_tensor_bytes(*moe, last) + shared_f32 +
                   std::max(stream_route_bytes(*moe, first, last),
                            stream_expert_bytes(*moe, first, last)) +
                   pack + host_term;
        }
        return ops::topk_softmax_swiglu_moe_workspace_capacity_bytes(
            moe->profile, ops::MoeEpilogue::AddResidual, first, last);
    }
    const auto& p    = std::get<DenseParameters>(parameters);
    const auto& gu   = p.gate_up.weight;
    const auto& down = p.down.weight;
    WorkspaceLayoutBuilder layout;
    if (mtp) {
        (void)layout.alloc(DType::BF16, {gu.n, last});
        {
            auto scope = layout.scope();
            (void)layout.alloc_bytes(ops::linear_workspace_capacity_bytes(
                gu.qtype, gu.n, gu.k, p.gate_up.policy, first, last));
        }
        (void)layout.alloc(DType::BF16, {gu.n / 2, last});
        (void)layout.alloc(DType::BF16, {down.n, last});
        (void)layout.alloc_bytes(ops::linear_workspace_capacity_bytes(down.qtype, down.n, down.k,
                                                                      p.down.policy, first, last));
    } else {
        (void)layout.alloc(DType::BF16, {gu.n / 2, last});
        {
            auto scope = layout.scope();
            (void)layout.alloc_bytes(std::max(ops::linear_swiglu_workspace_capacity_bytes(gu.qtype, gu.n, gu.k,
                                                                   p.gate_up.policy, first, last),
                               ops::w4a8_swiglu_workspace_capacity_bytes(gu.n, gu.k, first, last)));
        }
        {
            auto scope = layout.scope();
            (void)layout.alloc_bytes(std::max(ops::linear_add_workspace_capacity_bytes(down.qtype, down.n, down.k,
                                                                     p.down.policy, first, last),
                               ops::w4a8_linear_add_workspace_capacity_bytes(down.n, down.k, first,
                                                                            last)));
        }
        // Dense qwen3_5 (Qwen3.8-27B) gated_workspace MLP hooks: a hooked layer materializes the
        // unfused [gate; up] projection and the down-projection term so the up/down deltas can be
        // added before their consumers. Only priced when such an adapter is loaded (dual-coda
        // adapters have no dense MLP targets and leave the budget untouched).
        const auto& loop_la = ninfer::loop::loop_adapter();
        if (loop_la.loaded() && !loop_la.dual_coda) {
            (void)layout.alloc(DType::BF16, {gu.n, last});
            (void)layout.alloc(DType::BF16, {down.n, last});
        }
    }
    return layout.peak_bytes(1);
}

void ffn(const Tensor& hidden, const FfnParameters& parameters, Tensor& residual,
         const ops::SparseMoeHints& hints, WorkspaceArena& workspace, DeviceExecutionView execution,
         bool mtp, const Tensor* predictor_input, const RoutedMoeParameters* predict_next,
         int loop_pass, int loop_layer) {
    const auto stream  = execution.stream;
    auto scope         = workspace.scope();
    const auto columns = hidden.ne[1];
    if (const auto* moe = std::get_if<ops::SparseMoeWeights>(&parameters)) {
        const auto storage =
            workspace.alloc_bytes(ffn_workspace_bytes(parameters, columns, columns));
        WorkspaceArena scratch(storage);
        ops::sparse_moe(hidden, *moe, ops::SparseMoeEpilogue::AddResidual, residual, hints, scratch,
                        execution);
        return;
    }
    if (const auto* moe = std::get_if<RoutedMoeParameters>(&parameters)) {
        // [probe] W4A8 quantises the routed A operand to int8 per token. Round-trip the MoE input
        // through that scale so the perplexity cost can be measured before any kernel changes.
        ops::act_quant_a8_roundtrip_bf16(hidden.data, hidden.ne[0], columns, stream);
        // port (sm_89): the gate/up/down form first. It carries `stream` too when the banks are not
        // resident, but its layer is not the fused one streamed_ffn() runs: three pool runs, a
        // separate routing call and the shared expert as its own projection pair.
        if (std::getenv("NINFER_ROUTE_ADAPTIVE_DEBUG") != nullptr && columns <= 8) {
            static std::atomic<int> dispatch_logs{0};
            if (dispatch_logs.fetch_add(1) < 16) {
                std::fprintf(stderr, "[ffn-dispatch] split=%d stream=%d columns=%d bank=%u\n",
                             moe->split ? 1 : 0, moe->stream ? 1 : 0, columns,
                             moe->stream ? moe->stream->bank_index() : 0U);
                std::fflush(stderr);
            }
        }
        if (moe->split) {
            if (mtp) {
                // task-57 P0: the draft block's routed FFN stays on the split path. See
                // layer_capture.h (mtp_draft_block): the host-leg partition fails for its extra
                // banks at the first MTP round.
                ::MtpDraftBlockScope draft_block_scope;
                split_moe_ffn(hidden, *moe, residual, workspace, execution, predict_next,
                              loop_pass, loop_layer);
            } else {
                split_moe_ffn(hidden, *moe, residual, workspace, execution, predict_next,
                              loop_pass, loop_layer);
            }
            return;
        }
        if (moe->stream) {
            streamed_ffn(hidden, *moe, residual, workspace, execution, predictor_input, predict_next);
            return;
        }
        const auto storage =
            workspace.alloc_bytes(ffn_workspace_bytes(parameters, columns, columns));
        MemoryArena scratch(MemorySpan{storage.data, storage.bytes, execution.device()});
        ops::topk_softmax_swiglu_moe(hidden, moe->profile,
                                     ops::MoeWeights{moe->fused_control(), moe->routed,
                                                     moe->fused_shared()},
                                     ops::MoeEpilogue::AddResidual, residual, scratch, execution);
        return;
    }
    const auto& p    = std::get<DenseParameters>(parameters);
    const auto& gu   = p.gate_up.weight;
    const auto& down = p.down.weight;
    if (mtp) {
        Tensor gate_up = workspace.alloc(DType::BF16, {gu.n, columns});
        {
            auto call = workspace.scope();
            ops::linear(hidden, gu, gate_up, p.gate_up.policy, workspace, stream);
        }
        Tensor activation = workspace.alloc(DType::BF16, {gu.n / 2, columns});
        ops::silu_mul(gate_up.slice(0, 0, gu.n / 2), gate_up.slice(0, gu.n / 2, gu.n / 2),
                      activation, stream);
        Tensor delta = workspace.alloc(DType::BF16, {down.n, columns});
        ops::linear(activation, down, delta, p.down.policy, workspace, stream);
        ops::residual_add(delta, residual, stream);
        return;
    }
    Tensor activation = workspace.alloc(DType::BF16, {gu.n / 2, columns});
    // Dense MLP gated_workspace hooks (Qwen3.8-27B): kMlpUp reads `hidden` (the dense block's
    // normalized input) and lands on the up half [I, 2I) of the fused gate_up projection;
    // kMlpDown reads the SwiGLU activation and lands on the down-projection output.
    const auto& loop_la = ninfer::loop::loop_adapter();
    const bool loop_armed = loop_pass >= 0 && loop_layer >= 0 && loop_la.loaded() &&
                            !loop_la.dual_coda && !ninfer::loop::loop_adapter_bypass();
    const bool loop_up = loop_armed &&
                         loop_la.has_lora(loop_pass, loop_layer, ninfer::loop::LoopTarget::kMlpUp);
    const bool loop_down = loop_armed &&
                           loop_la.has_lora(loop_pass, loop_layer, ninfer::loop::LoopTarget::kMlpDown);
    if (loop_up) {
        Tensor gate_up = workspace.alloc(DType::BF16, {gu.n, columns});
        ops::linear(hidden, gu, gate_up, p.gate_up.policy, workspace, stream);
        ninfer::loop::loop_lora_add_bf16_rows_into(
            hidden.data, static_cast<int>(hidden.ne[0]), gate_up.data, static_cast<int>(gu.n),
            loop_pass, loop_layer, ninfer::loop::LoopTarget::kMlpUp, columns,
            0, static_cast<int>(gu.n / 2), static_cast<int>(gu.n / 2),
            stream);
        ops::silu_mul(gate_up.slice(0, 0, gu.n / 2), gate_up.slice(0, gu.n / 2, gu.n / 2),
                      activation, stream);
    } else {
        auto call = workspace.scope();
        if (ops::w4a8_swiglu_supported(gu, hidden.ne[1])) {
            ops::w4a8_swiglu(hidden, gu, activation, workspace, stream);
        } else {
            ops::linear_swiglu(hidden, gu, activation, p.gate_up.policy, workspace, stream);
        }
    }
    // [P1 probe] A8 round-trip on the down-projection activation
    ops::act_quant_a8_roundtrip_bf16(activation.data, activation.ne[0], activation.ne[1], stream);
    // [P1] W4A8 route for the down projection when enabled (NINFER_W4A8)
    if (loop_down) {
        Tensor delta = workspace.alloc(DType::BF16, {down.n, columns});
        ops::linear(activation, down, delta, p.down.policy, workspace, stream);
        ninfer::loop::loop_lora_add_bf16(activation.data, static_cast<int>(gu.n / 2), delta.data,
                                         static_cast<int>(down.n), loop_pass, loop_layer,
                                         ninfer::loop::LoopTarget::kMlpDown, columns, stream);
        ops::residual_add(delta, residual, stream);
        return;
    }
    if (ops::w4a8_supported(down, activation.ne[1])) {
        ops::w4a8_linear_add(activation, down, residual, workspace, stream);
        return;
    }
    ops::linear_add(activation, down, residual, p.down.policy, workspace, stream);
}

// port (sm_89): Q68b probe plumbing. The switch is read once; the buffer is allocated on first use
// and only when the probe is on, so a normal run pays a single branch here and nothing else.
bool router_probe_enabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("NINFER_LAYER_PROBE");
        return value != nullptr && value[0] == '2';
    }();
    return enabled;
}

// The prediction is also a production input now (NINFER_PREFETCH_PREDICT drives the read-ahead), so
// the buffer has to exist for either switch - but only the probe prints, and only the probe pays the
// extra read-back of the real routes.

void router_probe_save(const Tensor& residual) {
    if ((!router_probe_enabled() && !router_predict_enabled()) || residual.ne[1] != 1 ||
        residual.data == nullptr) {
        return;
    }
    auto& buffer      = router_probe_buffer();
    const std::size_t bytes = static_cast<std::size_t>(residual.ne[0]) * sizeof(std::uint16_t);
    if (buffer.data == nullptr || buffer.bytes < bytes) {
        if (buffer.data != nullptr) { (void)cudaFree(buffer.data); }
        if (cudaMalloc(&buffer.data, bytes) != cudaSuccess) {
            buffer.data = nullptr;
            return;
        }
        buffer.bytes = bytes;
    }
    buffer.hidden = residual.ne[0];
    buffer.valid  = false;
    // A probe may stall: it is decode-only, it runs between layers, and the alternative (tracking the
    // layer's stream through this call) is plumbing the mechanism would not need.
    (void)cudaMemcpy(buffer.data, residual.data, bytes, cudaMemcpyDeviceToDevice);
    (void)cudaDeviceSynchronize();
    buffer.valid = true;
}

const Tensor* router_probe_input(Device device) {
    if (!router_probe_enabled() && !router_predict_enabled()) { return nullptr; }
    auto& buffer = router_probe_buffer();
    if (!buffer.valid || buffer.data == nullptr) { return nullptr; }
    static thread_local Tensor view;
    view = Tensor{buffer.data, device, DType::BF16, {buffer.hidden, 1}};
    return &view;
}

void shutdown_cpu_doorbell_graph_workers() noexcept {
    CpuDoorbellRuntime::shutdown_graph_workers_if_created();
}

} // namespace ninfer::models::text_arch::execution
