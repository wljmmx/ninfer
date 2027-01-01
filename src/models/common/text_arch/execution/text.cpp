#include "models/common/text_arch/program/internal.h"
#include "models/common/text_arch/execution/text.h"
#include "core/arena.h"
#include "models/common/text_arch/execution/attention.h"
#include "models/common/text_arch/execution/diagnostics.h"
#include "models/common/text_arch/execution/prefill_last_layer_prune.h"
#include "models/common/text_arch/execution/verify_probe.h"
#include "models/common/text_arch/execution/gdn.h"
#include "models/common/text_arch/execution/ffn.h"
#include "models/common/text_arch/execution/expert_stream.h"
#include "models/common/text_arch/execution/partition_counters.h"
#include "models/common/text_arch/execution/layer_capture.h"
#include "models/common/text_arch/execution/mtp.h"
#include "ops/loop/loop_adapter.hpp"
#include "models/common/text_arch/program/loop_cd_flags.h"
#include "models/common/text_arch/execution/shape_class.h"
#include "models/common/text_arch/execution/workspace.h"
#include "ops/dflash2/strata/kernels/dflash2.hpp"
#include "models/common/text_arch/execution/tree16_gdn.h"

#include "core/nvtx.h"
#include "core/transfer.h"
#include "core/weight_view.h"
#include "models/common/text_arch/execution/visual_scatter.h"
#include "models/common/text_arch/execution/vision.h"
#include "models/common/text_arch/program/vision_control.h"
#include "models/common/text_arch/program/storage/ple_state.h"
#include "ninfer/ops/argmax.h"
#include "ninfer/ops/attn_input_proj.h"
#include "ninfer/ops/act_quant_a8.h"
#include "ninfer/ops/causal_conv1d_silu.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/gated_delta_net.h"
#include "ninfer/ops/rmsnorm.h"
#include "ninfer/ops/gdn_input_proj.h"
#include "ninfer/ops/gdn_control.h"
#include "ops/gdn_input_proj/gdn_projected_conv.h"
#include "ninfer/ops/gated_residual.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/w4a8.h"
#include "ninfer/ops/kv_cache_append.h"
#include "ninfer/ops/speculative_round.h"
#include "ninfer/ops/linear_add.h"
#include "ninfer/ops/linear_pair.h"
#include "ninfer/ops/linear_swiglu.h"
#include "ninfer/ops/mtp_pack.h"
#include "ninfer/ops/position.h"
#include "ninfer/ops/qsa.h"
#include "ninfer/ops/residual_add.h"
#include "ninfer/ops/rmsnorm.h"
#include "ninfer/ops/rope.h"
#include "ninfer/ops/sparse_moe.h"
#include "ninfer/ops/scatter.h"
#include "ninfer/ops/scalar.h"
#include "ninfer/ops/sigmoid_mul.h"
#include "ninfer/ops/silu_mul.h"
#include "ninfer/ops/softmax_attention.h"
#include "ops/softmax_attention/dense/causal_cache/int8/plan_probe.h"
#include "models/common/text_arch/execution/span_clock.h"
#include "models/common/text_arch/state/qsa_stream_runtime.h"
#include "ops/softmax_attention/qsa/kv_stream_host_tier.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <initializer_list>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::models::text_arch::execution {
namespace {

// P1 two-tier MTP proposal vocabulary: a process-lifetime prefix of the draft/proposal head. The
// source weight is a RowSplit quantized matrix whose rows are independent, so copying the first N0
// rows of each plane yields a valid LinearParameters with the same K and encoding. The cache is
// built during the warm-up pass (outside graph capture); a capture that reaches an unbuilt cache
// falls back to the full head rather than calling cudaMalloc/cudaMemcpy while capturing.
struct MtpTier0HeadEntry {
    const void* base_source = nullptr;
    int full_n              = 0;
    int k                   = 0;
    int n0                  = 0;
    QType qtype             = QType::Q4_G64_FP16;
    QuantLayout layout      = QuantLayout::RowSplit;
    LinearParameters linear;
};

const LinearParameters* mtp_tier0_prefix_head(const LinearParameters& base, int rows,
                                               cudaStream_t stream, int* out_rows) noexcept {
    const Weight& w = base.weight;
    if (rows <= 0 || rows >= w.n || w.k <= 0 || w.layout != QuantLayout::RowSplit ||
        w.ndim != 2 || w.shape[0] != w.n || w.shape[1] != w.k || w.qdata == nullptr) {
        return nullptr;
    }
    // The Q5 [*, 2560] shape-generic routes tile whole 64-row blocks (K=2560 is 40 whole groups), so
    // any 64-row prefix of the proposal head has a linear route. Reject other families before
    // building a head that would fail on the first draft.
    if (w.qtype != QType::Q5_G64_FP16 || w.k != 2560 || (rows % 64) != 0) {
        static bool warned_shape = false;
        if (!warned_shape) {
            warned_shape = true;
            std::fprintf(stderr,
                         "[mtp-tier0] disabled: no linear route for a %d-row prefix of qtype=%u "
                         "k=%d; using the full proposal head\n",
                         rows, static_cast<unsigned>(w.qtype), w.k);
            std::fflush(stderr);
        }
        return nullptr;
    }
    static std::mutex mutex;
    static std::deque<MtpTier0HeadEntry> entries;
    std::lock_guard<std::mutex> lock(mutex);
    for (const auto& entry : entries) {
        if (entry.base_source == w.qdata && entry.full_n == w.n && entry.k == w.k &&
            entry.n0 == rows && entry.qtype == w.qtype && entry.layout == w.layout) {
            if (out_rows != nullptr) { *out_rows = entry.n0; }
            return &entry.linear;
        }
    }
    auto warn_once = [](const char* reason) {
        static bool warned = false;
        if (!warned) {
            warned = true;
            std::fprintf(stderr, "[mtp-tier0] disabled: %s\n", reason);
            std::fflush(stderr);
        }
    };
    cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &capture_status) != cudaSuccess) {
        cudaGetLastError();
        return nullptr;
    }
    if (capture_status != cudaStreamCaptureStatusNone) { return nullptr; }
    WeightGeometry geometry;
    try {
        const std::array<std::uint64_t, 2> shape{static_cast<std::uint64_t>(rows),
                                                 static_cast<std::uint64_t>(w.k)};
        geometry = weight_geometry(w.qtype, w.layout, shape);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "[mtp-tier0] disabled: weight_geometry failed: %s\n", error.what());
        std::fflush(stderr);
        return nullptr;
    }
    if (geometry.bytes == 0 || geometry.bytes > static_cast<std::uint64_t>(SIZE_MAX)) {
        warn_once("prefix geometry is empty or too large");
        return nullptr;
    }
    void* memory = nullptr;
    if (cudaMalloc(&memory, static_cast<std::size_t>(geometry.bytes)) != cudaSuccess) {
        cudaGetLastError();
        warn_once("cudaMalloc failed for the tier-0 proposal head");
        return nullptr;
    }
    const auto plane_ok = [&](const void* source, std::uint64_t offset, std::uint64_t bytes) {
        if (bytes == 0) { return true; }
        if (source == nullptr) { return false; }
        return cudaMemcpy(static_cast<std::byte*>(memory) + offset, source,
                          static_cast<std::size_t>(bytes),
                          cudaMemcpyDeviceToDevice) == cudaSuccess;
    };
    const bool ok = plane_ok(w.qdata, 0, geometry.code_bytes) &&
                    plane_ok(w.qhigh, geometry.high_offset, geometry.high_bytes) &&
                    plane_ok(w.scales, geometry.scale_offset, geometry.scale_bytes);
    if (!ok) {
        cudaGetLastError();
        (void)cudaFree(memory);
        warn_once("copying the tier-0 proposal head planes failed");
        return nullptr;
    }
    MtpTier0HeadEntry entry;
    entry.base_source = w.qdata;
    entry.full_n      = w.n;
    entry.k           = w.k;
    entry.n0          = rows;
    entry.qtype       = w.qtype;
    entry.layout      = w.layout;
    entry.linear      = base;
    Weight& prefix    = entry.linear.weight;
    prefix.payload            = memory;
    prefix.payload_bytes      = geometry.bytes;
    prefix.high_plane_bytes   = geometry.high_bytes;
    prefix.qdata              = memory;
    prefix.qhigh              = geometry.high_bytes != 0
                                    ? static_cast<std::byte*>(memory) + geometry.high_offset
                                    : nullptr;
    prefix.scales             = static_cast<std::byte*>(memory) + geometry.scale_offset;
    prefix.n                  = rows;
    prefix.shape[0]           = rows;
    prefix.padded_shape[0]    = rows;
    prefix.scale_dtype        = DType::FP16;
    prefix.scale_ne[0]        = static_cast<std::int32_t>(geometry.padded_columns /
                                                           geometry.group_size);
    prefix.scale_ne[1]        = rows;
    prefix.scale_nb[0]        = 2;
    prefix.scale_nb[1]        = static_cast<std::int64_t>(geometry.scale_bytes_per_row);
    prefix.scale_nb[2]        = prefix.scale_nb[3] = prefix.scale_nb[1] * rows;
    entries.push_back(std::move(entry));
    if (out_rows != nullptr) { *out_rows = rows; }
    if (std::getenv("NINFER_MTP_TIER0_LOG") != nullptr) {
        std::fprintf(stderr,
                     "[mtp-tier0] cached proposal head rows=%d/%d k=%d qtype=%u bytes=%llu\n", rows,
                     w.n, w.k, static_cast<unsigned>(w.qtype),
                     static_cast<unsigned long long>(geometry.bytes));
        std::fflush(stderr);
    }
    return &entries.back().linear;
}

// NINFER_MTP_QSA_PROFILE: per-call CUDA-event attribution of the experimental MTP own-QSA
// attention path. Only enabled for the opt-in QSA experiment; zero cost when unset.
struct MtpQsaStageProfiler {
    bool enabled;
    cudaEvent_t events[7]{};

    MtpQsaStageProfiler() : enabled(std::getenv("NINFER_MTP_QSA_PROFILE") != nullptr) {
        if (!enabled) return;
        for (auto& event : events) {
            if (cudaEventCreate(&event) != cudaSuccess) {
                enabled = false;
                return;
            }
        }
    }
};

inline MtpQsaStageProfiler& mtp_qsa_stage_profiler() {
    static MtpQsaStageProfiler profiler;
    return profiler;
}

// Closes the Program's PLE window if a pass unwinds before its normal end. The stage belongs to the
// Program now, so a window a failed pass left open would refuse every later pass instead of dying
// with the TextContext that opened it. A verify rectangle arms nothing: its window belongs to the
// verifier, which closes it through commit_verify().
class PlePassWindow {
public:
    PlePassWindow(text_arch::detail::PleProgramState* ple, CudaExecutionView view) noexcept
        : ple_(ple), view_(view) {}
    ~PlePassWindow() {
        if (armed_ && ple_ != nullptr) { ple_->abort_window(view_); }
    }
    PlePassWindow(const PlePassWindow&)            = delete;
    PlePassWindow& operator=(const PlePassWindow&) = delete;

    void opened(std::int32_t tokens, bool deferred) noexcept {
        if (ple_ != nullptr) { ple_->window_opened(tokens, deferred); }
        armed_ = ple_ != nullptr && !deferred;
    }

    void close() {
        if (!armed_) { return; }
        armed_ = false;
        ple_->close_window(view_);
    }

private:
    text_arch::detail::PleProgramState* ple_ = nullptr;
    CudaExecutionView view_;
    bool armed_ = false;
};

// An indexed layer runs `qsa_mix` unless NINFER_QSA_FORCE_FULL asks for the dense mixer, which is
// the reference arm the byte and output gates compare against. Saying so once keeps a reference run
// from being mistaken for the real mixer.
void note_dense_indexed_arm() {
    static const bool told = [] {
        std::fprintf(stderr,
                     "[qsa] NINFER_QSA_FORCE_FULL: the indexed layers run the dense mixer (the "
                     "reference arm)\n");
        std::fflush(stderr);
        return true;
    }();
    (void)told;
}

void project(const Tensor& x, const LinearParameters& parameters, Tensor& out,
             WorkspaceArena& workspace, cudaStream_t stream) {
    ops::linear(x, parameters.weight, out, parameters.policy, workspace, stream);
}

// NINFER_QSA_FORCE_FULL: the indexed layers run the dense mixer instead - its own KV append
// included - which is the reference arm of both the byte gate and the long-context A/B. Read once,
// because the startup plan follows the same switch.
bool qsa_dense_arm() {
    static const bool dense = probe_env("NINFER_QSA_FORCE_FULL") != nullptr;
    return dense;
}

void copy_first_row(const Tensor& source, Tensor& destination, cudaStream_t stream) {
    if (source.dtype != DType::I32 || source.nb[1] % 4 != 0 ||
        destination.ne[0] != source.ne[1] || !destination.is_contiguous()) {
        throw std::invalid_argument("QSA record base copy does not match the pass metadata");
    }
    CUDA_CHECK(cudaMemcpy2DAsync(destination.data, sizeof(std::int32_t), source.data,
                                 static_cast<std::size_t>(source.nb[1]), sizeof(std::int32_t),
                                 static_cast<std::size_t>(source.ne[1]),
                                 cudaMemcpyDeviceToDevice, stream));
}

void copy_i32(const std::int32_t* source, Tensor& destination, cudaStream_t stream) {
    if (source == nullptr || destination.dtype != DType::I32 || !destination.is_contiguous() ||
        destination.data == nullptr) {
        throw std::invalid_argument("copy_i32: invalid host source or I32 destination");
    }
    core::copy_bytes(destination.data, source, destination.bytes(),
                     core::TransferDirection::HostToDevice, stream);
}

void zero_i32(Tensor& destination, cudaStream_t stream) {
    CUDA_CHECK(cudaMemsetAsync(destination.data, 0, destination.bytes(), stream));
}

// One pass's QSA metadata, allocated from the same arena the layer workspace uses and bound for the
// whole pass. A pass with no indexed layer allocates nothing.
struct QsaPassBinding {
    workspace::QsaPassBindings storage;
    Tensor columns, base, offsets;
    Tensor source_slot, destination_slot;
    bool active = false;
};

void begin_qsa_pass(WorkspaceArena& work, const TextConfig& config, std::int32_t batch,
                    QsaPassBinding& out) {
    if (config.indexed_attention_layers == 0) { return; }
    out.storage          = workspace::qsa_pass_bindings(work);
    out.active           = true;
    out.columns          = out.storage.columns.slice(0, 0, batch);
    out.base             = out.storage.base_positions.slice(0, 0, batch);
    out.offsets          = out.storage.offsets.slice(0, 0, batch);
    out.source_slot      = out.storage.source_slot;
    out.destination_slot = out.storage.destination_slot;
}

// Single-lane MTP passes (bridge/AR/prefill) have no batch metadata tensors of their own.
// Publish one row of QSA pass metadata from the pass's T positions: all T columns are live,
// the base is positions[0], and raw-record offsets start at zero (mirrors the text QSA
// prefill chunk convention). The caller still supplies the per-lane tail slot (the MTP
// backend table row) in the QSA view.
void begin_mtp_qsa_single_pass(WorkspaceArena& work, const TextConfig& config,
                               const Tensor& positions, std::int32_t tokens, cudaStream_t stream,
                               QsaPassBinding& out) {
    begin_qsa_pass(work, config, 1, out);
    if (!out.active) { return; }
    copy_i32(&tokens, out.columns, stream);
    Tensor column = positions.view({tokens, 1});
    copy_first_row(column, out.base, stream);
    zero_i32(out.offsets, stream);
}

void require_tensor_shape(const Tensor& t, DType dtype, std::initializer_list<std::int32_t> shape,
                          const char* label) {
    if (t.dtype != dtype) { throw std::invalid_argument(std::string(label) + " dtype mismatch"); }
    int i = 0;
    for (const std::int32_t dim : shape) {
        if (t.ne[i] != dim) { throw std::invalid_argument(std::string(label) + " shape mismatch"); }
        ++i;
    }
    for (; i < 4; ++i) {
        if (t.ne[i] != 1) { throw std::invalid_argument(std::string(label) + " shape mismatch"); }
    }
    if (!t.is_contiguous()) {
        throw std::invalid_argument(std::string(label) + " must be contiguous");
    }
    if (t.data == nullptr) { throw std::invalid_argument(std::string(label) + " data is null"); }
}

void require_tensor_window(const Tensor& t, DType dtype, std::int32_t rows, std::int32_t cols,
                           const char* label) {
    if (cols <= 0) { throw std::invalid_argument(std::string(label) + " cols must be positive"); }
    if (t.dtype != dtype) { throw std::invalid_argument(std::string(label) + " dtype mismatch"); }
    if (t.ne[0] != rows || t.ne[1] < cols || t.ne[2] != 1 || t.ne[3] != 1) {
        throw std::invalid_argument(std::string(label) + " shape mismatch");
    }
    if (!t.is_contiguous()) {
        throw std::invalid_argument(std::string(label) + " must be contiguous");
    }
    if (t.data == nullptr) { throw std::invalid_argument(std::string(label) + " data is null"); }
}

Tensor matrix_window(Tensor& t, std::int32_t cols) {
    if (cols <= 0) { throw std::invalid_argument("matrix_window cols must be positive"); }
    if (t.ne[1] < cols || t.ne[2] != 1 || t.ne[3] != 1) {
        throw std::invalid_argument("matrix_window shape mismatch");
    }
    return t.slice(1, 0, cols);
}

class ScopedPositions {
public:
    ScopedPositions(const Tensor*& slot, const Tensor& positions) : slot_(slot) {
        slot_ = &positions;
    }

    ScopedPositions(const ScopedPositions&)            = delete;
    ScopedPositions& operator=(const ScopedPositions&) = delete;

    ~ScopedPositions() { slot_ = nullptr; }

private:
    const Tensor*& slot_;
};

class ScopedEnvelope {
public:
    ScopedEnvelope(const ops::CausalAttentionExecutionEnvelope*& slot,
                   const ops::CausalAttentionExecutionEnvelope& envelope)
        : slot_(slot) {
        slot_ = &envelope;
    }

    ScopedEnvelope(const ScopedEnvelope&)            = delete;
    ScopedEnvelope& operator=(const ScopedEnvelope&) = delete;

    ~ScopedEnvelope() { slot_ = nullptr; }

private:
    const ops::CausalAttentionExecutionEnvelope*& slot_;
};

template <class T>
class ScopedValue {
public:
    ScopedValue(T& slot, T value) : slot_(slot), previous_(slot) { slot_ = value; }

    ScopedValue(const ScopedValue&)            = delete;
    ScopedValue& operator=(const ScopedValue&) = delete;

    ~ScopedValue() { slot_ = previous_; }

private:
    T& slot_;
    T previous_;
};

// Ledger 122: below this many columns a chunk's PLE window is small enough that opening it
// synchronously costs less than the bookkeeping of deferring it (a 512-column chunk hashes to ~8k
// rows, i.e. ~8k pages, whose gather is ~11 ms - already inside the block that reads it).
constexpr std::int32_t kPleDeferMinColumns = 512;

// ledger 109. NINFER_GAP_SPLIT stamps the layer-loop boundary and the candidate host calls that run
// once per token inside it, so a host stall that issues no CUDA call at all can be named instead of
// inferred. Observation only: no call is added, no order changes, nothing synchronises. One line per
// stamp - `us` is the time since the previous stamp, `abs` the time since the first stamp of the run
// - so a single 86 s segment is visible as one huge `us` rather than averaged into a per-layer
// mean. The layer loop is single-threaded, so the state is a plain static.
void gap_stamp(const char* name, std::size_t layer) {
    static const bool on = probe_env("NINFER_GAP_SPLIT") != nullptr;
    if (!on) { return; }
    struct State {
        std::chrono::steady_clock::time_point origin{};
        std::chrono::steady_clock::time_point last{};
        bool started = false;
    };
    static State state;
    const auto now = std::chrono::steady_clock::now();
    if (!state.started) {
        state.origin  = now;
        state.last    = now;
        state.started = true;
    }
    const auto us     = std::chrono::duration<double, std::micro>(now - state.last).count();
    const auto abs_us = std::chrono::duration<double, std::micro>(now - state.origin).count();
    std::fprintf(stderr, "[gap] %s us=%.0f layer=%zu abs=%.0f\n", name, us, layer, abs_us);
    std::fflush(stderr);
    state.last = now;
}

// Ledger 125. NINFER_PARTITION=1 times the four host boundaries the partition table is built from,
// on the same steady clock the layer wall already uses:
//   host_before  layer start -> the point where the layer's first GPU work is submitted (pre-mixer
//                host: block/config reads, workspace scope, PLE window checks)
//   host_mixer   the whole mixer segment, submits included (PLE apply, hc tables, attention/GDN)
//   ffn          mixer end -> the last expert launch of the layer (mlp_tail): the router read-back,
//                placement tables, pointer assembly and the upload settle all live here, which is
//                why the task's "before the first submission" bucket is anchored at mlp_tail's end
//                in this tree - the placement is inside the segment after the mixer, not before it
//   host_after   last launch -> layer end (post-FFN combine, taps, releases)
// Plus the inter-block gap. Observation only: no call is added, nothing synchronises, and the
// four spans are contiguous so their sum is the layer wall by construction.
class PartitionProbe {
public:
    static bool on() {
        static const bool enabled = probe_env("NINFER_PARTITION") != nullptr;
        return enabled;
    }
    static void block_begin() {
        if (!on()) { return; }
        State& s = state();
        const auto now = std::chrono::steady_clock::now();
        if (s.exited) {
            s.boundary_ms += ms(s.last_exit, now);
        }
        s.block_begin = now;
        s.in_block   = true;
        s.layers     = 0;
        s.before_ms = s.mixer_ms = s.ffn_ms = s.after_ms = 0.0;
        partition_detail::upload_wait_ms() = 0.0;
    }
    // Called after the chunk's own synchronise, so the wall this closes on is the pass's wall.
    static void block_end(std::int32_t tokens) {
        if (!on()) { return; }
        State& s = state();
        const auto now = std::chrono::steady_clock::now();
        const double wall_ms = ms(s.block_begin, now);
        const double host_ms = s.before_ms + s.mixer_ms + s.ffn_ms + s.after_ms;
        const double wait_ms = partition_detail::upload_wait_ms();
        const double net_ms  = host_ms - wait_ms;
        const double n       = s.layers > 0 ? static_cast<double>(s.layers) : 1.0;
        std::fprintf(stderr,
                     "[partition] block wall=%.1f ms tokens=%d layers=%llu boundary=%.1f ms\n",
                     wall_ms, tokens, static_cast<unsigned long long>(s.layers), s.boundary_ms);
        std::fprintf(stderr,
                     "[partition] per-layer ms: host_before=%.3f host_mixer=%.3f ffn=%.3f "
                     "host_after=%.3f sum=%.3f\n",
                     s.before_ms / n, s.mixer_ms / n, s.ffn_ms / n, s.after_ms / n,
                     host_ms / n);
        // The wait is a host-blocked slice of the ffn span (the staging ring), so it is subtracted
        // from the host rows and printed as its own row; the four spans are contiguous, so what is
        // left of the wall after host + block is the residual, not a rounding difference.
        std::fprintf(stderr,
                     "[partition] totals ms: before=%.1f mixer=%.1f ffn=%.1f after=%.1f "
                     "gpu_wait=%.1f block=%.1f unaccounted=%.1f\n",
                     s.before_ms, s.mixer_ms, s.ffn_ms, s.after_ms, wait_ms, s.boundary_ms,
                     wall_ms - net_ms - wait_ms);
        std::fprintf(stderr,
                     "[partition] shares: host=%.1f%% gpu_wait=%.1f%% block=%.1f%% residual=%.1f%% "
                     "(host %.1f -> %.1f ms after the wait is taken out, %.3f ms/layer)\n",
                     100.0 * net_ms / wall_ms, 100.0 * wait_ms / wall_ms,
                     100.0 * s.boundary_ms / wall_ms,
                     100.0 * (wall_ms - net_ms - wait_ms) / wall_ms, host_ms, net_ms, net_ms / n);
        std::fflush(stderr);
        s.exited    = true;
        s.in_block  = false;
        s.last_exit = now;
        s.boundary_ms = 0.0;
    }
    static void layer_begin(std::size_t layer) {
        State& s = state();
        if (!on() || !s.in_block) { return; }
        s.mark     = std::chrono::steady_clock::now();
        s.layer    = layer;
        ++s.layers;
    }
    static void first_submit() {
        State& s = state();
        if (!on() || !s.in_block) { return; }
        const auto now = std::chrono::steady_clock::now();
        s.before_ms += ms(s.mark, now);
        s.mark = now;
    }
    static void mixer_end() {
        State& s = state();
        if (!on() || !s.in_block) { return; }
        const auto now = std::chrono::steady_clock::now();
        s.mixer_ms += ms(s.mark, now);
        s.mark = now;
    }
    static void ffn_end() {
        State& s = state();
        if (!on() || !s.in_block) { return; }
        const auto now = std::chrono::steady_clock::now();
        s.ffn_ms += ms(s.mark, now);
        s.mark = now;
    }
    static void layer_end() {
        State& s = state();
        if (!on() || !s.in_block) { return; }
        const auto now = std::chrono::steady_clock::now();
        s.after_ms += ms(s.mark, now);
        s.mark = now;
    }

private:
    static double ms(std::chrono::steady_clock::time_point from,
                     std::chrono::steady_clock::time_point to) {
        return std::chrono::duration<double, std::milli>(to - from).count();
    }
    struct State {
        std::chrono::steady_clock::time_point mark{}, block_begin{}, last_exit{};
        double before_ms = 0.0, mixer_ms = 0.0, ffn_ms = 0.0, after_ms = 0.0, boundary_ms = 0.0;
        std::uint64_t layers = 0;
        std::size_t layer    = 0;
        bool exited          = false;
        bool in_block        = false;
    };
    static State& state() {
        static State s;
        return s;
    }
};

// NINFER_PREFILL_PHASES splits one prefill chunk into the phases a draft tap can perturb: the
// embedding, the layer stack (where the feature copy runs), the final norm and sample, the MTP
// block, and the draft consumer. It syncs once per phase, which is enough to perturb a run that is
// already close to its memory ceiling, so it is a separate switch from NINFER_DFLASH_TIMING:
// NINFER_PREFILL_TIMING reports the same chunk total with no sync at all. Default off.
class ChunkProbe {
public:
    enum Phase : int {
        kEmbed = 0,
        kLayers,
        kFinal,
        kMtp,
        kDraftSink,
        kPhaseCount,
    };

    explicit ChunkProbe(cudaStream_t stream) : stream_(stream) {
        if (probe_env("NINFER_PREFILL_PHASES") == nullptr) { return; }
        cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &status) == cudaSuccess &&
            status != cudaStreamCaptureStatusNone) {
            return;
        }
        for (cudaEvent_t& event : events_) {
            if (cudaEventCreate(&event) != cudaSuccess) { return; }
        }
        created_ = true;
        mark(kPhaseCount);
    }

    ChunkProbe(const ChunkProbe&)            = delete;
    ChunkProbe& operator=(const ChunkProbe&) = delete;

    ~ChunkProbe() {
        if (!created_) { return; }
        for (cudaEvent_t event : events_) { cudaEventDestroy(event); }
    }

    void mark(Phase phase) {
        if (!created_ || count_ >= static_cast<int>(events_.size())) { return; }
        if (cudaEventRecord(events_[static_cast<std::size_t>(count_)], stream_) != cudaSuccess) {
            return;
        }
        if (count_ > 0) { interval_phase_[static_cast<std::size_t>(count_)] = phase; }
        ++count_;
    }

    void report(std::int32_t tokens) {
        if (!created_ || count_ < 2) { return; }
        cudaEventSynchronize(events_[static_cast<std::size_t>(count_ - 1)]);
        std::array<double, kPhaseCount> sum{};
        double span = 0.0;
        for (int i = 0; i < count_ - 1; ++i) {
            float ms = 0.0F;
            if (cudaEventElapsedTime(&ms, events_[static_cast<std::size_t>(i)],
                                     events_[static_cast<std::size_t>(i + 1)]) != cudaSuccess) {
                continue;
            }
            const int phase = interval_phase_[static_cast<std::size_t>(i + 1)];
            if (phase >= 0 && phase < kPhaseCount) { sum[static_cast<std::size_t>(phase)] += ms; }
            span += static_cast<double>(ms);
        }
        std::fprintf(stderr,
                     "[df] target tokens=%d total=%.2f ms | embed=%.2f layers=%.2f final=%.2f "
                     "mtp=%.2f draft=%.2f\n",
                     tokens, span, sum[kEmbed], sum[kLayers], sum[kFinal], sum[kMtp],
                     sum[kDraftSink]);
        std::fflush(stderr);
    }

private:
    static constexpr std::size_t kMaxMarks = 8;

    cudaStream_t stream_ = nullptr;
    bool created_        = false;
    int count_           = 0;
    std::array<cudaEvent_t, kMaxMarks> events_{};
    std::array<int, kMaxMarks> interval_phase_{};
};

// NINFER_DFLASH_TIMING: the target-side feature copies are the other half of a draft's prefill
// cost - one 2D copy per tap layer per chunk. They are timed as one bracket around all of them
// (begin / end recorded once each) so the measurement adds a single sync per chunk instead of one
// per copy.
struct FeatureCopyTiming {
    cudaEvent_t begin_event = nullptr;
    cudaEvent_t end_event   = nullptr;
    int copies              = 0;
    bool active             = false;

    static bool enabled() {
        static const bool on = probe_env("NINFER_DFLASH_TIMING") != nullptr;
        return on;
    }

    void start(cudaStream_t stream) {
        if (!enabled() || active) { return; }
        cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &status) == cudaSuccess &&
            status != cudaStreamCaptureStatusNone) {
            return;
        }
        if (begin_event == nullptr &&
            (cudaEventCreate(&begin_event) != cudaSuccess ||
             cudaEventCreate(&end_event) != cudaSuccess)) {
            return;
        }
        if (cudaEventRecord(begin_event, stream) == cudaSuccess) { active = true; }
    }

    void stop(cudaStream_t stream) {
        if (!active) { return; }
        if (cudaEventRecord(end_event, stream) == cudaSuccess) { ++copies; }
        active = false;
    }

    void report(const char* label) {
        if (!enabled() || begin_event == nullptr || copies == 0) { return; }
        cudaEventSynchronize(end_event);
        float ms = 0.0F;
        if (cudaEventElapsedTime(&ms, begin_event, end_event) == cudaSuccess) {
            std::fprintf(stderr, "[df] feature %s taps=%d copy_span=%.2f ms\n", label, copies,
                         static_cast<double>(ms));
            std::fflush(stderr);
        }
        copies = 0;
    }
};

FeatureCopyTiming& feature_copy_timing() {
    static thread_local FeatureCopyTiming timing;
    return timing;
}

} // namespace

bool DFlashFeatureSink::wants_layer(int layer) const noexcept {
    return prefill_tap_reads_layer(layers, layer);
}

void DFlashFeatureSink::begin(const Tensor& value) {
    const bool prefill = features != nullptr && positions != nullptr && batch_features == nullptr;
    const bool batch   = batch_features != nullptr && batch_lanes != nullptr &&
                       batch_valid_columns != nullptr && batch_width > 0 && batch_size > 0;
    if ((!prefill && !batch) || layers.empty()) {
        throw std::logic_error("DFlash feature sink is incomplete");
    }
    captured_mask = 0;
    if (batch) {
        const std::int32_t columns = value.ne[1];
        // Round 14 (task-87) verify trim: a single-row round may capture a rectangle narrower than
        // the pending_features capacity (W = trim width <= batch_width). Multi-row rounds and
        // non-trim rounds keep the full batch_width * batch_size rectangle.
        const bool full = columns == batch_width * batch_size;
        const bool trimmed = batch_size == 1 && columns >= 2 && columns < batch_width;
        if (!full && !trimmed) {
            throw std::logic_error("DFlash batch feature source has an invalid width");
        }
        active_tokens = columns;
    } else {
        active_tokens = value.ne[1];
    }
}

void DFlashFeatureSink::capture_layer(int layer, const Tensor& value, cudaStream_t stream) {
    const auto it = std::find(layers.begin(), layers.end(), layer);
    if (it == layers.end()) { return; }
    const std::size_t index = static_cast<std::size_t>(it - layers.begin());
    Tensor* destination     = batch_features != nullptr ? batch_features : features;
    if (layers.size() > 32 || active_tokens <= 0 || value.dtype != DType::BF16 ||
        destination == nullptr ||
        value.ne[0] * static_cast<std::int32_t>(layers.size()) != destination->ne[0] ||
        value.ne[1] != active_tokens) {
        throw std::logic_error("DFlash feature capture shape is invalid");
    }
    if (batch_features != nullptr) {
        Tensor target =
            batch_features->slice(0, static_cast<std::int32_t>(index) * value.ne[0], value.ne[0]);
        if (value.ne[1] == batch_width * batch_size) {
            Tensor source = value.view({value.ne[0], batch_width, batch_size});
            ops::scatter_bf16_batch(source, *batch_lanes, *batch_valid_columns, target, stream);
        } else {
            // T16 task-87 verify trim: source rectangle width W < batch_width (batch_size == 1).
            // Keep the destination's [D, batch_width, capacity] layout and real column/lane
            // strides; advertise ne[1] = W so scatter_bf16_batch copies only columns [0, W) from
            // the trimmed rectangle into the lane's row of pending_features.
            Tensor source = value.view({value.ne[0], value.ne[1], 1});
            target.ne[1] = source.ne[1];
            target.ne[2] = 1;
            ops::scatter_bf16_batch(source, *batch_lanes, *batch_valid_columns, target, stream);
        }
        captured_mask |= 1U << index;
        return;
    }
    if (active_tokens > features->ne[1]) {
        throw std::logic_error("DFlash prefill feature capture exceeds its buffer");
    }
    const std::size_t element_bytes = dtype_size(DType::BF16);
    const std::size_t width_bytes   = static_cast<std::size_t>(value.ne[0]) * element_bytes;
    const std::size_t source_pitch  = static_cast<std::size_t>(value.nb[1]);
    const std::size_t target_pitch  = static_cast<std::size_t>(features->nb[1]);
    auto* target                    = static_cast<std::byte*>(features->data) + index * width_bytes;
    feature_copy_timing().start(stream);
    CUDA_CHECK(cudaMemcpy2DAsync(target, target_pitch, value.data, source_pitch, width_bytes,
                                 static_cast<std::size_t>(active_tokens), cudaMemcpyDeviceToDevice,
                                 stream));
    feature_copy_timing().stop(stream);
    captured_mask |= 1U << index;
}

void DFlashFeatureSink::capture_positions(const Tensor& source, cudaStream_t stream) {
    const std::uint32_t complete_mask = layers.size() == 32 ? ~0U : ((1U << layers.size()) - 1U);
    if (captured_mask != complete_mask) {
        throw std::logic_error("DFlash target call did not publish every feature layer");
    }
    if (batch_features != nullptr) {
        const bool full = source.ne[0] == batch_width && source.ne[1] == batch_size;
        const bool trimmed =
            batch_size == 1 && source.ne[1] == 1 && source.ne[0] == active_tokens;
        if (source.dtype != DType::I32 || !(full || trimmed)) {
            throw std::logic_error("DFlash batch feature positions are invalid");
        }
        return;
    }
    if (active_tokens <= 0 || source.dtype != DType::I32 || source.ne[0] != active_tokens ||
        positions == nullptr || active_tokens > positions->ne[0]) {
        throw std::logic_error("DFlash feature positions are invalid");
    }
    // V10-12: direction is an argument here too, so every copy in this file names d2d / h2d / d2h
    // at the call site. Pitched (cudaMemcpy2DAsync) and batch transfers are a different API and stay.
    core::copy_bytes(positions->data, source.data,
                     static_cast<std::size_t>(active_tokens) * sizeof(std::int32_t),
                     core::TransferDirection::DeviceToDevice, stream);
}

void DFlashFeatureSink::consume_prefill_chunk(std::int32_t tokens, bool rewrite_checkpoint) {
    if (!consume_prefill || tokens != active_tokens) {
        throw std::logic_error("DFlash prefill feature consumer is unavailable");
    }
    feature_copy_timing().report("prefill");
    Tensor feature_window  = features->slice(1, 0, tokens);
    Tensor position_window = positions->slice(0, 0, tokens);
    consume_prefill(feature_window, position_window, rewrite_checkpoint);
}

TextContext::TextContext(DeviceContext& ctx, const execution::Parameters& weights,
                         WorkspaceArena& work, text_arch::PagedKVCacheView kv,
                         LinearAttentionStatePool& state, text_arch::RoundState& io,
                         Tensor& prefill_hidden, std::uint32_t prefill_chunk,
                         std::uint32_t text_kv_base, text_arch::PagedKVCacheView mtp_kv,
                         const text_arch::PagedKVCache* batch_text_kv,
                         const text_arch::PagedKVCache* batch_mtp_kv,
                         text_arch::detail::PleProgramState* ple)
    : ctx_(ctx), parameters_(weights), config_(weights.model.config().text), work_(work), kv_(kv),
      mtp_kv_(mtp_kv), state_(state), io_(io), prefill_hidden_(prefill_hidden),
      prefill_chunk_(prefill_chunk), text_kv_base_(text_kv_base), batch_text_kv_(batch_text_kv),
      batch_mtp_kv_(batch_mtp_kv) {
    if (prefill_chunk_ == 0 ||
        prefill_chunk_ > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument("TextContext effective prefill chunk must fit positive int32");
    }
    if (mtp_enabled() && !io_.mtp_decode && !io_.mtp) {
        throw std::invalid_argument("MTP TextContext requires MTP round state");
    }
    set_linear_state_slots(0, 0);
    embed_      = &parameters_.text.token_embedding;
    final_norm_ = &parameters_.text.final_norm;
    final_hc_   = parameters_.text.final_hc ? &*parameters_.text.final_hc : nullptr;
    lm_head_    = &parameters_.text.output_head;
    mtp_        = parameters_.mtp ? &*parameters_.mtp : nullptr;
    if (mtp_enabled() && mtp_ == nullptr) {
        throw std::invalid_argument("MTP state requires selected MTP parameters");
    }
    if (parameters_.proposal) {
        const auto& p = *parameters_.proposal;
        set_proposal_head(
            &p.head, p.token_ids ? static_cast<const std::int32_t*>(p.token_ids->data) : nullptr,
            dimension(p.rows));
    }
    const bool dflash2_draft = parameters_.model.config().draft.has_value();
    if (execution::mtp_tier0_vocab_enabled() && (mtp_ != nullptr || dflash2_draft)) {
        const LinearParameters* const base =
            mtp_ != nullptr ? (proposal_head_ != nullptr ? proposal_head_ : &mtp_->output_head)
                            : &parameters_.text.output_head;
        const auto rows = static_cast<int>(execution::mtp_tier0_vocab_rows());
        if (proposal_head_ids_ == nullptr && base != nullptr &&
            base->weight.layout == QuantLayout::RowSplit && rows > 0 && rows < base->weight.n) {
            int built_rows = 0;
            const LinearParameters* const tier =
                mtp_tier0_prefix_head(*base, rows, ctx_.stream, &built_rows);
            if (tier != nullptr) {
                tier0_head_ = tier;
                tier0_n_    = built_rows;
                if (mtp_ != nullptr) {
                    execution::note_mtp_tier0_head_ready(
                        base->weight.qdata, static_cast<std::uint32_t>(built_rows));
                }
            }
        }
    }
    if (config_.ple) {
        // A config that declares PLE layers gets a Program-owned stage or an error: running the
        // blocks without their n-gram embeddings would be a different model, and a per-pass stage
        // would restart the nine-column history at every round.
        if (ple == nullptr || !ple->present()) {
            throw std::invalid_argument(
                "text: the config declares ple_layer_ids but this entry has no Program PLE state; "
                "PLE runs on the ordinary decode, the prefill chunk, the merged prefill batch and "
                "the verify rectangle (DFlash drafts, the DFlash target card and causal scoring do "
                "not carry it)");
        }
        ple_ = ple;
    }
}

TextContext::~TextContext() = default;

void TextContext::set_linear_state_slots(std::int32_t source_slot, std::int32_t destination_slot) {
    if (source_slot < 0 || source_slot >= state_.slot_count() || destination_slot < 0 ||
        destination_slot >= state_.slot_count()) {
        throw std::invalid_argument("TextContext Linear Attention slots are invalid");
    }
    linear_state_source_slot_      = source_slot;
    linear_state_destination_slot_ = destination_slot;
}

namespace {

// Loop adapter (opt-in, T>=2): recurrent-pass scratch and per-pass binding storage.
//
// TextContext is constructed for every call (and again for every captured body), so buffers that
// a TextContext owns do not survive the call that allocated them: a captured graph would name an
// address the next step frees/re-allocates, and the first cudaMalloc inside a capture is not a
// capture operation (cudaErrorStreamCaptureInvalidated at the first pass>=1 layer). Keep one
// persistent set per (DeviceContext, LinearAttentionStatePool) for the process lifetime: the loop
// experiment is a startup-time opt-in, the warm round before capture fills it, and later captures
// only name what is already there. `retired` keeps any smaller scratch set alive after a larger
// prefill grows it, because a captured graph may still name the old planes.
struct LoopPersistentScratch {
    const void* device     = nullptr;
    const void* state_pool = nullptr;
    float* anchor          = nullptr;
    float* mprev           = nullptr;
    float* work            = nullptr;
    std::int32_t rows      = 0;
    std::int32_t hd        = 0;
    std::vector<std::array<float*, 3>> retired;
    struct PassBinding {
        // Persistent per-pass device vectors of kMaximumConcurrency int32: the pass's state source
        // slots, state destination slots, KV table rows, then two scalar deltas (state / row).
        std::int32_t* src_slots = nullptr;
        std::int32_t* dst_slots = nullptr;
        std::int32_t* kv_rows   = nullptr;
        std::int32_t* deltas    = nullptr;
    };
    std::vector<PassBinding> bindings;  // index = pass - 1
};

std::vector<LoopPersistentScratch>& loop_persistent_table() {
    static std::vector<LoopPersistentScratch> table;
    return table;
}

LoopPersistentScratch& loop_persistent(DeviceContext& device, LinearAttentionStatePool& state) {
    auto& table = loop_persistent_table();
    for (auto& entry : table) {
        if (entry.device == &device && entry.state_pool == &state) { return entry; }
    }
    table.emplace_back();
    LoopPersistentScratch& entry = table.back();
    entry.device                 = &device;
    entry.state_pool             = &state;
    return entry;
}

// Allocate the persistent per-pass binding vectors once. The first call is the eager warm round
// before any capture; a cudaMalloc inside a capture would invalidate it. One block holds the three
// int32 vectors and the two scalar deltas.
bool loop_pass_binding_alloc(DeviceContext& device, LoopPersistentScratch::PassBinding& binding) {
    if (binding.src_slots != nullptr) { return true; }
    constexpr std::size_t kLanes = static_cast<std::size_t>(kMaximumConcurrency);
    std::int32_t* block = nullptr;
    if (cudaMalloc(reinterpret_cast<void**>(&block), (3U * kLanes + 2U) * sizeof(std::int32_t)) !=
        cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    binding.src_slots = block;
    binding.dst_slots = block + kLanes;
    binding.kv_rows   = block + 2U * kLanes;
    binding.deltas    = block + 3U * kLanes;
    return true;
}

} // namespace

bool TextContext::loop_scratch_resize(std::int32_t tokens) {
    if (tokens <= 0) { return false; }
    // HC models keep the residual as four bf16 streams in hc_.residual; dense qwen3_5 models have
    // one bf16 stream in the run_layers argument x (loop_plain_residual_). Both are converted to
    // the loop adapter's fp32 [tokens, hd] plane, so hd = hc * hidden_size in either case.
    const std::int32_t hd = hc_enabled() ? static_cast<std::int32_t>(hc_.residual.ne[0])
                                         : static_cast<std::int32_t>(dimension(config_.hidden_size));
    if (hd <= 0) { return false; }
    LoopPersistentScratch& persistent = loop_persistent(ctx_, state_);
    if (persistent.rows >= tokens && persistent.hd == hd && persistent.anchor != nullptr) {
        loop_anchor_        = persistent.anchor;
        loop_mprev_         = persistent.mprev;
        loop_work_          = persistent.work;
        loop_scratch_rows_  = persistent.rows;
        loop_scratch_hd_    = hd;
        return true;
    }
    // A fresh triple sized for the request; the previous one stays allocated because a captured
    // graph may still name it. Reached from an eager call only (startup warm, or a prefill chunk
    // larger than anything seen before); an allocation here would not be a capture operation.
    const std::int32_t capacity = std::max<std::int32_t>(tokens, 64);
    const std::size_t bytes = std::size_t(capacity) * std::size_t(hd) * sizeof(float);
    std::array<float*, 3> fresh{nullptr, nullptr, nullptr};
    for (float*& slot : fresh) {
        if (cudaMalloc(reinterpret_cast<void**>(&slot), bytes) != cudaSuccess) {
            (void)cudaGetLastError();
            for (float*& undo : fresh) {
                if (undo != nullptr) { (void)cudaFree(undo); undo = nullptr; }
            }
            return false;
        }
    }
    if (persistent.anchor != nullptr) {
        persistent.retired.push_back({persistent.anchor, persistent.mprev, persistent.work});
    }
    persistent.anchor = fresh[0];
    persistent.mprev  = fresh[1];
    persistent.work   = fresh[2];
    persistent.rows   = capacity;
    persistent.hd     = hd;
    loop_anchor_      = persistent.anchor;
    loop_mprev_       = persistent.mprev;
    loop_work_        = persistent.work;
    loop_scratch_rows_ = capacity;
    loop_scratch_hd_   = hd;
    return true;
}

bool TextContext::loop_prepare_pass_bindings(int pass) {
    const auto& adapter = ninfer::loop::loop_adapter();
    const int passes = adapter.num_passes;
    if (pass <= 0 || passes < 2 || pass >= passes) { return false; }
    if (loop_pass_bindings_pass_ == pass && loop_pass_src_slots_.data != nullptr) { return true; }

    // State slot = base + pass * base_slots. The startup planner appends (T-1) complete sets after
    // the base range, so the linear state pool's slot count is base_slots * T.
    const std::int32_t state_slots = state_.slot_count();
    if (state_slots <= 0 || state_slots % passes != 0) {
        throw std::logic_error("loop: state image slots are not divisible by the pass count");
    }
    const std::int32_t base_state_slots =
        state_.active_base_slots() > 0 ? state_.active_base_slots() : state_slots / passes;
    // KV table row = lane row + pass * max_concurrency. The planned table has T x max_concurrency
    // rows, so the QSA runtime's table row count is max_concurrency * T.
    std::uint64_t table_rows = 0;
    if (batch_text_kv_ != nullptr) {
        const auto* runtime = batch_text_kv_->qsa_stream_runtime();
        if (runtime != nullptr && runtime->enabled()) { table_rows = runtime->table_rows(); }
        // Dense qwen3_5 (27B) has no QSA/indexer and therefore no streamed-QSA runtime, but its
        // full-attention layers still own one KV execution-table row per lane and pass: the
        // planner sizes the table to max_concurrency * T for every looped model.
        if (table_rows == 0) {
            table_rows = static_cast<std::uint64_t>(batch_text_kv_->execution_tables().row_count());
        }
    }
    if (table_rows == 0 || table_rows % static_cast<std::uint64_t>(passes) != 0) {
        throw std::logic_error("loop: the QSA table row count is not divisible by the pass count");
    }
    const std::int64_t max_concurrency64 = static_cast<std::int64_t>(table_rows) / passes;
    if (max_concurrency64 <= 0 || max_concurrency64 > kMaximumConcurrency) {
        throw std::logic_error("loop: max_concurrency is outside the supported table width");
    }
    const std::int32_t max_concurrency = static_cast<std::int32_t>(max_concurrency64);
    const std::int32_t state_offset = pass * base_state_slots;
    const std::int32_t row_offset   = pass * max_concurrency;

    auto& persistent = loop_persistent(ctx_, state_);
    if (persistent.bindings.size() < static_cast<std::size_t>(pass)) {
        persistent.bindings.resize(static_cast<std::size_t>(pass));
    }
    LoopPersistentScratch::PassBinding& binding =
        persistent.bindings[static_cast<std::size_t>(pass - 1)];
    if (!loop_pass_binding_alloc(ctx_, binding)) { return false; }

    const std::int32_t batch = active_sequence_batch_;
    cudaStream_t s = ctx_.stream;
    if (batch > 0) {
        if (active_linear_state_source_slots_ == nullptr ||
            active_linear_state_destination_slots_ == nullptr ||
            active_kv_table_rows_ == nullptr) {
            throw std::logic_error("loop: a batched recurrent pass is missing active bindings");
        }
        const Tensor& base_src  = *active_linear_state_source_slots_;
        const Tensor& base_dst  = *active_linear_state_destination_slots_;
        const Tensor& base_rows = *active_kv_table_rows_;
        if (base_src.ne[0] != batch || base_dst.ne[0] != batch || base_rows.ne[0] != batch) {
            throw std::logic_error("loop: active binding shape does not match the pass batch");
        }
        loop_pass_src_slots_ = Tensor(binding.src_slots, DType::I32, {batch});
        loop_pass_dst_slots_ = Tensor(binding.dst_slots, DType::I32, {batch});
        loop_pass_kv_rows_   = Tensor(binding.kv_rows, DType::I32, {batch});
        Tensor delta_state(binding.deltas, DType::I32, {1});
        Tensor delta_row(binding.deltas + 1, DType::I32, {1});
        ops::set_i32_scalar(delta_state, state_offset, s);
        ops::offset_i32_positions(base_src, delta_state, loop_pass_src_slots_, s);
        ops::offset_i32_positions(base_dst, delta_state, loop_pass_dst_slots_, s);
        ops::set_i32_scalar(delta_row, row_offset, s);
        ops::offset_i32_positions(base_rows, delta_row, loop_pass_kv_rows_, s);

        // The host row/slot mirrors feed only qsa_layer's host-driven demand branch (the captured
        // verify body). An eager verify binds no host rows; the device offset ops above are the
        // whole binding then, so an empty host span is not an error - it just publishes no host
        // rows (loop_pass_host_count_ = 0 keeps the span bound at run_one_layer empty).
        const std::span<const std::int32_t> base_host_rows = active_qsa_table_rows_host_;
        if (base_host_rows.empty()) {
            loop_pass_host_count_ = 0;
        } else {
            if (base_host_rows.size() < static_cast<std::size_t>(batch)) {
                throw std::logic_error("loop: host KV row span is shorter than the pass batch");
            }
            loop_pass_host_count_ = batch;
            for (std::int32_t row = 0; row < batch; ++row) {
                loop_pass_host_rows_[static_cast<std::size_t>(row)] =
                    base_host_rows[static_cast<std::size_t>(row)] + row_offset;
            }
            if (!active_linear_state_source_slots_host_.empty() ||
                !active_linear_state_destination_slots_host_.empty()) {
                if (active_linear_state_source_slots_host_.size() <
                        static_cast<std::size_t>(batch) ||
                    active_linear_state_destination_slots_host_.size() <
                        static_cast<std::size_t>(batch)) {
                    throw std::logic_error(
                        "loop: host state slot spans are shorter than the pass batch");
                }
                for (std::int32_t row = 0; row < batch; ++row) {
                    const auto i = static_cast<std::size_t>(row);
                    loop_pass_host_src_slots_[i] =
                        active_linear_state_source_slots_host_[i] + state_offset;
                    loop_pass_host_dst_slots_[i] =
                        active_linear_state_destination_slots_host_[i] + state_offset;
                }
            }
        }
    } else {
        // Single-row chunked prefill: the base slots are the caller's scalar slots (captured at
        // run_layers entry) and the base KV row is the chunk's host row.
        loop_pass_scalar_src_ = loop_base_source_slot_ + state_offset;
        loop_pass_scalar_dst_ = loop_base_destination_slot_ + state_offset;
        if (loop_pass_scalar_src_ < 0 || loop_pass_scalar_src_ >= state_slots ||
            loop_pass_scalar_dst_ < 0 || loop_pass_scalar_dst_ >= state_slots) {
            throw std::logic_error(
                "loop: single-row pass state slot is outside the state image pool");
        }
        loop_pass_src_slots_ = Tensor(binding.src_slots, DType::I32, {1});
        loop_pass_dst_slots_ = Tensor(binding.dst_slots, DType::I32, {1});
        loop_pass_kv_rows_   = Tensor(binding.kv_rows, DType::I32, {1});
        ops::set_i32_scalar(loop_pass_src_slots_, loop_pass_scalar_src_, s);
        ops::set_i32_scalar(loop_pass_dst_slots_, loop_pass_scalar_dst_, s);
        loop_pass_host_count_ = 1;
        loop_pass_host_rows_[0] = qsa_table_row_host_ + row_offset;
        ops::set_i32_scalar(loop_pass_kv_rows_, loop_pass_host_rows_[0], s);
    }
    loop_pass_bindings_pass_ = pass;
    return true;
}

void TextContext::loop_capture_residual(float* dst, std::int32_t tokens) {
    void* src = hc_enabled() ? hc_.residual.data : loop_plain_residual_;
    if (dst == nullptr || tokens <= 0 || src == nullptr) { return; }
    ninfer::loop::loop_residual_to_f32(src, dst, loop_scratch_hd_, tokens, ctx_.stream);
}

void TextContext::loop_apply_residual(const float* src, std::int32_t tokens) {
    void* dst = hc_enabled() ? hc_.residual.data : loop_plain_residual_;
    if (src == nullptr || tokens <= 0 || dst == nullptr) { return; }
    ninfer::loop::loop_residual_from_f32(src, dst, loop_scratch_hd_, tokens,
                                        ctx_.stream);
}

void TextContext::set_gdn_state_action(GdnStateAction action,
                                       const GdnReplayRecords* replay_records) {
    if ((action == GdnStateAction::RecordForReplay) != (replay_records != nullptr)) {
        throw std::invalid_argument("TextContext GDN state action has inconsistent records");
    }
    gdn_state_action_ = action;
    replay_records_   = replay_records;
}

void TextContext::mtp_hc_stem(const Tensor& ids, const Tensor& hidden,
                              const Tensor* input_embeddings, workspace::MtpHcRoots& roots) {
    cudaStream_t s          = ctx_.stream;
    const int T             = ids.ne[0] * ids.ne[1];
    const auto hidden_width = dimension(config_.hidden_size);
    const auto streams      = dimension(config_.hc->count);
    const auto stream_width = dimension(config_.hc->stream_width(config_.hidden_size));
    const std::size_t row   = std::size_t(hidden_width) * sizeof(std::uint16_t);
    const std::size_t pitch = std::size_t(stream_width) * sizeof(std::uint16_t);

    Tensor flat_ids = ids.view({T});
    Tensor emb;
    if (input_embeddings != nullptr) {
        if (input_embeddings->dtype != DType::BF16 ||
            input_embeddings->ne[0] != hidden_width || input_embeddings->numel() !=
                static_cast<std::int64_t>(hidden_width) * T ||
            !input_embeddings->is_contiguous() || input_embeddings->data == nullptr) {
            throw std::invalid_argument("MTP input embeddings shape mismatch");
        }
        emb = input_embeddings->view({hidden_width, T});
    } else {
        emb = roots.embedding;
        ops::embedding(flat_ids, *embed_, emb, s);
    }

    // e = Norm(embedding); v = Norm(multistream_hidden). The hidden-input norm spans every
    // h*count entry ONCE (one reduction over the whole conditioning vector, with the whole gamma),
    // which is both the Flash-Next form and Strata's `--mtp-hnorm pooled` default. The alternative
    // released form (`--mtp-hnorm stream`, llama.cpp's qwen4exp MTP graph) normalizes each stream
    // separately with its own gamma slice; measured on this artifact it is WORSE (k=3 acceptance
    // 0.042 vs 0.064), so pooled is the default and the stream form is only an A/B switch.
    const bool unit_norm = mtp_->norm_unit_offset;
    static const bool hnorm_stream_forced = std::getenv("NINFER_MTP_HNORM_STREAM") != nullptr;
    ops::rmsnorm(emb, mtp_->embedding_norm, config_.rms_norm_eps, unit_norm,
                 roots.normalized_embedding, s);
    if (!mtp_->norm_unit_offset && hnorm_stream_forced) {
        Tensor hidden_streams     = hidden.view({hidden_width, streams, T});
        Tensor normalized_streams = roots.normalized_hidden.view({hidden_width, streams, T});
        ops::hc_grouped_rmsnorm(hidden_streams, mtp_->hidden_norm.view({hidden_width, streams}),
                                config_.rms_norm_eps, normalized_streams, ctx_.execution_view(),
                                /*unit_offset=*/false);
    } else {
        Tensor flat_hidden = hidden.view({stream_width, T});
        ops::rmsnorm(flat_hidden, mtp_->hidden_norm, config_.rms_norm_eps, unit_norm,
                     roots.normalized_hidden, s);
    }

    // h_init[s] = W_fc_hidden * v[s] + e, one stream at a time. The four streams of the residual are
    // planes of ONE [h,count,T] tensor (element d + h*(s + count*m)), so a stream's slice is a
    // strided view: it is staged into a contiguous [h,T] for the projection and scattered back with
    // the same pitch. The artifact decides the stem's shape: the checkpoint's split pair projects
    // each term on its own (the fused [h,2h] geometry has no registered kernel route here), while a
    // fused `eh_proj` holds W_fc_embedding over [0,h) and W_fc_hidden over [h,2h) and is fed the
    // packed [e; v[s]] instead. Both compute the artifact's own sum.
    Tensor embedding_term = roots.stream_output;
    const bool split_stem = mtp_->fc_embedding.has_value();
    if (split_stem) {
        project(roots.normalized_embedding, *mtp_->fc_embedding, embedding_term, work_, s);
    }
    for (int stream = 0; stream < streams; ++stream) {
        CUDA_CHECK(cudaMemcpy2DAsync(
            roots.stream_input.data, row,
            static_cast<const char*>(roots.normalized_hidden.data) +
                std::size_t(stream) * row,
            pitch, row, T, cudaMemcpyDeviceToDevice, s));
        {
            auto scope = work_.scope();
            if (split_stem) {
                // The per-stream term is the projection's OUTPUT, so it needs a contiguous [h,T]:
                // the packed [2h,T] buffer's first half is a strided view (row pitch 2h) and
                // `linear` refuses it once T>1, while at T==1 its single row happens to be
                // contiguous and the alias looked correct. `input` is that contiguous buffer: the
                // fold at the end of the stem is the only writer of it, and it runs after the loop.
                project(roots.stream_input, *mtp_->fc_hidden, roots.input, work_, s);
                ops::residual_add(embedding_term, roots.input, s);
                CUDA_CHECK(cudaMemcpy2DAsync(
                    static_cast<char*>(roots.residual.data) + std::size_t(stream) * row, pitch,
                    roots.input.data, row, row, T, cudaMemcpyDeviceToDevice, s));
            } else {
                ops::mtp_pack_fc_input(roots.normalized_embedding, roots.stream_input,
                                       roots.packed_input, s);
                project(roots.packed_input, mtp_->input_projection, roots.stream_output, work_, s);
                CUDA_CHECK(cudaMemcpy2DAsync(
                    static_cast<char*>(roots.residual.data) + std::size_t(stream) * row, pitch,
                    roots.stream_output.data, row, row, T, cudaMemcpyDeviceToDevice, s));
            }
        }
    }

    // The block's own grouped offset norm of those four streams, then the attention correction's fold
    // to the single-stream block input and its four injection coefficients. The two planes are
    // [h*count, T] row-major, which is the [h, count, T] geometry the HC ops take - the view is the
    // same bytes, not a re-layout.
    Tensor residual   = roots.residual.view({hidden_width, streams, T});
    Tensor normalized = roots.normalized.view({hidden_width, streams, T});
    ops::hc_grouped_rmsnorm(residual, mtp_->input_norm.view({hidden_width, streams}),
                            config_.rms_norm_eps, normalized, ctx_.execution_view(), unit_norm);
    hc_mix(normalized, mtp_->input_hc->block_form(), work_, roots.input, roots.injection,
           ctx_.execution_view());
}

void TextContext::mtp_hc_tail(workspace::MtpHcRoots& roots, const Tensor& positions,
                              const Tensor& rope_positions,
                              ops::CausalAttentionExecutionEnvelope envelope, Tensor& mtp_hidden,
                              Tensor* conditioning) {
    cudaStream_t s          = ctx_.stream;
    const int T             = roots.residual.ne[1];
    static const bool spec_trace = std::getenv("NINFER_SPEC_TRACE") != nullptr;
    const auto tr = [&](const char* what) {
        if (spec_trace) { std::fprintf(stderr, "[spec-mtp] hc_tail %s T=%d\n", what, T); std::fflush(stderr); }
    };
    tr("enter");
    const auto hidden_width = dimension(config_.hidden_size);
    const auto streams      = dimension(config_.hc->count);
    // The HC ops take the [h, count, T] geometry; the stem allocated the same bytes as [h*count, T].
    Tensor residual   = roots.residual.view({hidden_width, streams, T});
    Tensor normalized = roots.normalized.view({hidden_width, streams, T});

    const auto projection = workspace::mtp_attention_projection(work_, config_, T);
    Tensor q              = projection.query.view({dimension(config_.attention->head_dim),
                                                   dimension(config_.attention->num_attention_heads), T});
    Tensor k              = projection.key.view({dimension(config_.attention->head_dim),
                                                 dimension(config_.attention->num_key_value_heads), T});
    Tensor gate           = projection.gate.view({dimension(config_.attention->head_dim),
                                                  dimension(config_.attention->num_attention_heads), T});
    Tensor v              = projection.value.view({dimension(config_.attention->head_dim),
                                                   dimension(config_.attention->num_key_value_heads), T});
    Tensor q_flat         = q.view({dimension(config_.attention->query_width()), T});
    Tensor gate_flat      = gate.view({dimension(config_.attention->query_width()), T});
    Tensor k_flat         = k.view({dimension(config_.attention->key_width()), T});
    Tensor v_flat         = v.view({dimension(config_.attention->key_width()), T});
    mtp_projection(roots.input, mtp_->projection, *config_.attention, q_flat, gate_flat, k_flat,
                   v_flat, work_, s);
    const bool mtp_qsa_active =
        batch_mtp_kv_ != nullptr && batch_mtp_kv_->has_qsa() && mtp_->indexer.has_value();
    tr("after projection");

    const bool unit_norm = mtp_->norm_unit_offset;
    Tensor a;
    if (mtp_qsa_active) {
        const std::int32_t width = active_sequence_batch_ != 0 ? active_sequence_width_ : T;
        const std::int32_t batch = active_sequence_batch_ != 0 ? active_sequence_batch_ : 1;
        a = mtp_qsa_attention(roots.input, q_flat, gate_flat, k_flat, v_flat, positions,
                              rope_positions, envelope, width, batch)
                .view({dimension(config_.attention->head_dim),
                       dimension(config_.attention->num_attention_heads), T});
    } else {
        const auto results = workspace::mtp_attention_results(work_, config_, T);
        Tensor qn =
            results.normalized_query.view({dimension(config_.attention->head_dim),
                                           dimension(config_.attention->num_attention_heads), T});
        Tensor kn = results.normalized_key.view({dimension(config_.attention->head_dim),
                                                 dimension(config_.attention->num_key_value_heads),
                                                 T});
        ops::rmsnorm(q, mtp_->query_norm, config_.rms_norm_eps, unit_norm, qn, s);
        ops::rmsnorm(k, mtp_->key_norm, config_.rms_norm_eps, unit_norm, kn, s);
        Tensor rope_for_op =
            active_sequence_batch_ != 0 ? rope_positions.view({T}) : rope_positions;
        text_rope(rope_for_op, *config_.rope_parameters, qn, kn, ctx_.execution_view());
        a = results.attention.view({dimension(config_.attention->head_dim),
                                    dimension(config_.attention->num_attention_heads), T});
        if (active_sequence_batch_ != 0) {
            const std::int32_t width = active_sequence_width_;
            if (width <= 0 || width * active_sequence_batch_ != T ||
                active_backend_kv_table_rows_ == nullptr || active_valid_columns_ == nullptr) {
                throw std::logic_error("MTP sequence batch binding is incomplete");
            }
            Tensor q_batch = qn.view({dimension(config_.attention->head_dim),
                                      dimension(config_.attention->num_attention_heads), width,
                                      active_sequence_batch_});
            Tensor k_batch = kn.view({dimension(config_.attention->head_dim),
                                      dimension(config_.attention->num_key_value_heads), width,
                                      active_sequence_batch_});
            Tensor v_batch = v.view({dimension(config_.attention->head_dim),
                                     dimension(config_.attention->num_key_value_heads), width,
                                     active_sequence_batch_});
            Tensor a_batch = a.view({dimension(config_.attention->head_dim),
                                     dimension(config_.attention->num_attention_heads), width,
                                     active_sequence_batch_});
            Tensor position_batch = positions.view({width, active_sequence_batch_});
            ops::causal_softmax_attention(
                q_batch, k_batch, v_batch, position_batch, *active_valid_columns_,
                *active_backend_kv_table_rows_,
                {dimension(config_.attention->head_dim),
                 dimension(config_.attention->num_attention_heads),
                 dimension(config_.attention->num_key_value_heads)},
                static_cast<float>(1.0 / std::sqrt(static_cast<double>(config_.attention->head_dim))),
                batch_mtp_kv_->batch_layer_view(0), envelope, work_, a_batch,
                ctx_.execution_view());
        } else {
            ops::causal_softmax_attention(
                qn, kn, v, positions, Tensor{}, io_.backend_kv_table_row,
                {dimension(config_.attention->head_dim),
                 dimension(config_.attention->num_attention_heads),
                 dimension(config_.attention->num_key_value_heads)},
                static_cast<float>(1.0 / std::sqrt(static_cast<double>(config_.attention->head_dim))),
                batch_mtp_kv_->batch_layer_view(0), envelope, work_, a, ctx_.execution_view());
        }
        ops::sigmoid_mul(gate, a, s);
    }
    tr("after attention");

    // The block output is a product, not a residual add: the correction injects it into the four
    // streams with the coefficients the input fold published, then re-norms the BF16 result for the
    // next fold. This is exactly the text block's mixer sequence (text.cpp run_layers).
    project(a.view({dimension(config_.attention->query_width()), T}), mtp_->output, roots.product,
            work_, s);
    ops::hc_combine_norm(residual, roots.product, roots.injection,
                         mtp_->post_attention_norm.view({hidden_width, streams}),
                         config_.rms_norm_eps, residual, normalized, ctx_.execution_view(),
                         unit_norm);
    hc_mix(normalized, mtp_->post_attention_hc->block_form(), work_, roots.input,
           roots.injection, ctx_.execution_view());
    tr("after attn mix");

    CUDA_CHECK(cudaMemsetAsync(roots.product.data, 0, roots.product.bytes(), s));
    {
        auto post_mixer_scope = work_.scope();
        ffn(roots.input, mtp_->ffn, roots.product, {}, work_, ctx_.execution_view(), true);
    }
    tr("after draft ffn");
    ops::hc_combine_norm(residual, roots.product, roots.injection,
                         mtp_->final_norm.view({hidden_width, streams}), config_.rms_norm_eps,
                         residual, normalized, ctx_.execution_view(), unit_norm);
    hc_mix(normalized, mtp_->final_hc->final_form(), work_, mtp_hidden,
           ctx_.execution_view());
    // The next draft step conditions on the pre-final-mixer residual, which is the model's second
    // tail feature; the head's 2560-wide sample cannot produce it.
    if (conditioning != nullptr && conditioning->data != nullptr) {
        if (conditioning->numel() != roots.residual.numel() || !conditioning->is_contiguous()) {
            throw std::invalid_argument("MTP conditioning frame shape mismatch");
        }
        core::copy_bytes(conditioning->data, roots.residual.data, roots.residual.bytes(),
                         core::TransferDirection::DeviceToDevice, s);
    }
    tr("done");
}

void TextContext::mtp_forward_stem(const Tensor& ids, const Tensor& hidden,
                                   const Tensor* input_embeddings, Tensor& x, Tensor& ah) {
    cudaStream_t s     = ctx_.stream;
    const int T        = ids.ne[0] * ids.ne[1];
    Tensor flat_ids    = ids.view({T});
    Tensor flat_hidden = hidden.view({dimension(config_.hidden_size), T});

    auto roots = workspace::mtp_stem(work_, config_, T, input_embeddings == nullptr);
    Tensor emb;
    if (input_embeddings != nullptr) {
        if (input_embeddings->dtype != DType::BF16 ||
            input_embeddings->ne[0] != dimension(config_.hidden_size) ||
            input_embeddings->numel() !=
                static_cast<std::int64_t>(dimension(config_.hidden_size)) * T ||
            !input_embeddings->is_contiguous() || input_embeddings->data == nullptr) {
            throw std::invalid_argument("MTP input embeddings shape mismatch");
        }
        emb = input_embeddings->view({dimension(config_.hidden_size), T});
    } else {
        emb = roots.embedding;
        ops::embedding(flat_ids, *embed_, emb, s);
    }

    Tensor e = roots.normalized_embedding;
    Tensor h = roots.normalized_hidden;
    ops::rmsnorm(emb, mtp_->embedding_norm, config_.rms_norm_eps, true, e, s);
    ops::rmsnorm(flat_hidden, mtp_->hidden_norm, config_.rms_norm_eps, true, h, s);

    Tensor fc_in = roots.packed_input;
    if (mtp_->fc_embedding && mtp_->fc_hidden) {
        // The artifact keeps the stem's two matrices apart: x = fc_hidden(h) + fc_embedding(e).
        x = roots.residual;
        project(e, *mtp_->fc_embedding, x, work_, s);
        // The per-stream term is the projection's OUTPUT, so it needs a contiguous [h,T]: the packed
        // [2h,T] buffer's first half is a strided view (row pitch 2h) and `linear` refuses it once
        // T>1, while at T==1 its single row happens to be contiguous and the alias looked correct.
        // `attention_hidden` is that contiguous buffer - nothing reads it between here and the
        // grouped norm that overwrites it two lines after the residual add. This is the same defect
        // and the same remedy as the four-stream stem's split arm (71667fa7).
        project(h, *mtp_->fc_hidden, roots.attention_hidden, work_, s);
        ops::residual_add(roots.attention_hidden, x, s);
    } else {
        ops::mtp_pack_fc_input(e, h, fc_in, s);
        x = roots.residual;
        project(fc_in, mtp_->input_projection, x, work_, s);
    }

    ah = roots.attention_hidden;
    ops::rmsnorm(x, mtp_->input_norm, config_.rms_norm_eps, true, ah, s);
}

void TextContext::mtp_forward_tail(Tensor& x, const Tensor& ah, const Tensor& positions,
                                   const Tensor& rope_positions,
                                   ops::CausalAttentionExecutionEnvelope envelope,
                                   Tensor& mtp_hidden) {
    cudaStream_t s = ctx_.stream;
    const int T    = x.ne[1];

    const auto projection = workspace::mtp_attention_projection(work_, config_, T);
    Tensor q              = projection.query.view({dimension(config_.attention->head_dim),
                                                   dimension(config_.attention->num_attention_heads), T});
    Tensor k              = projection.key.view({dimension(config_.attention->head_dim),
                                                 dimension(config_.attention->num_key_value_heads), T});
    Tensor gate           = projection.gate.view({dimension(config_.attention->head_dim),
                                                  dimension(config_.attention->num_attention_heads), T});
    Tensor v              = projection.value.view({dimension(config_.attention->head_dim),
                                                   dimension(config_.attention->num_key_value_heads), T});
    Tensor q_flat         = q.view({dimension(config_.attention->query_width()), T});
    Tensor gate_flat      = gate.view({dimension(config_.attention->query_width()), T});
    Tensor k_flat         = k.view({dimension(config_.attention->key_width()), T});
    Tensor v_flat         = v.view({dimension(config_.attention->key_width()), T});
    mtp_projection(ah, mtp_->projection, *config_.attention, q_flat, gate_flat, k_flat, v_flat,
                   work_, s);
    const bool mtp_qsa_active =
        batch_mtp_kv_ != nullptr && batch_mtp_kv_->has_qsa() && mtp_->indexer.has_value();
    Tensor a;
    if (mtp_qsa_active) {
        const std::int32_t width = active_sequence_batch_ != 0 ? active_sequence_width_ : T;
        const std::int32_t batch = active_sequence_batch_ != 0 ? active_sequence_batch_ : 1;
        a = mtp_qsa_attention(ah, q_flat, gate_flat, k_flat, v_flat, positions, rope_positions,
                              envelope, width, batch)
                .view({dimension(config_.attention->head_dim),
                       dimension(config_.attention->num_attention_heads), T});
    } else {
        const auto results = workspace::mtp_attention_results(work_, config_, T);
        Tensor qn =
            results.normalized_query.view({dimension(config_.attention->head_dim),
                                           dimension(config_.attention->num_attention_heads), T});
        Tensor kn = results.normalized_key.view({dimension(config_.attention->head_dim),
                                                 dimension(config_.attention->num_key_value_heads),
                                                 T});
        ops::rmsnorm(q, mtp_->query_norm, config_.rms_norm_eps, true, qn, s);
        ops::rmsnorm(k, mtp_->key_norm, config_.rms_norm_eps, true, kn, s);
        Tensor rope_for_op =
            active_sequence_batch_ != 0 ? rope_positions.view({T}) : rope_positions;
        text_rope(rope_for_op, *config_.rope_parameters, qn, kn, ctx_.execution_view());
        a = results.attention.view({dimension(config_.attention->head_dim),
                                    dimension(config_.attention->num_attention_heads), T});
        if (active_sequence_batch_ != 0) {
            const std::int32_t width = active_sequence_width_;
            if (width <= 0 || width * active_sequence_batch_ != T ||
                active_backend_kv_table_rows_ == nullptr || active_valid_columns_ == nullptr) {
                throw std::logic_error("MTP sequence batch binding is incomplete");
            }
            Tensor q_batch = qn.view({dimension(config_.attention->head_dim),
                                      dimension(config_.attention->num_attention_heads), width,
                                      active_sequence_batch_});
            Tensor k_batch = kn.view({dimension(config_.attention->head_dim),
                                      dimension(config_.attention->num_key_value_heads), width,
                                      active_sequence_batch_});
            Tensor v_batch = v.view({dimension(config_.attention->head_dim),
                                     dimension(config_.attention->num_key_value_heads), width,
                                     active_sequence_batch_});
            Tensor a_batch = a.view({dimension(config_.attention->head_dim),
                                     dimension(config_.attention->num_attention_heads), width,
                                     active_sequence_batch_});
            Tensor position_batch = positions.view({width, active_sequence_batch_});
            ops::causal_softmax_attention(
                q_batch, k_batch, v_batch, position_batch, *active_valid_columns_,
                *active_backend_kv_table_rows_,
                {dimension(config_.attention->head_dim),
                 dimension(config_.attention->num_attention_heads),
                 dimension(config_.attention->num_key_value_heads)},
                static_cast<float>(1.0 / std::sqrt(static_cast<double>(config_.attention->head_dim))),
                batch_mtp_kv_->batch_layer_view(0), envelope, work_, a_batch,
                ctx_.execution_view());
        } else {
            ops::causal_softmax_attention(
                qn, kn, v, positions, Tensor{}, io_.backend_kv_table_row,
                {dimension(config_.attention->head_dim),
                 dimension(config_.attention->num_attention_heads),
                 dimension(config_.attention->num_key_value_heads)},
                static_cast<float>(1.0 / std::sqrt(static_cast<double>(config_.attention->head_dim))),
                batch_mtp_kv_->batch_layer_view(0), envelope, work_, a, ctx_.execution_view());
        }
        ops::sigmoid_mul(gate, a, s);
    }

    const auto post = workspace::mtp_post_attention(work_, config_, T);
    Tensor o        = post.output;
    project(a.view({dimension(config_.attention->query_width()), T}), mtp_->output, o, work_, s);
    ops::residual_add(o, x, s);

    Tensor mh = post.post_mixer_hidden;
    ops::rmsnorm(x, mtp_->post_attention_norm, config_.rms_norm_eps, true, mh, s);

    {
        auto post_mixer_scope = work_.scope();
        ffn(mh, mtp_->ffn, x, {}, work_, ctx_.execution_view(), true);
    }

    Tensor flat_mtp_hidden = mtp_hidden.view({dimension(config_.hidden_size), T});
    ops::rmsnorm(x, mtp_->final_norm, config_.rms_norm_eps, true, flat_mtp_hidden, s);
}

ops::QsaPrepareParameters TextContext::mtp_qsa_prepare_parameters() const {
    if (mtp_ == nullptr || !mtp_->indexer || !config_.rope_parameters) {
        throw std::logic_error("MTP QSA prepare parameters need an indexed draft layer");
    }
    return ops::QsaPrepareParameters{
        mtp_->query_norm,
        mtp_->key_norm,
        mtp_->indexer->query_norm,
        mtp_->indexer->key_norm,
        static_cast<float>(config_.rms_norm_eps),
        config_.rope_parameters->rope_theta,
        mtp_->norm_unit_offset,
    };
}

workspace::MtpIndexProjectionRoots TextContext::mtp_qsa_index_projection(const Tensor& input,
                                                                        std::int32_t tokens) {
    if (mtp_ == nullptr || !mtp_->indexer) {
        throw std::logic_error("MTP QSA index projection needs an indexed draft layer");
    }
    auto out = workspace::mtp_index_projection(work_, config_, tokens);
    project(input, mtp_->indexer->query, out.index_query, work_, ctx_.stream);
    project(input, mtp_->indexer->key, out.index_key, work_, ctx_.stream);
    return out;
}

Tensor TextContext::mtp_qsa_attention(const Tensor& input, const Tensor& q_flat,
                                      const Tensor& gate_flat, const Tensor& k_flat,
                                      const Tensor& v_flat, const Tensor& positions,
                                      const Tensor& rope_positions,
                                      ops::CausalAttentionExecutionEnvelope envelope,
                                      std::int32_t width, std::int32_t batch) {
    if (batch_mtp_kv_ == nullptr || !batch_mtp_kv_->has_qsa() || mtp_ == nullptr ||
        !mtp_->indexer) {
        throw std::logic_error("MTP QSA attention needs the experimental MTP QSA cache");
    }
    if (active_qsa_columns_ == nullptr || active_qsa_base_positions_ == nullptr ||
        active_qsa_offsets_ == nullptr || active_qsa_source_slots_ == nullptr ||
        active_qsa_destination_slots_ == nullptr) {
        throw std::logic_error("MTP QSA attention pass metadata is not bound");
    }
    cudaStream_t s = ctx_.stream;
    const std::int32_t T = q_flat.ne[1];
    if (width <= 0 || batch <= 0 || T != width * batch) {
        throw std::invalid_argument("MTP QSA attention rectangle is invalid");
    }
    const auto head_dim  = dimension(config_.attention->head_dim);
    const auto query_hd  = dimension(config_.attention->num_attention_heads);
    const auto kv_heads  = dimension(config_.attention->num_key_value_heads);
    const auto query_w   = dimension(config_.attention->query_width());
    const auto key_w     = dimension(config_.attention->key_width());
    const auto index_hd  = dimension(config_.indexer->head_dim);
    const auto exec_view = ctx_.execution_view();
    auto& profiler = mtp_qsa_stage_profiler();
    const bool profiling = profiler.enabled;
    std::chrono::steady_clock::time_point host_begin;
    if (profiling) {
        host_begin = std::chrono::steady_clock::now();
        CUDA_CHECK(cudaEventRecord(profiler.events[0], s));
    }
    auto qsa = workspace::qsa_roots(work_, config_, T);
    project(input, mtp_->indexer->query, qsa.index_query, work_, s);
    if (profiling) CUDA_CHECK(cudaEventRecord(profiler.events[1], s));
    project(input, mtp_->indexer->key, qsa.index_key, work_, s);
    if (profiling) CUDA_CHECK(cudaEventRecord(profiler.events[2], s));
    ops::QsaProjectionView projected{
        q_flat.view({head_dim, query_hd, width, batch}),
        k_flat.view({head_dim, kv_heads, width, batch}),
        v_flat.view({head_dim, kv_heads, width, batch}),
        qsa.index_query.view({index_hd, 4, width, batch}),
        qsa.index_key.view({index_hd, width, batch}),
    };
    Tensor prepared_query       = projected.query;
    Tensor prepared_index_query = projected.index_query;
    ops::QsaBatchView qsa_batch{positions, *active_qsa_columns_, *active_qsa_source_slots_};
    Tensor qsa_rope = rope_positions;
    if (batch != 1) qsa_rope = rope_positions.view({width, 1, batch, 1});
    const auto tail = batch_mtp_kv_->qsa_tail_layer(0);
    const ops::QsaTailStateView before{tail.raw_keys, tail.first_rope,
                                       *active_qsa_source_slots_};
    auto main_cache = batch_mtp_kv_->batch_layer_view(0);
    ops::QsaCacheView cache{
        main_cache,
        ops::QsaIndexCacheView{batch_mtp_kv_->qsa_index_layer(0), main_cache.block_tables},
    };
    ops::QsaRawRecordWriteView records{
        qsa.record_keys.view({index_hd, width, batch}),
        qsa.record_rope.view({3, width, batch}),
        *active_qsa_offsets_,
    };
    ops::qsa_prepare(projected, mtp_qsa_prepare_parameters(), qsa_batch, qsa_rope, before, cache,
                     records, prepared_query, prepared_index_query, exec_view);
    if (profiling) CUDA_CHECK(cudaEventRecord(profiler.events[3], s));

    const std::uint32_t visible =
        std::min<std::uint32_t>(batch_mtp_kv_->max_context(), ops::qsa_visible_token_ceiling());
    const std::uint32_t pass_visible =
        active_qsa_visible_tokens_ > 0
            ? std::min<std::uint32_t>(visible, active_qsa_visible_tokens_)
            : envelope.max_visible_keys;
    const std::uint32_t indexer_visible =
        pass_visible >= static_cast<std::uint32_t>(width) ? pass_visible : visible;
    const auto selection_blocks =
        static_cast<std::int32_t>(config_.indexer->selection_blocks());
    const ops::QsaIndexerExecutionEnvelope indexer_envelope{indexer_visible,
                                                             config_.indexer->selection_blocks()};
    const ops::QsaSparseGqaExecutionEnvelope gqa_envelope{visible, pass_visible};
    ops::QsaBlockSelection selected{
        qsa.block_ids.view({selection_blocks, width, batch}),
        qsa.block_counts.view({width, batch}),
    };
    ops::qsa_indexer(prepared_index_query, ops::QsaIndexCacheView{
                                             batch_mtp_kv_->qsa_index_layer(0),
                                             main_cache.block_tables},
                     qsa_batch, indexer_envelope, work_, selected, exec_view);
    if (profiling) CUDA_CHECK(cudaEventRecord(profiler.events[4], s));
    static const bool select_trace =
        std::getenv("NINFER_MTP_QSA_SELECT_TRACE") != nullptr;
    if (select_trace && batch == 1 && width > 256) {
        std::vector<std::int32_t> counts(static_cast<std::size_t>(T));
        std::vector<std::int32_t> host_positions(static_cast<std::size_t>(T));
        CUDA_CHECK(cudaMemcpyAsync(counts.data(), qsa.block_counts.data,
                                   counts.size() * sizeof(std::int32_t),
                                   cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaMemcpyAsync(host_positions.data(), positions.data,
                                   host_positions.size() * sizeof(std::int32_t),
                                   cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaStreamSynchronize(s));
        int mismatches = 0, first_t = -1, first_count = 0, first_expected = 0;
        for (int t = 0; t < T; ++t) {
            const int expected =
                std::min(selection_blocks, (host_positions[static_cast<std::size_t>(t)] + 1) / 4);
            const int got = counts[static_cast<std::size_t>(t)];
            if (got != expected) {
                if (first_t < 0) {
                    first_t = t;
                    first_count = got;
                    first_expected = expected;
                }
                ++mismatches;
            }
        }
        std::fprintf(stderr,
                     "[mtp-qsa-select-trace] T=%d mismatches=%d first_t=%d got=%d expected=%d "
                     "last_count=%d last_pos=%d\n",
                     T, mismatches, first_t, first_count, first_expected,
                     counts[static_cast<std::size_t>(T - 1)],
                     host_positions[static_cast<std::size_t>(T - 1)]);
    }
    Tensor qsa_attention = qsa.attention.view({head_dim, query_hd, width, batch});
    ops::qsa_sparse_gqa(prepared_query, gate_flat.view({head_dim, query_hd, width, batch}),
                        main_cache, qsa_batch, selected, gqa_envelope, work_, qsa_attention,
                        exec_view);
    if (profiling) CUDA_CHECK(cudaEventRecord(profiler.events[5], s));
    ops::QsaRawRecordReadView read_records{
        records.raw_keys,
        records.rope_positions,
        *active_qsa_base_positions_,
        *active_qsa_columns_,
    };
    const ops::QsaTailStateView after{tail.raw_keys, tail.first_rope,
                                      *active_qsa_destination_slots_};
    ops::qsa_tail_extract(before, read_records, *active_qsa_columns_, after, exec_view);
    if (profiling) {
        CUDA_CHECK(cudaEventRecord(profiler.events[6], s));
        const auto host_submitted = std::chrono::steady_clock::now();
        CUDA_CHECK(cudaEventSynchronize(profiler.events[6]));
        const auto host_synced = std::chrono::steady_clock::now();
        float stage_ms[6]{};
        for (int i = 0; i < 6; ++i) {
            CUDA_CHECK(cudaEventElapsedTime(&stage_ms[i], profiler.events[i],
                                            profiler.events[i + 1]));
        }
        const auto host_ms = std::chrono::duration<double, std::milli>(
                                 host_synced - host_begin)
                                 .count();
        const auto submit_ms = std::chrono::duration<double, std::milli>(
                                   host_submitted - host_begin)
                                   .count();
        const auto wait_ms = std::chrono::duration<double, std::milli>(
                                 host_synced - host_submitted)
                                 .count();
        const double gpu_ms = stage_ms[0] + stage_ms[1] + stage_ms[2] + stage_ms[3] +
                              stage_ms[4] + stage_ms[5];
        std::fprintf(stderr,
                     "[mtp-qsa-profile] call phase=%s width=%d batch=%d iq_ms=%.4f ik_ms=%.4f "
                     "prepare_ms=%.4f indexer_ms=%.4f sparse_ms=%.4f tail_ms=%.4f gpu_ms=%.4f "
                     "submit_ms=%.4f wait_ms=%.4f host_ms=%.4f\n",
                     width > 16 ? "prefill" : "decode", width, batch, stage_ms[0], stage_ms[1],
                     stage_ms[2], stage_ms[3], stage_ms[4], stage_ms[5], gpu_ms, submit_ms,
                     wait_ms, host_ms);
        std::fflush(stderr);
    }
    return qsa.attention;
}

void TextContext::mtp_forward_core(const Tensor& ids, const Tensor& hidden, const Tensor& positions,
                                   const Tensor& rope_positions,
                                   ops::CausalAttentionExecutionEnvelope envelope,
                                   Tensor& mtp_hidden, Tensor* conditioning,
                                   const Tensor* input_embeddings) {
    if (batch_mtp_kv_ == nullptr) { throw std::runtime_error("MTP forward is not enabled"); }
    nvtx::ScopedRange forward_range(nvtx::Name::MtpForward, nvtx::Category::Mtp,
                                    static_cast<std::uint64_t>(ids.numel()));
    auto scratch_scope = work_.scope();
    if (mtp_hc()) {
        const std::int32_t tokens = ids.ne[0] * ids.ne[1];
        auto roots = workspace::mtp_hc_roots(work_, config_, tokens);
        mtp_hc_stem(ids, hidden, input_embeddings, roots);
        if (std::getenv("NINFER_SPEC_TRACE") != nullptr) {
            std::fprintf(stderr, "[spec-mtp] hc_stem done tokens=%d\n", tokens);
            std::fflush(stderr);
        }
        // task-57 P2d: the hc mixers take a [hidden, T] matrix view, but a decode-batch caller hands
        // a [hidden, width, batch] frame (the decode-batch entry point requires that shape). They
        // are the same bytes in the same order for a contiguous frame - and only batch == 1 makes
        // the two shapes literally equal, which is why the MTP batch=1 capture worked and the
        // alignment draft block's final hc_mix rejected batch >= 2 ("got ne=[2048,4,2], want
        // [2048,8,1]", T = width * batch). Flatten the view for the tail.
        Tensor hidden_flat = mtp_hidden.view({dimension(config_.hidden_size), tokens});
        mtp_hc_tail(roots, positions, rope_positions, envelope, hidden_flat, conditioning);
        return;
    }
    Tensor x;
    Tensor ah;
    mtp_forward_stem(ids, hidden, input_embeddings, x, ah);
    mtp_forward_tail(x, ah, positions, rope_positions, envelope, mtp_hidden);
    // The single-stream form's head input IS its conditioning; carrying it to `conditioning` keeps
    // the caller's AR loop uniform without changing a single value it produced before.
    if (conditioning != nullptr && conditioning->data != nullptr) {
        if (conditioning->numel() != mtp_hidden.numel() || !conditioning->is_contiguous()) {
            throw std::invalid_argument("MTP conditioning frame shape mismatch");
        }
        core::copy_bytes(conditioning->data, mtp_hidden.data, mtp_hidden.bytes(),
                         core::TransferDirection::DeviceToDevice, ctx_.stream);
    }
}

void TextContext::mtp_prefill_chunk(const Tensor& ids, const Tensor& hidden,
                                    const Tensor* input_embeddings, const Tensor& positions,
                                    const Tensor& rope_positions,
                                    ops::CausalAttentionExecutionEnvelope envelope,
                                    bool final_chunk, Tensor* final_hidden, Tensor* conditioning,
                                    Tensor* logits, Tensor* draft_token) {
    if (!mtp_kv_.valid()) { throw std::runtime_error("MTP prefill is not enabled"); }
    const int T = ids.ne[0];
    if (T <= 0 || static_cast<std::uint32_t>(T) > prefill_chunk_) {
        throw std::invalid_argument("MTP prefill chunk T must be in [1,prefill_chunk]");
    }
    nvtx::ScopedRange mtp_prefill_range(nvtx::Name::PrefillMtpChunk, nvtx::Category::Mtp,
                                        static_cast<std::uint64_t>(T));
    require_tensor_shape(ids, DType::I32, {T}, "MTP prefill ids");
    require_tensor_shape(hidden, DType::BF16, {dimension(mtp_frame_width()), T},
                         "MTP prefill hidden");
    require_tensor_shape(positions, DType::I32, {T}, "MTP prefill positions");
    if (rope_positions.dtype != DType::I32 || rope_positions.ne[0] != T ||
        (rope_positions.ne[1] != 1 && rope_positions.ne[1] != 3) || rope_positions.ne[2] != 1 ||
        rope_positions.ne[3] != 1 || !rope_positions.is_contiguous() ||
        rope_positions.data == nullptr) {
        throw std::invalid_argument("MTP prefill rope positions must be [T] or [T,3]");
    }
    if (final_chunk) {
        if (final_hidden == nullptr || logits == nullptr || draft_token == nullptr) {
            throw std::invalid_argument("MTP final prefill outputs are required");
        }
        require_tensor_shape(*final_hidden, DType::BF16, {dimension(config_.hidden_size), 1},
                             "MTP final prefill hidden");
        require_tensor_shape(*logits, DType::BF16, {dimension(config_.vocab_size), 1},
                             "MTP final prefill logits");
        require_tensor_shape(*draft_token, DType::I32, {1}, "MTP final prefill draft token");
    }

    cudaStream_t s     = ctx_.stream;
    auto scratch_scope = work_.scope();
    QsaPassBinding mtp_qsa;
    if (batch_mtp_kv_ != nullptr && batch_mtp_kv_->has_qsa()) {
        begin_mtp_qsa_single_pass(work_, config_, positions, T, s, mtp_qsa);
    }
    ScopedValue<const Tensor*> mtp_qsa_columns_binding(
        active_qsa_columns_, mtp_qsa.active ? &mtp_qsa.columns : nullptr);
    ScopedValue<const Tensor*> mtp_qsa_base_binding(active_qsa_base_positions_,
                                                    mtp_qsa.active ? &mtp_qsa.base : nullptr);
    ScopedValue<const Tensor*> mtp_qsa_offsets_binding(active_qsa_offsets_,
                                                       mtp_qsa.active ? &mtp_qsa.offsets : nullptr);
    ScopedValue<const Tensor*> mtp_qsa_source_binding(
        active_qsa_source_slots_, mtp_qsa.active ? &io_.backend_kv_table_row : nullptr);
    ScopedValue<const Tensor*> mtp_qsa_destination_binding(
        active_qsa_destination_slots_, mtp_qsa.active ? &io_.backend_kv_table_row : nullptr);
    const bool hc      = mtp_hc();
    // The draft component's gamma convention (MtpWeights::norm_unit_offset): plain for Qwen4-35B-A3B.
    const bool unit_norm = mtp_->norm_unit_offset;
    const auto width   = dimension(config_.hidden_size);
    const bool mtp_qsa_active =
        batch_mtp_kv_ != nullptr && batch_mtp_kv_->has_qsa() && mtp_->indexer.has_value();
    Tensor qsa_attention_all;
    if (mtp_qsa_active) {
        qsa_attention_all =
            work_.alloc(DType::BF16, {dimension(config_.attention->query_width()), T});
    }
    workspace::MtpHcTailColumn tail_column;
    Tensor x_last;
    Tensor ah_last;
    if (final_chunk) {
        if (hc) {
            tail_column = workspace::mtp_hc_tail_column(work_, config_);
        } else {
            x_last  = work_.alloc(DType::BF16, {width, 1});
            ah_last = work_.alloc(DType::BF16, {width, 1});
        }
    }

    // The KV bulk pass consumes the folded block input, so both forms share it: the draft mixer's
    // K/V pair is projected from the single 2560-wide stream, never from the four residual streams.
    const auto kv_bulk = [&](const Tensor& block_input) {
        if (mtp_qsa_active) {
            auto projection = workspace::mtp_attention_projection(work_, config_, T);
            Tensor q = projection.query.view({dimension(config_.attention->head_dim),
                                              dimension(config_.attention->num_attention_heads),
                                              T});
            Tensor k = projection.key.view({dimension(config_.attention->head_dim),
                                            dimension(config_.attention->num_key_value_heads), T});
            Tensor gate = projection.gate.view({dimension(config_.attention->head_dim),
                                                dimension(config_.attention->num_attention_heads),
                                                T});
            Tensor v = projection.value.view({dimension(config_.attention->head_dim),
                                              dimension(config_.attention->num_key_value_heads),
                                              T});
            Tensor q_flat = q.view({dimension(config_.attention->query_width()), T});
            Tensor gate_flat = gate.view({dimension(config_.attention->query_width()), T});
            Tensor k_flat = k.view({dimension(config_.attention->key_width()), T});
            Tensor v_flat = v.view({dimension(config_.attention->key_width()), T});
            mtp_projection(block_input, mtp_->projection, *config_.attention, q_flat, gate_flat,
                           k_flat, v_flat, work_, s);
            Tensor attention = mtp_qsa_attention(block_input, q_flat, gate_flat, k_flat, v_flat,
                                                 positions, rope_positions, envelope, T, 1);
            core::copy_bytes(qsa_attention_all.data, attention.data, qsa_attention_all.bytes(),
                             core::TransferDirection::DeviceToDevice, s);
            return;
        }
        Tensor k_flat = work_.alloc(DType::BF16, {dimension(config_.attention->key_width()), T});
        Tensor v_flat = work_.alloc(DType::BF16, {dimension(config_.attention->key_width()), T});
        mtp_kv_projection(block_input, mtp_->projection, *config_.attention, k_flat, v_flat, work_,
                          s);
        Tensor k = k_flat.view({dimension(config_.attention->head_dim),
                                dimension(config_.attention->num_key_value_heads), T});
        Tensor v = v_flat.view({dimension(config_.attention->head_dim),
                                dimension(config_.attention->num_key_value_heads), T});
        Tensor kn =
            work_.alloc(DType::BF16, {dimension(config_.attention->head_dim),
                                      dimension(config_.attention->num_key_value_heads), T});
        ops::rmsnorm(k, mtp_->key_norm, config_.rms_norm_eps, unit_norm, kn, s);
        text_rope(rope_positions, *config_.rope_parameters, kn, ctx_.execution_view());
        ops::kv_cache_append(kn, v, positions, mtp_kv_.layer_view(0), s);
    };

    {
        auto bulk_scope = work_.scope();
        if (hc) {
            auto roots = workspace::mtp_hc_roots(work_, config_, T);
            mtp_hc_stem(ids, hidden, input_embeddings, roots);
            kv_bulk(roots.input);
            if (final_chunk) {
                const std::size_t residual_column =
                    static_cast<std::size_t>(
                        dimension(config_.hc->stream_width(config_.hidden_size))) *
                    dtype_size(DType::BF16);
                const std::size_t hidden_column = static_cast<std::size_t>(width) *
                                                  dtype_size(DType::BF16);
                const std::size_t injection_column =
                    static_cast<std::size_t>(dimension(config_.hc->count)) * sizeof(float);
                core::copy_bytes(
                    tail_column.residual.data,
                    static_cast<const char*>(roots.residual.data) +
                        static_cast<std::size_t>(T - 1) * residual_column,
                    residual_column, core::TransferDirection::DeviceToDevice, s);
                core::copy_bytes(
                    tail_column.input.data,
                    static_cast<const char*>(roots.input.data) +
                        static_cast<std::size_t>(T - 1) * hidden_column,
                    hidden_column, core::TransferDirection::DeviceToDevice, s);
                core::copy_bytes(
                    tail_column.injection.data,
                    static_cast<const char*>(roots.injection.data) +
                        static_cast<std::size_t>(T - 1) * injection_column,
                    injection_column, core::TransferDirection::DeviceToDevice, s);
            }
        } else {
            Tensor x;
            Tensor ah;
            mtp_forward_stem(ids, hidden, input_embeddings, x, ah);
            kv_bulk(ah);
            if (final_chunk) {
                const std::size_t column_bytes = static_cast<std::size_t>(width) *
                                                 dtype_size(DType::BF16);
                const auto* x_src = static_cast<const unsigned char*>(x.data) +
                                    static_cast<std::size_t>(T - 1) * column_bytes;
                const auto* ah_src = static_cast<const unsigned char*>(ah.data) +
                                     static_cast<std::size_t>(T - 1) * column_bytes;
                // port (sm_89): the two slices are independent and share a stream, so one batch
                // submission replaces two. Both are sub-megabyte, which is where the submission cost
                // dominates the transfer.
                void* const       destinations[2] = {x_last.data, ah_last.data};
                const void* const sources[2]      = {x_src, ah_src};
                const std::size_t sizes[2]        = {column_bytes, column_bytes};
                cudaMemcpyAttributes attributes{};
                attributes.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
                attributes.flags          = 0;
                std::size_t attribute_index = 0;
                const auto submitted        = cudaMemcpyBatchAsync(destinations, sources, sizes, 2,
                                                                   &attributes, &attribute_index, 1, s);
                if (submitted != cudaSuccess) {
                    core::copy_bytes(x_last.data, x_src, column_bytes,
                                     core::TransferDirection::DeviceToDevice, s);
                    core::copy_bytes(ah_last.data, ah_src, column_bytes,
                                     core::TransferDirection::DeviceToDevice, s);
                }
            }
        }
    }

    if (final_chunk) {
        Tensor a;
        if (mtp_qsa_active) {
            a = qsa_attention_all
                    .view({dimension(config_.attention->head_dim),
                           dimension(config_.attention->num_attention_heads), T})
                    .slice(2, T - 1, 1);
        } else {
            const Tensor& column_input = hc ? tail_column.input : ah_last;
            Tensor q_flat =
                work_.alloc(DType::BF16, {dimension(config_.attention->query_width()), 1});
            Tensor gate_flat =
                work_.alloc(DType::BF16, {dimension(config_.attention->query_width()), 1});
            mtp_query_gate_projection(column_input, mtp_->projection, *config_.attention, q_flat,
                                      gate_flat, work_, s);
            Tensor q    = q_flat.view({dimension(config_.attention->head_dim),
                                       dimension(config_.attention->num_attention_heads), 1});
            Tensor gate = gate_flat.view({dimension(config_.attention->head_dim),
                                          dimension(config_.attention->num_attention_heads), 1});
            Tensor qn = work_.alloc(DType::BF16, {dimension(config_.attention->head_dim),
                                                  dimension(config_.attention->num_attention_heads),
                                                  1});
            ops::rmsnorm(q, mtp_->query_norm, config_.rms_norm_eps, unit_norm, qn, s);
            Tensor last_position = positions.slice(0, T - 1, 1);
            Tensor last_rope_position;
            if (rope_positions.ne[1] == 1) {
                last_rope_position = rope_positions.slice(0, T - 1, 1);
            } else {
                last_rope_position = work_.alloc(DType::I32, {1, 3});
                // port (sm_89): the three axes are one column of the [3, T] position tensor, so this
                // is a single pitched copy instead of three four-byte submissions.
                const auto* axes_base =
                    static_cast<const std::int32_t*>(rope_positions.data) + (T - 1);
                CUDA_CHECK(cudaMemcpy2DAsync(last_rope_position.data, sizeof(std::int32_t),
                                             axes_base,
                                             static_cast<std::size_t>(T) * sizeof(std::int32_t),
                                             sizeof(std::int32_t), 3, cudaMemcpyDeviceToDevice, s));
            }
            text_rope(last_rope_position, *config_.rope_parameters, qn, ctx_.execution_view());

            a = work_.alloc(DType::BF16, {dimension(config_.attention->head_dim),
                                          dimension(config_.attention->num_attention_heads), 1});
            ops::causal_softmax_attention_cached(
                qn, last_position,
                {dimension(config_.attention->head_dim),
                 dimension(config_.attention->num_attention_heads),
                 dimension(config_.attention->num_key_value_heads)},
                static_cast<float>(1.0 / std::sqrt(static_cast<double>(config_.attention->head_dim))),
                mtp_kv_.layer_view(0), envelope, work_, a, ctx_.execution_view());
            ops::sigmoid_mul(gate, a, s);
        }

        if (hc) {
            const auto streams = dimension(config_.hc->count);
            // Same [h, count, 1] view of the column buffers the beam copy above filled.
            Tensor residual   = tail_column.residual.view({width, streams, 1});
            Tensor normalized = tail_column.normalized.view({width, streams, 1});
            project(a.view({dimension(config_.attention->query_width()), 1}), mtp_->output,
                    tail_column.product, work_, s);
            ops::hc_combine_norm(residual, tail_column.product, tail_column.injection,
                                 mtp_->post_attention_norm.view({width, streams}),
                                 config_.rms_norm_eps, residual, normalized,
                                 ctx_.execution_view(), unit_norm);
            hc_mix(normalized, mtp_->post_attention_hc->block_form(), work_, tail_column.input,
                   tail_column.injection, ctx_.execution_view());
            CUDA_CHECK(cudaMemsetAsync(tail_column.product.data, 0, tail_column.product.bytes(), s));
            {
                auto post_mixer_scope = work_.scope();
                ffn(tail_column.input, mtp_->ffn, tail_column.product, {}, work_,
                    ctx_.execution_view(), true);
            }
            ops::hc_combine_norm(residual, tail_column.product, tail_column.injection,
                                 mtp_->final_norm.view({width, streams}), config_.rms_norm_eps,
                                 residual, normalized, ctx_.execution_view(), unit_norm);
            hc_mix(normalized, mtp_->final_hc->final_form(), work_, *final_hidden,
                   ctx_.execution_view());
            if (conditioning != nullptr && conditioning->data != nullptr) {
                if (conditioning->numel() != tail_column.residual.numel()) {
                    throw std::invalid_argument("MTP conditioning frame shape mismatch");
                }
                core::copy_bytes(conditioning->data, tail_column.residual.data,
                                 tail_column.residual.bytes(),
                                 core::TransferDirection::DeviceToDevice, s);
            }
        } else {
            Tensor o = work_.alloc(DType::BF16, {width, 1});
            project(a.view({dimension(config_.attention->query_width()), 1}), mtp_->output, o,
                    work_, s);
            ops::residual_add(o, x_last, s);

            Tensor mh = work_.alloc(DType::BF16, {width, 1});
            ops::rmsnorm(x_last, mtp_->post_attention_norm, config_.rms_norm_eps, true, mh, s);
            {
                auto post_mixer_scope = work_.scope();
                ffn(mh, mtp_->ffn, x_last, {}, work_, ctx_.execution_view(), true);
            }
            ops::rmsnorm(x_last, mtp_->final_norm, config_.rms_norm_eps, true, *final_hidden, s);
        }
        proposal_argmax(*final_hidden, *logits, *draft_token);
    }
}

void TextContext::proposal_argmax(const Tensor& hidden, Tensor& logits, Tensor& proposal_tokens,
                                  ops::SamplingMask mask) {
    static const bool spec_trace = std::getenv("NINFER_SPEC_TRACE") != nullptr;
    if (spec_trace) {
        std::fprintf(stderr, "[spec-mtp] proposal_argmax enter T=%lld maskword=%d\n",
                     static_cast<long long>(hidden.ne[1]), mask.words != nullptr ? 1 : 0);
        std::fflush(stderr);
    }
    auto proposal_scope = work_.scope();
    const int T         = hidden.ne[1];
    require_tensor_shape(hidden, DType::BF16, {dimension(config_.hidden_size), T},
                         "proposal hidden");
    require_tensor_shape(proposal_tokens, DType::I32, {T}, "proposal tokens");
    require_tensor_window(logits, DType::BF16, dimension(config_.vocab_size), T, "proposal logits");
    nvtx::ScopedRange proposal_range(nvtx::Name::MtpProposal, nvtx::Category::Mtp,
                                     static_cast<std::uint64_t>(T));
    const auto token_domain = dimension(parameters_.model.resources().public_token_count);
    if (mask.words != nullptr) {
        // Constrained request: the proposal must respect the same bitmap the verifier applies, or
        // every draft is rejected and the speculative round only costs time. The sampling op
        // excludes forbidden rows before its greedy argmax, and it is fed one config per proposal
        // position so each position uses its own bitmap. The remapped proposal head is not used
        // here because its ids live in a reduced domain and the bitmap is over the public
        // vocabulary.
        Tensor output_logits = matrix_window(logits, T);
        project(hidden, *lm_head_, output_logits, work_, ctx_.stream);
        std::vector<ops::SamplingConfig> configs(static_cast<std::size_t>(T));
        for (int t = 0; t < T; ++t) {
            configs[static_cast<std::size_t>(t)].temperature = 0.0f; // greedy
            configs[static_cast<std::size_t>(t)].mask =
                ops::SamplingMask{mask.words + static_cast<std::ptrdiff_t>(t) * mask.stride,
                                  mask.stride};
        }
        const auto config_bytes = sizeof(ops::SamplingConfig) * static_cast<std::size_t>(T);
        auto config_span        = work_.alloc_bytes(config_bytes);
        core::copy_bytes(config_span.data, configs.data(), config_bytes,
                         core::TransferDirection::HostToDevice, ctx_.stream);
        std::vector<std::int32_t> positions(static_cast<std::size_t>(T));
        for (int t = 0; t < T; ++t) { positions[static_cast<std::size_t>(t)] = t; }
        Tensor position_tensor = work_.alloc(DType::I32, {T});
        core::copy_bytes(position_tensor.data, positions.data(),
                         sizeof(std::int32_t) * static_cast<std::size_t>(T),
                         core::TransferDirection::HostToDevice, ctx_.stream);
        ops::sample(output_logits, proposal_tokens, token_domain,
                    static_cast<const ops::SamplingConfig*>(config_span.data), position_tensor,
                    ops::kSamplePurposeDecode, work_, ctx_.stream);
        return;
    }
    if (mtp_tier0_active_ && tier0_head_ != nullptr) {
        Tensor proposal_logits = work_.alloc(DType::BF16, {tier0_n_, T});
        project(hidden, *tier0_head_, proposal_logits, work_, ctx_.stream);
        ops::argmax(proposal_logits, proposal_tokens, tier0_n_, ctx_.stream);
        return;
    }
    if (proposal_head_ != nullptr) {
        if (spec_trace) { std::fprintf(stderr, "[spec-mtp] proposal head path\n"); std::fflush(stderr); }
        Tensor proposal_logits = work_.alloc(DType::BF16, {proposal_head_n_, T});
        project(hidden, *proposal_head_, proposal_logits, work_, ctx_.stream);
        if (spec_trace) { std::fprintf(stderr, "[spec-mtp] proposal project done\n"); std::fflush(stderr); }
        ops::argmax(proposal_logits, proposal_tokens,
                    proposal_head_ids_
                        ? proposal_head_n_
                        : dimension(parameters_.model.resources().public_token_count),
                    ctx_.stream);
        if (proposal_head_ids_ != nullptr) {
            ops::proposal_remap_token_ids(proposal_tokens, proposal_head_ids_, proposal_head_n_,
                                          ctx_.stream);
        }
    } else {
        if (spec_trace) { std::fprintf(stderr, "[spec-mtp] proposal output_head path\n"); std::fflush(stderr); }
        Tensor output_logits = matrix_window(logits, T);
        project(hidden, mtp_->output_head, output_logits, work_, ctx_.stream);
        if (spec_trace) { std::fprintf(stderr, "[spec-mtp] proposal project done\n"); std::fflush(stderr); }
        ops::argmax(output_logits, proposal_tokens,
                    dimension(parameters_.model.resources().public_token_count), ctx_.stream);
        if (spec_trace) { std::fprintf(stderr, "[spec-mtp] proposal argmax done\n"); std::fflush(stderr); }
    }
}

void TextContext::mtp_forward_batch(const Tensor& ids, const Tensor& hidden,
                                    const Tensor& positions,
                                    ops::CausalAttentionExecutionEnvelope envelope,
                                    Tensor& mtp_hidden, int logits_column, Tensor* logits,
                                    Tensor* draft_token, const Tensor* explicit_rope_positions,
                                    const Tensor* input_embeddings, Tensor* conditioning) {
    if (batch_mtp_kv_ == nullptr) { throw std::runtime_error("MTP forward is not enabled"); }
    const int T = ids.ne[0];
    if (T <= 0 || static_cast<std::uint32_t>(T) > prefill_chunk_) {
        throw std::invalid_argument("MTP batch T must be in [1,prefill_chunk]");
    }
    require_tensor_shape(ids, DType::I32, {T}, "MTP ids");
    require_tensor_shape(positions, DType::I32, {T}, "MTP positions");
    require_tensor_shape(hidden, DType::BF16, {dimension(mtp_frame_width()), T}, "MTP hidden");
    require_tensor_shape(mtp_hidden, DType::BF16, {dimension(config_.hidden_size), T},
                         "MTP output hidden");
    if (conditioning != nullptr && conditioning->data != nullptr) {
        require_tensor_shape(*conditioning, DType::BF16, {dimension(mtp_frame_width()), T},
                             "MTP conditioning");
    }
    if (logits_column >= T) { throw std::invalid_argument("MTP logits column out of range"); }
    if (logits_column >= 0) {
        if (logits == nullptr || draft_token == nullptr) {
            throw std::invalid_argument("MTP logits and draft_token outputs are required");
        }
        require_tensor_shape(*logits, DType::BF16, {dimension(config_.vocab_size), 1},
                             "MTP logits");
        require_tensor_shape(*draft_token, DType::I32, {1}, "MTP draft token");
    }

    auto position_scope = work_.scope();
    Tensor generated_rope_positions;
    const Tensor* rope_positions = explicit_rope_positions;
    if (rope_positions == nullptr) {
        generated_rope_positions = work_.alloc(DType::I32, {T});
        ops::offset_i32_positions(positions, io_.rope_delta, generated_rope_positions, ctx_.stream);
        rope_positions = &generated_rope_positions;
    } else if (rope_positions->dtype != DType::I32 || rope_positions->ne[0] != T ||
               (rope_positions->ne[1] != 1 && rope_positions->ne[1] != 3) ||
               rope_positions->ne[2] != 1 || rope_positions->ne[3] != 1 ||
               !rope_positions->is_contiguous() || rope_positions->data == nullptr) {
        throw std::invalid_argument("MTP explicit rope positions must be [T] or [T,3]");
    }
    QsaPassBinding mtp_qsa;
    if (batch_mtp_kv_ != nullptr && batch_mtp_kv_->has_qsa()) {
        begin_mtp_qsa_single_pass(work_, config_, positions, T, ctx_.stream, mtp_qsa);
    }
    ScopedValue<const Tensor*> mtp_qsa_columns_binding(
        active_qsa_columns_, mtp_qsa.active ? &mtp_qsa.columns : nullptr);
    ScopedValue<const Tensor*> mtp_qsa_base_binding(active_qsa_base_positions_,
                                                    mtp_qsa.active ? &mtp_qsa.base : nullptr);
    ScopedValue<const Tensor*> mtp_qsa_offsets_binding(active_qsa_offsets_,
                                                       mtp_qsa.active ? &mtp_qsa.offsets : nullptr);
    ScopedValue<const Tensor*> mtp_qsa_source_binding(
        active_qsa_source_slots_, mtp_qsa.active ? &io_.backend_kv_table_row : nullptr);
    ScopedValue<const Tensor*> mtp_qsa_destination_binding(
        active_qsa_destination_slots_, mtp_qsa.active ? &io_.backend_kv_table_row : nullptr);
    mtp_forward_core(ids, hidden, positions, *rope_positions, envelope, mtp_hidden, conditioning,
                     input_embeddings);

    if (logits_column >= 0) {
        auto logits_scope = work_.scope();
        Tensor col        = mtp_hidden.slice(1, logits_column, 1);
        proposal_argmax(col, *logits, *draft_token);
    }
}

void TextContext::mtp_forward_ar_step(const Tensor& token, const Tensor& previous_hidden,
                                      const Tensor& position,
                                      ops::CausalAttentionExecutionEnvelope envelope,
                                      Tensor& mtp_hidden, Tensor& logits, Tensor& draft_token,
                                      ops::SamplingMask mask, Tensor* conditioning) {
    if (batch_mtp_kv_ == nullptr) { throw std::runtime_error("MTP forward is not enabled"); }
    require_tensor_shape(token, DType::I32, {1}, "MTP AR token");
    require_tensor_shape(position, DType::I32, {1}, "MTP AR position");
    require_tensor_shape(previous_hidden, DType::BF16, {dimension(mtp_frame_width()), 1},
                         "MTP AR previous hidden");
    require_tensor_shape(mtp_hidden, DType::BF16, {dimension(config_.hidden_size), 1},
                         "MTP AR output hidden");
    require_tensor_shape(logits, DType::BF16, {dimension(config_.vocab_size), 1}, "MTP AR logits");
    require_tensor_shape(draft_token, DType::I32, {1}, "MTP AR draft token");
    if (conditioning != nullptr && conditioning->data != nullptr) {
        require_tensor_shape(*conditioning, DType::BF16, {dimension(mtp_frame_width()), 1},
                             "MTP AR conditioning");
    }

    auto position_scope  = work_.scope();
    Tensor rope_position = work_.alloc(DType::I32, {1});
    ops::offset_i32_positions(position, io_.rope_delta, rope_position, ctx_.stream);
    QsaPassBinding mtp_qsa;
    if (batch_mtp_kv_ != nullptr && batch_mtp_kv_->has_qsa()) {
        begin_mtp_qsa_single_pass(work_, config_, position, 1, ctx_.stream, mtp_qsa);
    }
    ScopedValue<const Tensor*> mtp_qsa_columns_binding(
        active_qsa_columns_, mtp_qsa.active ? &mtp_qsa.columns : nullptr);
    ScopedValue<const Tensor*> mtp_qsa_base_binding(active_qsa_base_positions_,
                                                    mtp_qsa.active ? &mtp_qsa.base : nullptr);
    ScopedValue<const Tensor*> mtp_qsa_offsets_binding(active_qsa_offsets_,
                                                       mtp_qsa.active ? &mtp_qsa.offsets : nullptr);
    ScopedValue<const Tensor*> mtp_qsa_source_binding(
        active_qsa_source_slots_, mtp_qsa.active ? &io_.backend_kv_table_row : nullptr);
    ScopedValue<const Tensor*> mtp_qsa_destination_binding(
        active_qsa_destination_slots_, mtp_qsa.active ? &io_.backend_kv_table_row : nullptr);
    mtp_forward_core(token, previous_hidden, position, rope_position, envelope, mtp_hidden,
                     conditioning, nullptr);
    auto logits_scope = work_.scope();
    proposal_argmax(mtp_hidden, logits, draft_token, mask);
}

void TextContext::ordinary_decode_batch(const Tensor& ids, std::span<const std::int32_t> host_ids,
                                        std::span<const std::int32_t> host_cache_positions,
                                        std::span<const std::int32_t> host_kv_table_rows,
                                        const Tensor& cache_positions,
                                        const Tensor& rope_positions, const Tensor& kv_table_rows,
                                        const Tensor& linear_state_source_slots,
                                        const Tensor& linear_state_destination_slots,
                                        ops::CausalAttentionExecutionEnvelope envelope,
                                        Tensor& hidden, Tensor& logits,
                                        const Tensor* loop_cd_flags) {
    const std::int32_t batch = ids.ne[0];
    if (batch <= 0 || batch > static_cast<std::int32_t>(kMaximumConcurrency)) {
        throw std::invalid_argument("ordinary decode batch size must be in [1,8]");
    }
    require_tensor_shape(ids, DType::I32, {batch}, "ordinary decode ids");
    require_tensor_shape(cache_positions, DType::I32, {batch}, "ordinary decode cache positions");
    if (host_cache_positions.size() < static_cast<std::size_t>(batch)) {
        throw std::invalid_argument("ordinary decode host cache positions are short");
    }
    if (host_kv_table_rows.size() < static_cast<std::size_t>(batch)) {
        throw std::invalid_argument("ordinary decode host KV table rows are short");
    }
    require_tensor_shape(rope_positions, DType::I32, {batch}, "ordinary decode RoPE positions");
    require_tensor_shape(kv_table_rows, DType::I32, {batch}, "ordinary decode KV rows");
    require_tensor_shape(linear_state_source_slots, DType::I32, {batch},
                         "ordinary decode Linear Attention source slots");
    require_tensor_shape(linear_state_destination_slots, DType::I32, {batch},
                         "ordinary decode Linear Attention destination slots");
    require_tensor_shape(hidden, DType::BF16, {dimension(mtp_frame_width()), batch},
                         "ordinary decode hidden");
    require_tensor_shape(logits, DType::BF16, {dimension(config_.vocab_size), batch},
                         "ordinary decode logits");
    if (loop_cd_flags != nullptr) {
        require_tensor_shape(*loop_cd_flags, DType::FP32, {batch}, "ordinary decode loop CD flags");
    }

    cudaStream_t stream = ctx_.stream;
    work_.reset();
    // port (sm_89): the token outside its 48 layers. `[phase] model` and `[layer] x 48` differ by
    // twelve to twenty-two milliseconds and subtraction could not name it - PLE's nominal seven to
    // eleven milliseconds turned out to be worth at most two to four, so the remainder was being
    // measured by arithmetic that did not hold. These six stamps are the direct answer: the embedding
    // lookup, the PLE window open, the layers, the PLE close, the final mixer and norm, and the
    // 248 k-row output projection. All six are host submit times, which is the quantity this path is
    // bound by (host_submit equals gpu_span), and the PLE open is the one that blocks.
    static const bool token_timing = probe_env("NINFER_STAGE_TIMING") != nullptr;
    const auto token_begin          = std::chrono::steady_clock::now();
    auto token_embed  = token_begin;
    auto token_ple    = token_begin;
    auto token_layers = token_begin;
    auto token_close  = token_begin;
    auto token_final  = token_begin;
    auto token_head   = token_begin;
    {
        ScopedPositions cache_binding(active_cache_positions_, cache_positions);
        ScopedValue<std::span<const std::int32_t>> qsa_positions_host_binding(
            active_qsa_positions_host_, host_cache_positions);
        ScopedValue<std::span<const std::int32_t>> qsa_table_rows_host_binding(
            active_qsa_table_rows_host_, host_kv_table_rows);
        ScopedPositions rope_binding(active_rope_positions_, rope_positions);
        ScopedEnvelope envelope_binding(active_causal_attention_envelope_, envelope);
        ScopedValue<const Tensor*> kv_binding(active_kv_table_rows_, &kv_table_rows);
        ScopedValue<const Tensor*> source_binding(active_linear_state_source_slots_,
                                                  &linear_state_source_slots);
        ScopedValue<const Tensor*> destination_binding(active_linear_state_destination_slots_,
                                                       &linear_state_destination_slots);
        ScopedValue<const Tensor*> loop_flags_binding(active_loop_cd_flags_, loop_cd_flags);
        ScopedValue<std::int32_t> batch_binding(active_sequence_batch_, batch);
        ScopedValue<std::int32_t> width_binding(active_sequence_width_, 1);

        Tensor x = work_.alloc(DType::BF16, {dimension(config_.hidden_size), batch});
        ops::embedding(ids, *embed_, x, stream);
        token_embed = std::chrono::steady_clock::now();
        PlePassWindow ple_window(ple_, ctx_.execution_view());
        if (ple_) {
            // One window for the whole decode row set: width 1, one lane per row. A single-row pass
            // keeps the lane set_ple_lane names; a multi-row one names each row's lane from the
            // ingress, which is the same shape the merged prefill window uses - so every row keeps
            // its own nine-column history and no row can read another's. Nothing about the layer
            // math changes with the row count, which is why N rows and N single-row passes agree.
            if (batch != 1 &&
                ple_lanes_.size() < static_cast<std::size_t>(batch)) {
                throw std::invalid_argument(
                    "text: a multi-row decode needs each row's PLE lane on the Host");
            }
            std::array<std::int32_t, kMaximumConcurrency> tokens{};
            // port (sm_89): the ids are already on the Host - they came with this step's ingress - so
            // there is nothing to read back. The device copy that used to be here forced a full
            // cudaStreamSynchronize on every token, which paced the host to one step (the PLE window
            // pool was the other half of that limit; it now holds four).
            if (static_cast<std::size_t>(batch) > host_ids.size()) {
                throw std::invalid_argument("text: the Host did not supply this step's token ids");
            }
            for (std::int32_t row = 0; row < batch; ++row) {
                tokens[static_cast<std::size_t>(row)] = host_ids[static_cast<std::size_t>(row)];
            }
            std::array<std::int32_t, kMaximumConcurrency> lanes{};
            std::array<std::uint32_t, kMaximumConcurrency> live{};
            for (std::int32_t row = 0; row < batch; ++row) {
                lanes[static_cast<std::size_t>(row)] =
                    batch == 1 ? ple_lane_ : ple_lanes_[static_cast<std::size_t>(row)];
                live[static_cast<std::size_t>(row)] = 1;
            }
            const ple::PleStepWindow window{
                .ids           = std::span<const std::int32_t>(tokens.data(), batch),
                .slots         = std::span<const std::int32_t>(lanes.data(), batch),
                .valid_columns = std::span<const std::uint32_t>(live.data(), batch),
                .tokens        = 1};
            // Ledger 122 already lets a prefill chunk open its window and walk away; a decode
            // window is one column, but the same opportunity is there: nothing between here and
            // the first PLE block reads the window, and the wait for its upload is the largest
            // single Host pause of a decode token. Opening without the wait lets the preparation
            // worker, its prefetcher and the upload run under the work that precedes that block;
            // the first `apply` (or `end`) still waits for what is left, so a window is never
            // read early. NINFER_PLE_DEFER=0 restores the synchronous open for A/B.
            static const bool ple_defer = [] {
                const char* value = probe_env("NINFER_PLE_DEFER");
                return value == nullptr || value[0] != '0';
            }();
            if (ple_window_preset()) {
                // The engine staged this window on the Host side of the graph boundary (Strata
                // `ple_stage_token`): a captured body cannot begin a window, so it only reads this
                // one. close_window is harmless without the marker: `opened` was never called.
            } else {
                ple_->stage().begin(window, ctx_.execution_view(), ple_defer);
                // `opened(..., false)` keeps the abort guard armed: this pass owns the window and
                // close_window() ends it (ending a deferred window awaits what is left).
                ple_window.opened(1, false);
            }
            token_ple = std::chrono::steady_clock::now();
        }
        // A decode column is one token, so the pass's live-column count is the pool's row of ones
        // and the record base is the row's own position; both stay device tensors, which keeps the
        // captured traversal replayable without a host read.
        QsaPassBinding qsa;
        begin_qsa_pass(work_, config_, batch, qsa);
        if (qsa.active) {
            const Tensor ones = batch_text_kv_->qsa_decode_columns(batch);
            core::copy_bytes(qsa.columns.data, ones.data, qsa.columns.bytes(),
                             core::TransferDirection::DeviceToDevice, stream);
            core::copy_bytes(qsa.base.data, cache_positions.data, qsa.base.bytes(),
                             core::TransferDirection::DeviceToDevice, stream);
            zero_i32(qsa.offsets, stream);
        }
        ScopedValue<const Tensor*> qsa_columns_binding(active_qsa_columns_,
                                                       qsa.active ? &qsa.columns : nullptr);
        ScopedValue<const Tensor*> qsa_base_binding(active_qsa_base_positions_,
                                                    qsa.active ? &qsa.base : nullptr);
        ScopedValue<const Tensor*> qsa_offsets_binding(active_qsa_offsets_,
                                                       qsa.active ? &qsa.offsets : nullptr);
        NullTap tap;
        run_layers(x, Phase::Verify, tap);
        token_layers = std::chrono::steady_clock::now();
        ple_window.close();
        token_close = std::chrono::steady_clock::now();
        // The frame the caller keeps is the MTP conditioning feature. With four residual streams that
        // is the pre-final-mixer residual (the head's 2560-wide sample cannot be inverted into it),
        // so the sample is computed into a scratch tensor for the logits and the residual is copied
        // out. Without streams the two are the same tensor and nothing moves.
        const bool streams = mtp_frame_width() != config_.hidden_size;
        Tensor sample      = streams ? work_.alloc(DType::BF16,
                                                    {dimension(config_.hidden_size), batch})
                                     : hidden;
        final_hidden(x, sample, batch);
        token_final = std::chrono::steady_clock::now();
        if (streams) {
            const Tensor residual = hc_.residual.view({dimension(mtp_frame_width()), batch});
            core::copy_bytes(hidden.data, residual.data, residual.bytes(),
                             core::TransferDirection::DeviceToDevice, stream);
        }
        // Q67: zero-weight scratch rows for the row-independent output projection. The class width
        // is the compiled shape; the extra rows read zero hidden and their logits are never sampled.
        // This is deliberately the first absorption site, not the whole batch: attention and the
        // recurrent state still run at the real width until the batch container owns scratch KV and
        // state rows (S1). Off by default, and real rows are copied, so values are unchanged.
        static const bool pad_class = [] {
            const char* value = probe_env("NINFER_PAD_CLASS");
            return value != nullptr && *value != '\0' && std::strtol(value, nullptr, 10) != 0;
        }();
        const std::int32_t width = pad_class ? decode_class_for(batch) : batch;
        if (width > batch) {
            Tensor padded_hidden = work_.alloc(DType::BF16, {dimension(config_.hidden_size), width});
            CUDA_CHECK(cudaMemsetAsync(padded_hidden.data, 0, padded_hidden.bytes(), stream));
            CUDA_CHECK(cudaMemcpy2DAsync(padded_hidden.data, padded_hidden.nb[1], sample.data,
                                         sample.nb[1], sample.bytes() / static_cast<std::size_t>(batch),
                                         static_cast<std::size_t>(batch), cudaMemcpyDeviceToDevice,
                                         stream));
            Tensor padded_logits = work_.alloc(DType::BF16, {dimension(config_.vocab_size), width});
            project(padded_hidden, *lm_head_, padded_logits, work_, stream);
            CUDA_CHECK(cudaMemcpy2DAsync(logits.data, logits.nb[1], padded_logits.data,
                                         padded_logits.nb[1],
                                         logits.bytes() / static_cast<std::size_t>(batch),
                                         static_cast<std::size_t>(batch), cudaMemcpyDeviceToDevice,
                                         stream));
        } else {
            project(sample, *lm_head_, logits, work_, stream);
        }
        token_head = std::chrono::steady_clock::now();
        if (token_timing) {
            static double sum[6] = {};
            static std::uint64_t tokens_seen = 0;
            const auto ms = [](auto from, auto to) {
                return std::chrono::duration<double, std::milli>(to - from).count();
            };
            sum[0] += ms(token_begin, token_embed);
            sum[1] += ms(token_embed, token_ple);
            sum[2] += ms(token_ple, token_layers);
            sum[3] += ms(token_layers, token_close);
            sum[4] += ms(token_close, token_final);
            sum[5] += ms(token_final, token_head);
            if (++tokens_seen % 8 == 0) {
                std::fprintf(stderr,
                             "[tok] %.2f ms/token (embed %.2f | ple_open %.2f | layers %.2f | "
                             "ple_close %.2f | final %.2f | head %.2f)\n",
                             sum[0] / 8.0 + sum[1] / 8.0 + sum[2] / 8.0 + sum[3] / 8.0 +
                                 sum[4] / 8.0 + sum[5] / 8.0,
                             sum[0] / 8.0, sum[1] / 8.0, sum[2] / 8.0, sum[3] / 8.0,
                             sum[4] / 8.0, sum[5] / 8.0);
                std::fflush(stderr);
                for (double& value : sum) { value = 0.0; }
            }
        }
    }
    work_.reset();
}

template <class Tap>
void TextContext::target_verify_batch_impl(const Tensor& ids, const Tensor& cache_positions,
                                           const Tensor& rope_positions,
                                           const Tensor& valid_columns, const Tensor& kv_table_rows,
                                           const Tensor& linear_state_source_slots,
                                           std::span<const std::int32_t> ple_slots,
                                           ops::CausalAttentionExecutionEnvelope envelope,
                                           Tensor& hidden, Tensor& logits, Tensor& target_tokens,
                                           Tap& tap,
                                           std::span<const ops::SamplingMask> row_masks,
                                           std::int32_t mask_positions,
                                           std::span<const std::int32_t> host_cache_positions,
                                           std::span<const std::int32_t> host_valid_columns,
                                           std::span<const std::int32_t> host_table_rows,
                                           const Tensor* linear_state_destination_slots,
                                           const Tensor* loop_cd_flags) {
    // P0 (task-57): the whole verify rectangle is a wide multi-column phase. Keep its expert
    // FFN on the split path instead of the fixed host-leg partition (which is fast only for the
    // one-token k1 decode step). Load-bearing for ordinary C=4 decode too: its columns match a
    // k=3 verify, so the phase flag (not the column count) is the discriminator.
    ::VerificationPassScope verification_scope;
    const std::int32_t width = ids.ne[0];
    const std::int32_t batch = ids.ne[1];
    if (width <= 0 || width > static_cast<std::int32_t>(kDFlashDecodeMaximumWidth) || batch <= 0 ||
        batch > static_cast<std::int32_t>(kMaximumConcurrency)) {
        throw std::invalid_argument("target verify batch shape is outside the supported domain");
    }
    const std::int32_t columns = width * batch;
    require_tensor_shape(ids, DType::I32, {width, batch}, "target verify batch ids");
    require_tensor_shape(cache_positions, DType::I32, {width, batch},
                         "target verify batch cache positions");
    require_tensor_shape(rope_positions, DType::I32, {width, batch},
                         "target verify batch RoPE positions");
    require_tensor_shape(valid_columns, DType::I32, {batch}, "target verify batch valid columns");
    require_tensor_shape(kv_table_rows, DType::I32, {batch}, "target verify batch KV rows");
    require_tensor_shape(linear_state_source_slots, DType::I32, {batch},
                         "target verify batch Linear Attention slots");
    require_tensor_shape(hidden, DType::BF16, {dimension(mtp_frame_width()), width, batch},
                         "target verify batch hidden");
    require_tensor_shape(logits, DType::BF16, {dimension(config_.vocab_size), width, batch},
                         "target verify batch logits");
    require_tensor_shape(target_tokens, DType::I32, {width, batch}, "target verify batch tokens");
    if (linear_state_destination_slots != nullptr) {
        require_tensor_shape(*linear_state_destination_slots, DType::I32, {batch},
                             "target verify batch destination slots");
    }
    if (loop_cd_flags != nullptr) {
        // One flag per flat column of the verify rectangle, in the x/ids column order: x is
        // {width, batch} with ne[0] = width fastest, so flat column b*width + t is (row b, draft
        // position t) - the same order as flat_ids, the PLE window and the sampling bitmap.
        if (loop_cd_flags->dtype != DType::FP32 || !loop_cd_flags->is_contiguous() ||
            loop_cd_flags->numel() < columns) {
            throw std::invalid_argument(
                "target verify batch loop CD flags must be contiguous FP32 over every column");
        }
    }
    // Loop pass >= 1 derives its state slots from this pass's base bindings (base + pass *
    // base_slots). The verify rectangle never updates the base state in place for GDN (it records
    // for replay), so without an explicit destination the read slots double as the base.
    const bool loop_active = ninfer::loop::loop_adapter().loaded() &&
                             !ninfer::loop::loop_adapter_bypass();
    const Tensor* effective_destination =
        linear_state_destination_slots != nullptr
            ? linear_state_destination_slots
            : (loop_active ? &linear_state_source_slots : nullptr);

    cudaStream_t stream = ctx_.stream;
    work_.reset();
    {
        ScopedPositions cache_binding(active_cache_positions_, cache_positions);
        ScopedPositions rope_binding(active_rope_positions_, rope_positions);
        ScopedEnvelope envelope_binding(active_causal_attention_envelope_, envelope);
        ScopedValue<const Tensor*> kv_binding(active_kv_table_rows_, &kv_table_rows);
        ScopedValue<const Tensor*> state_binding(active_linear_state_source_slots_,
                                                 &linear_state_source_slots);
        std::optional<ScopedValue<const Tensor*>> destination_binding;
        if (effective_destination != nullptr) {
            destination_binding.emplace(active_linear_state_destination_slots_,
                                        effective_destination);
        }
        ScopedValue<const Tensor*> loop_flags_binding(active_loop_cd_flags_, loop_cd_flags);
        ScopedValue<const Tensor*> valid_binding(active_valid_columns_, &valid_columns);
        // P4.2d: the captured verify must not read its QSA metadata back. When the caller supplies
        // the Host mirrors (speculative verify rectangles do), the streamed host-tier prepare takes
        // its host-metadata branch instead of the D2H + stream-synchronise fallback.
        // Only the captured body uses the Host mirrors: an eager verify keeps its existing
        // device-readback path (and its demand-branch behaviour is unchanged).
        const bool use_host_qsa_metadata = window_capture();
        ScopedValue<std::span<const std::int32_t>> qsa_positions_host_binding(
            active_qsa_positions_host_,
            use_host_qsa_metadata ? host_cache_positions : std::span<const std::int32_t>{});
        ScopedValue<std::span<const std::int32_t>> qsa_valid_host_binding(
            active_valid_columns_host_,
            use_host_qsa_metadata ? host_valid_columns : std::span<const std::int32_t>{});
        ScopedValue<std::span<const std::int32_t>> qsa_table_rows_host_binding(
            active_qsa_table_rows_host_,
            use_host_qsa_metadata ? host_table_rows : std::span<const std::int32_t>{});
        ScopedValue<std::int32_t> batch_binding(active_sequence_batch_, batch);
        ScopedValue<std::int32_t> width_binding(active_sequence_width_, width);

        Tensor x        = work_.alloc(DType::BF16, {dimension(config_.hidden_size), columns});
        Tensor flat_ids = ids.view({columns});
        ops::embedding(flat_ids, *embed_, x, stream);
        PlePassWindow ple_window(ple_, ctx_.execution_view());
        // The verify rectangle's metadata is the pass's own: its live columns are `valid_columns`,
        // its record base is each row's first position, and the record offset is zero.
        QsaPassBinding qsa;
        begin_qsa_pass(work_, config_, batch, qsa);
        if (qsa.active) {
            copy_first_row(cache_positions, qsa.base, stream);
            zero_i32(qsa.offsets, stream);
        }
        ScopedValue<const Tensor*> qsa_columns_binding(
            active_qsa_columns_, qsa.active ? &valid_columns : nullptr);
        ScopedValue<const Tensor*> qsa_base_binding(active_qsa_base_positions_,
                                                    qsa.active ? &qsa.base : nullptr);
        ScopedValue<const Tensor*> qsa_offsets_binding(active_qsa_offsets_,
                                                       qsa.active ? &qsa.offsets : nullptr);
        // An indexed layer reads its raw-key tail from the sequence's state slot and publishes the
        // tail of this rectangle's live prefix back into the SAME slot: QSA has no record form of
        // its own (unlike the GDN conv plane, whose verify pass writes records and lets the fold
        // commit the accepted prefix), so the rectangle's slot binding is source == destination.
        // `qsa_tail_extract` admits exactly that alias and reads the original source words, so the
        // pass neither needs a second slot nor leaves the pool half-written. Without this binding
        // the verify rectangle fell through to `*active_qsa_destination_slots_` - a null pointer,
        // since the MTP verifier binds only the GDN source slots - and the first indexed layer
        // crashed on the metadata check in `qsa_mix`.
        ScopedValue<const Tensor*> qsa_source_binding(active_qsa_source_slots_,
                                                      qsa.active ? &linear_state_source_slots
                                                                 : nullptr);
        ScopedValue<const Tensor*> qsa_destination_binding(
            active_qsa_destination_slots_, qsa.active ? &linear_state_source_slots : nullptr);
        if (ple_) {
            if (ple_window_preset()) {
                // P4.2d: the speculative whole-token graph stages its verify window on the Host side
                // of the graph boundary (engine: stage_ple_verify_window). A captured body cannot
                // read ids back or begin a window, so it only marks its local pass-level state; the
                // engine opened the window (deferred) before the launch.
                ple_window.opened(width, true);
            } else {
            // PLE for a verify rectangle. The window holds EVERY candidate column - the verifier
            // needs each one's logits, so each one's embedding must be gathered - but only the
            // accepted prefix may advance the nine-column history, and that prefix is published
            // after the verifier runs. The window is therefore left open: the layers apply here,
            // and `commit_verify(accepted)` (target_accept) commits each block by the accepted
            // columns and closes it.
            //
            // The hash reads Host ids, and a window names each row's slot and live columns, so the
            // rectangle's ids, its per-row lane (the identity the Program already assigns per
            // resident sequence) and its live columns are copied back once. The flat layout is
            // row-major by sequence (`b*width + t`), which is the layout both the embedding above
            // and the window name.
            if (ple_slots.size() != static_cast<std::size_t>(batch)) {
                throw std::invalid_argument("text: a verify rectangle needs one PLE lane per row");
            }
            // Land the verify metadata in pinned memory: these later fan out into many QSA
            // metadata lookups, so their reads precede expert uploads. A pageable D2H copy can
            // block in the driver and hold up the seat-upload thread on WDDM.
            const std::size_t id_count = static_cast<std::size_t>(columns);
            const std::size_t valid_count = static_cast<std::size_t>(batch);
            PinnedHostBuffer id_storage(id_count * sizeof(std::int32_t));
            PinnedHostBuffer valid_storage(valid_count * sizeof(std::int32_t));
            auto* const host_ids = static_cast<std::int32_t*>(id_storage.data());
            auto* const host_valid = static_cast<std::int32_t*>(valid_storage.data());
            core::copy_bytes(host_ids, flat_ids.data,
                             id_count * sizeof(std::int32_t),
                             core::TransferDirection::DeviceToHost, stream);
            core::copy_bytes(host_valid, valid_columns.data,
                             valid_count * sizeof(std::int32_t),
                             core::TransferDirection::DeviceToHost, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<std::uint32_t> live(valid_count);
            for (std::size_t b = 0; b < live.size(); ++b) {
                if (host_valid[b] < 0 || host_valid[b] > width) {
                    throw std::invalid_argument(
                        "text: a verify row's live columns lie outside the rectangle");
                }
                live[b] = static_cast<std::uint32_t>(host_valid[b]);
            }
            // T16 PLE per-node (task-51): under a tree binding the PLE window is a tree window;
            // every node hashes/reads along its ancestor path and only the accepted path commits.
            const bool tree_ple = tree16_attention_ != nullptr &&
                                  tree16_attention_->parents_host != nullptr &&
                                  tree16_attention_->batch == batch &&
                                  tree16_attention_->columns == width;
            const ple::PleTreeWindow tree_window{
                tree_ple ? std::span<const std::int32_t>(
                               tree16_attention_->parents_host,
                               static_cast<std::size_t>(batch) *
                                   static_cast<std::size_t>(width))
                         : std::span<const std::int32_t>{},
                width};
            const ple::PleStepWindow window{
                .ids           = std::span<const std::int32_t>(host_ids, id_count),
                .slots         = ple_slots,
                .valid_columns = std::span<const std::uint32_t>(live),
                .tokens        = width,
                .tree          = tree_ple ? &tree_window : nullptr};
            ple_->stage().begin(window, ctx_.execution_view());
            ple_window.opened(width, true);
            }
        }
        if constexpr (Tap::enabled) { tap.begin(x); }
        try {
            run_layers(x, Phase::Verify, tap);
        } catch (...) {
            if (probe_env("NINFER_SPEC_CAPTURE_TRACE") != nullptr) {
                try {
                    throw;
                } catch (const std::exception& error) {
                    std::fprintf(stderr, "[verify-catch] %s\n", error.what());
                } catch (...) {
                    std::fprintf(stderr, "[verify-catch] non-std exception\n");
                }
                std::fflush(stderr);
            }
            // A half-run rectangle must not leave a window behind: the next pass's begin would be
            // refused with a message about this one.
            if (!window_capture() && ple_ && ple_->window_deferred()) {
                ple_->abort_window(ctx_.execution_view());
            }
            throw;
        }
        if constexpr (requires { tap.capture_positions(cache_positions, stream); }) {
            tap.capture_positions(cache_positions, stream);
        }
        Tensor flat_hidden = hidden.view({dimension(mtp_frame_width()), columns});
        Tensor flat_logits = logits.view({dimension(config_.vocab_size), columns});
        Tensor flat_tokens = target_tokens.view({columns});
        // Same split as the ordinary decode step: the head reads the final mixer's 2560-wide sample,
        // the caller keeps the pre-final-mixer residual the MTP head conditions on.
        const bool streams = flat_hidden.ne[0] != dimension(config_.hidden_size);
        Tensor sample      = streams ? work_.alloc(DType::BF16,
                                                    {dimension(config_.hidden_size), columns})
                                     : flat_hidden;
        final_hidden(x, sample, columns);
        if (streams) {
            const Tensor residual = hc_.residual.view({dimension(mtp_frame_width()), columns});
            core::copy_bytes(flat_hidden.data, residual.data, residual.bytes(),
                             core::TransferDirection::DeviceToDevice, stream);
        }
        project(sample, *lm_head_, flat_logits, work_, stream);
        // The rectangle answers with one token per column, and the column the acceptance kernel
        // reads as the bonus is an ordinary member of it. A plain argmax there ignores the
        // request's grammar: measured 2026-11-21, a JSON-schema request committed token 0 (`!`) in
        // the bonus slot and the Host matcher rejected the whole run ("[grammar] rejected set:
        // 1144 248045 74455 0"). A row's bitmap holds one block per draft position and this
        // rectangle's columns are that same (row, position) order, so the rectangle is argmaxed
        // under the bitmap instead of over the raw logits.
        //
        // Every row is bound: a row whose request carries no grammar gets an all-ones block from
        // `bind_verify_mask`, refreshed each round. That is an exact copy of its logits and
        // therefore the plain argmax bit for bit, and it means neither the pointer nor the decision
        // to read it depends on the request - which is what keeps a captured graph valid across
        // requests of one shape, in a multi-row batch as much as in a single-row one.
        const auto token_domain = static_cast<std::int32_t>(
            dimension(parameters_.model.resources().public_token_count));
        const auto vocabulary = static_cast<std::int32_t>(flat_logits.ne[0]);
        const auto words      = (static_cast<std::size_t>(vocabulary) + 31) / 32;
        Tensor bitmap = work_.alloc(
            DType::I32, {static_cast<std::int32_t>(static_cast<std::size_t>(columns) * words)});
        CUDA_CHECK(cudaMemsetAsync(bitmap.data, 0xFF, bitmap.bytes(), stream));
        if (!row_masks.empty()) {
            // Only the positions the row's block actually holds are copied; a wider rectangle
            // leaves the remaining columns all-ones rather than reading past the row's region.
            const std::int32_t positions = std::min(width, mask_positions);
            if (probe_env("NINFER_VERIFY_MASK_PROBE") != nullptr) {
                static int told = 0;
                if (told < 40) {
                    ++told;
                    std::fprintf(stderr, "[vmask] rows=%zu width=%d positions=%d words=%zu row0=%p",
                                 row_masks.size(), static_cast<int>(width),
                                 static_cast<int>(positions), words,
                                 static_cast<const void*>(row_masks[0].words));
                    for (const auto& operand : row_masks) {
                        std::fprintf(stderr, " %p", static_cast<const void*>(operand.words));
                    }
                    std::fprintf(stderr, "\n");
                    std::fflush(stderr);
                }
            }
            for (std::int32_t row = 0; row < batch; ++row) {
                const auto& block = row_masks[static_cast<std::size_t>(row)];
                if (block.words == nullptr) { continue; }
                const auto copied = std::min(static_cast<std::size_t>(block.stride), words);
                for (std::int32_t position = 0; position < positions; ++position) {
                    const auto* source =
                        block.words + static_cast<std::ptrdiff_t>(position) * block.stride;
                    auto* destination =
                        static_cast<std::uint32_t*>(bitmap.data) +
                        (static_cast<std::size_t>(row) * static_cast<std::size_t>(width) +
                         static_cast<std::size_t>(position)) *
                            words;
                    core::copy_bytes(destination, source, copied * sizeof(std::uint32_t),
                                     core::TransferDirection::DeviceToDevice, stream);
                }
            }
        }
        Tensor masked = work_.alloc(DType::BF16, {vocabulary, columns});
        ops::apply_sampling_mask(flat_logits, masked,
                                 ops::SamplingMask{static_cast<const std::uint32_t*>(bitmap.data),
                                                   static_cast<std::int32_t>(words)},
                                 stream, static_cast<std::int32_t>(words));
        ops::argmax(masked, flat_tokens, token_domain, stream);
        // Does the verify pass actually produce a token for the column the acceptance kernel reads as
        // the bonus token (index `accepted`, i.e. the one past the last accepted draft)?
        //
        // Measured 2026-11-21: the committed run ends in token id 0 whenever it carries a bonus slot
        // ("matcher got | 8 token(s): ... 1596 0"), and the host grammar therefore rejects the run.
        // This probe prints the whole row so the answer is data, not another guess: a real token in
        // the last column points at an index/stride mismatch on the read side, a 0 points at the
        // write side (column not computed, or its logits left zero).
        if (probe_env("NINFER_TARGET_TOKENS_PROBE") != nullptr) {
            static int printed = 0;
            if (printed < 400) {
                ++printed;
                const auto count = static_cast<std::size_t>(columns);
                const auto rows  = static_cast<std::size_t>(target_tokens.ne[1]);
                std::vector<std::int32_t> host(count * rows, -1);
                std::vector<std::int32_t> valid(rows, -1);
                const bool ok =
                    cudaMemcpy(host.data(), flat_tokens.data, host.size() * sizeof(std::int32_t),
                               cudaMemcpyDeviceToHost) == cudaSuccess &&
                    cudaMemcpy(valid.data(), valid_columns.data, rows * sizeof(std::int32_t),
                               cudaMemcpyDeviceToHost) == cudaSuccess;
                if (ok) {
                    for (std::size_t row = 0; row < rows && row < 4; ++row) {
                        // valid[row] is the number of computed columns for this row (extent + 1).
                        // The bonus token the acceptance kernel reads is the LAST of them, so the
                        // question this answers is whether that column was computed at all.
                        std::fprintf(stderr, "[mtp] target_tokens | columns=%zu | row=%zu valid=%d |",
                                     count, row, valid[row]);
                        const std::size_t shown =
                            std::min<std::size_t>(count, static_cast<std::size_t>(
                                                             valid[row] > 0 ? valid[row] : 9));
                        for (std::size_t index = 0; index < shown; ++index) {
                            std::fprintf(stderr, " %d", host[row * count + index]);
                        }
                        std::fprintf(stderr, "\n");
                    }
                    std::fflush(stderr);
                }
            }
        }
    }
    work_.reset();
}

void TextContext::target_verify_batch(const Tensor& ids, const Tensor& cache_positions,
                                      const Tensor& rope_positions, const Tensor& valid_columns,
                                      const Tensor& kv_table_rows,
                                      const Tensor& linear_state_source_slots,
                                      std::span<const std::int32_t> ple_slots,
                                      ops::CausalAttentionExecutionEnvelope envelope,
                                      Tensor& hidden, Tensor& logits, Tensor& target_tokens,
                                      std::span<const ops::SamplingMask> row_masks,
                                      std::int32_t mask_positions,
                                      std::span<const std::int32_t> host_cache_positions,
                                      std::span<const std::int32_t> host_valid_columns,
                                      std::span<const std::int32_t> host_table_rows,
                                      const Tensor* linear_state_destination_slots,
                                      const Tensor* loop_cd_flags) {
    NullTap tap;
    target_verify_batch_impl(ids, cache_positions, rope_positions, valid_columns, kv_table_rows,
                             linear_state_source_slots, ple_slots, envelope, hidden, logits,
                             target_tokens, tap, row_masks, mask_positions, host_cache_positions,
                             host_valid_columns, host_table_rows, linear_state_destination_slots,
                             loop_cd_flags);
}

void TextContext::target_verify_batch(const Tensor& ids, const Tensor& cache_positions,
                                      const Tensor& rope_positions, const Tensor& valid_columns,
                                      const Tensor& kv_table_rows,
                                      const Tensor& linear_state_source_slots,
                                      std::span<const std::int32_t> ple_slots,
                                      ops::CausalAttentionExecutionEnvelope envelope,
                                      Tensor& hidden, Tensor& logits, Tensor& target_tokens,
                                      DFlashFeatureSink& sink,
                                      std::span<const ops::SamplingMask> row_masks,
                                      std::int32_t mask_positions,
                                      std::span<const std::int32_t> host_cache_positions,
                                      std::span<const std::int32_t> host_valid_columns,
                                      std::span<const std::int32_t> host_table_rows,
                                      const Tensor* linear_state_destination_slots,
                                      const Tensor* loop_cd_flags) {
    target_verify_batch_impl(ids, cache_positions, rope_positions, valid_columns, kv_table_rows,
                             linear_state_source_slots, ple_slots, envelope, hidden, logits,
                             target_tokens, sink, row_masks, mask_positions, host_cache_positions,
                             host_valid_columns, host_table_rows, linear_state_destination_slots,
                             loop_cd_flags);
}

void TextContext::ple_commit_verify(const Tensor& accepted_columns) {
    if (!ple_ || !ple_->window_deferred()) {
        throw std::logic_error(
            "text: no verify rectangle is awaiting its PLE commit (the window is either closed or "
            "was opened by a pass whose acceptance is its live columns)");
    }
    // The accepted prefix is the verifier's own I32 [batch]; an entry outside [0, live columns] is
    // refused where the layers check their operands, and an unaccepted column never reaches the
    // pool because commit only advances by this prefix.
    ple_->commit_verify(accepted_columns, parameters_.text.layers.size(), ctx_.execution_view());
}

void TextContext::prefill_batch(std::span<const std::int32_t> ids,
                                std::span<const std::int32_t> positions,
                                std::span<const std::int32_t> rope_positions,
                                std::span<const std::int32_t> valid_columns,
                                std::span<const std::int32_t> kv_table_rows,
                                std::span<const std::int32_t> state_source_slots,
                                std::span<const std::int32_t> state_destination_slots,
                                std::span<const std::int32_t> ple_slots, std::int32_t width,
                                std::int32_t batch,
                                ops::CausalAttentionExecutionEnvelope envelope,
                                std::span<std::int32_t> next_tokens,
                                std::span<Tensor* const> tail_hidden_rows,
                                DFlashFeatureSink* dflash_sink,
                                std::function<void(const Tensor&, const Tensor&, const Tensor&)>
                                    dflash_consume, std::span<const float> loop_cd_flags) {
    if (width <= 0 || batch <= 0 || batch > static_cast<std::int32_t>(kMaximumConcurrency)) {
        throw std::invalid_argument("prefill batch shape is outside the supported domain");
    }
    const std::int32_t columns = width * batch;
    if (static_cast<std::uint32_t>(columns) > prefill_chunk_) {
        throw std::invalid_argument("prefill batch exceeds the chunk the workspace was planned for");
    }
    const std::size_t lane_count = static_cast<std::size_t>(batch);
    if (ids.size() != static_cast<std::size_t>(columns) || positions.size() != ids.size() ||
        rope_positions.size() != ids.size() || valid_columns.size() != lane_count ||
        kv_table_rows.size() != lane_count || state_source_slots.size() != lane_count ||
        state_destination_slots.size() != lane_count) {
        throw std::invalid_argument("prefill batch host spans do not match the pass shape");
    }
    if (next_tokens.size() != lane_count || tail_hidden_rows.size() != lane_count) {
        throw std::invalid_argument("prefill batch token output does not match the row count");
    }
    const bool loop_cd_flags_required = loop_cd_flag_gating_enabled();
    if ((loop_cd_flags_required && loop_cd_flags.empty()) ||
        (!loop_cd_flags.empty() && loop_cd_flags.size() != ids.size())) {
        throw std::invalid_argument("prefill batch loop CD flags do not match the pass shape");
    }

    cudaStream_t stream = ctx_.stream;
    work_.reset();
    Tensor d_ids       = work_.alloc(DType::I32, {width, batch});
    Tensor d_positions = work_.alloc(DType::I32, {width, batch});
    Tensor d_rope      = work_.alloc(DType::I32, {width, batch});
    Tensor d_valid     = work_.alloc(DType::I32, {batch});
    Tensor d_kv_rows   = work_.alloc(DType::I32, {batch});
    Tensor d_src       = work_.alloc(DType::I32, {batch});
    Tensor d_dst       = work_.alloc(DType::I32, {batch});
    Tensor d_loop_cd_flags;
    copy_i32(ids.data(), d_ids, stream);
    copy_i32(positions.data(), d_positions, stream);
    copy_i32(rope_positions.data(), d_rope, stream);
    copy_i32(valid_columns.data(), d_valid, stream);
    copy_i32(kv_table_rows.data(), d_kv_rows, stream);
    copy_i32(state_source_slots.data(), d_src, stream);
    copy_i32(state_destination_slots.data(), d_dst, stream);
    if (!loop_cd_flags.empty()) {
        d_loop_cd_flags = work_.alloc(DType::FP32, {columns});
        core::copy_bytes(d_loop_cd_flags.data, loop_cd_flags.data(),
                         loop_cd_flags.size() * sizeof(float), core::TransferDirection::HostToDevice,
                         stream);
    }

    ScopedPositions cache_binding(active_cache_positions_, d_positions);
    ScopedPositions rope_binding(active_rope_positions_, d_rope);
    ScopedEnvelope envelope_binding(active_causal_attention_envelope_, envelope);
    ScopedValue<const Tensor*> kv_binding(active_kv_table_rows_, &d_kv_rows);
    ScopedValue<const Tensor*> state_binding(active_linear_state_source_slots_, &d_src);
    ScopedValue<const Tensor*> dest_binding(active_linear_state_destination_slots_, &d_dst);
    ScopedValue<const Tensor*> valid_binding(active_valid_columns_, &d_valid);
    ScopedValue<std::int32_t> batch_binding(active_sequence_batch_, batch);
    ScopedValue<std::int32_t> width_binding(active_sequence_width_, width);
    ScopedValue<const Tensor*> loop_flags_binding(
        active_loop_cd_flags_, loop_cd_flags.empty() ? nullptr : &d_loop_cd_flags);
    // The GDN conv split below slices each row's columns and state slots on the host, so the pass
    // publishes its own host spans next to the device copies. The layers are not graph captured,
    // and the spans point at the caller's storage, which outlives this call.
    ScopedValue<std::span<const std::int32_t>> source_host_binding(
        active_linear_state_source_slots_host_, state_source_slots);
    ScopedValue<std::span<const std::int32_t>> destination_host_binding(
        active_linear_state_destination_slots_host_, state_destination_slots);
    ScopedValue<std::span<const std::int32_t>> valid_host_binding(active_valid_columns_host_,
                                                                  valid_columns);
    ScopedValue<std::span<const std::int32_t>> qsa_positions_host_binding(active_qsa_positions_host_,
                                                                          positions);
    ScopedValue<std::span<const std::int32_t>> qsa_table_rows_host_binding(
        active_qsa_table_rows_host_, kv_table_rows);

    Tensor x = work_.alloc(DType::BF16, {dimension(config_.hidden_size), columns});
    ops::embedding(d_ids.view({columns}), *embed_, x, stream);
    // The merged rectangle hands every QSA layer the same per-row metadata the GDN path uses: the
    // row's live prefix, its record base and an identity record offset.
    QsaPassBinding qsa;
    begin_qsa_pass(work_, config_, batch, qsa);
    if (qsa.active) {
        copy_first_row(d_positions, qsa.base, stream);
        zero_i32(qsa.offsets, stream);
    }
    std::int32_t pass_visible = 0;
    for (std::int32_t row = 0; row < batch; ++row) {
        // A ragged merged row leaves the rectangle columns past its live count zero-filled in the
        // positions span, so the last physical column is not that row's prefix frontier. Read the
        // last live column instead: a tail row (e.g. base 3072, live 559, width 1024) merged next
        // to a full row (base 1024, live 1024) used to contribute only its zero padding, leaving
        // pass_visible at the other row's 2048 while this row's queries sit at positions 3072+.
        // The QSA indexer is then sized for 512 blocks while those queries need 908, and its score
        // writes run past the plan columns -> cudaErrorIllegalAddress (saw it in
        // launch_indexer_streamed after the first merged pair completed and lane reuse mixed a
        // fresh request with a continuing one).
        const std::int32_t live = valid_columns[static_cast<std::size_t>(row)];
        if (live <= 0) { continue; }
        const std::int32_t last_column = std::min(live, width) - 1;
        const std::int32_t last = positions[static_cast<std::size_t>(row) * width +
                                            static_cast<std::size_t>(last_column)];
        pass_visible = std::max(pass_visible, last + 1);
    }
    ScopedValue<std::int32_t> qsa_visible_binding(active_qsa_visible_tokens_, pass_visible);
    ScopedValue<const Tensor*> qsa_columns_binding(active_qsa_columns_,
                                                   qsa.active ? &d_valid : nullptr);
    ScopedValue<const Tensor*> qsa_base_binding(active_qsa_base_positions_,
                                                qsa.active ? &qsa.base : nullptr);
    ScopedValue<const Tensor*> qsa_offsets_binding(active_qsa_offsets_,
                                                   qsa.active ? &qsa.offsets : nullptr);
    // QSA layers take their tail-state source/destination slots from the pass exactly as GDN does.
    // The merged prefill rectangle already carries per-row src/dst tensors; bind them here too.
    ScopedValue<const Tensor*> qsa_source_binding(active_qsa_source_slots_,
                                                  qsa.active ? &d_src : nullptr);
    ScopedValue<const Tensor*> qsa_destination_binding(active_qsa_destination_slots_,
                                                       qsa.active ? &d_dst : nullptr);
    if (prefill_gpu_timer_ != nullptr) { prefill_gpu_timer_->start(); }
    PlePassWindow ple_window(ple_, ctx_.execution_view());
    if (ple_) {
        // PLE for a merged prefill rectangle: one window over every row's columns, each row naming
        // its own lane. Every row accepts its live columns - a prefill has no verifier - so
        // run_layers commits each of them as it applies the layer.
        //
        // Host ids and live columns are already at hand: `ids` is the caller's Host span in the
        // same row-major order the Device copy uses, and the two metadata rows are the spans this
        // entry validates above.
        if (ple_->window_open()) {
            throw std::logic_error(
                "text: a previous verify rectangle left its PLE window open; it must be committed "
                "with ple_commit_verify before another pass can gather a table window");
        }
        if (ple_slots.size() != lane_count) {
            throw std::invalid_argument("text: a prefill rectangle needs one PLE lane per row");
        }
        std::vector<std::uint32_t> live(static_cast<std::size_t>(batch));
        for (std::int32_t row = 0; row < batch; ++row) {
            const auto valid = valid_columns[static_cast<std::size_t>(row)];
            if (valid <= 0 || valid > width) {
                throw std::invalid_argument(
                    "text: a batch prefill row's live columns lie outside the rectangle");
            }
            live[static_cast<std::size_t>(row)] = static_cast<std::uint32_t>(valid);
        }
        const ple::PleStepWindow window{
            .ids           = std::span<const std::int32_t>(ids.data(), std::size_t(columns)),
            .slots         = ple_slots,
            .valid_columns = std::span<const std::uint32_t>(live),
            .tokens        = width};
        ple_->stage().begin(window, ctx_.execution_view());
        ple_window.opened(width, false);
    }
    Tensor dflash_features;
    Tensor dflash_row_lanes;
    if (dflash_sink != nullptr) {
        if (dflash_sink->layers.empty() || dflash_sink->layers.size() > 32) {
            throw std::invalid_argument("text: prefill batch DFlash sink has no layer taps");
        }
        const std::int32_t feature_width =
            dimension(config_.hidden_size) * static_cast<std::int32_t>(dflash_sink->layers.size());
        dflash_features = work_.alloc(DType::BF16, {feature_width, width, batch});
        dflash_row_lanes = work_.alloc(DType::I32, {batch});
        std::vector<std::int32_t> row_lanes(lane_count);
        for (std::int32_t row = 0; row < batch; ++row) { row_lanes[row] = row; }
        copy_i32(row_lanes.data(), dflash_row_lanes, stream);
        dflash_sink->batch_features      = &dflash_features;
        dflash_sink->batch_lanes         = &dflash_row_lanes;
        dflash_sink->batch_valid_columns = &d_valid;
        dflash_sink->batch_width         = width;
        dflash_sink->batch_size          = batch;
        dflash_sink->begin(x);
        run_layers(x, Phase::Verify, *dflash_sink);
        dflash_sink->capture_positions(d_positions, stream);
    } else {
        run_layers(x, Phase::Verify);
    }
    ple_window.close();
    // Prefill only needs the token that follows each row's last prompt token, so the projection runs
    // over one column per row instead of the whole rectangle: a [vocab, width, batch] logits tensor
    // at width 1024 would be hundreds of megabytes for one useful column. With four residual streams
    // the final correction folds the rectangle first: its fold is the head's input, so the tail
    // columns are read from it and no separate final norm runs.
    Tensor sampled;
    if (hc_enabled()) {
        sampled = work_.alloc(DType::BF16, {dimension(config_.hidden_size), columns});
        final_hidden(x, sampled, columns);
    }
    const Tensor& source = hc_enabled() ? sampled : x;
    Tensor last   = work_.alloc(DType::BF16, {dimension(config_.hidden_size), batch});
    Tensor normed = hc_enabled() ? last
                                 : work_.alloc(DType::BF16,
                                               {dimension(config_.hidden_size), batch});
    for (std::int32_t row = 0; row < batch; ++row) {
        const std::int32_t column = valid_columns[static_cast<std::size_t>(row)] - 1;
        if (column < 0 || column >= width) {
            throw std::invalid_argument("prefill batch row has no valid column");
        }
        // The batch rectangle is filled row-major (prefill.cpp: at = b*width + t), so x is the flat
        // [hidden, width*batch] tensor and row b's token at width index t lives in flat column
        // b*width + t. The fill, every batched kernel the pass feeds (attention positions, the GDN
        // conv column walk, the delta net's record mapping) and this tail-column read share the
        // one helper - a private layout here would be the same bug the width-major fill was.
        core::copy_bytes(
            static_cast<char*>(last.data) + static_cast<std::size_t>(row) * last.nb[1],
            static_cast<const char*>(source.data) +
                static_cast<std::size_t>(
                    models::text_arch::execution::prefill_batch_flat_column(column, row, width)) *
                source.nb[1],
            static_cast<std::size_t>(dimension(config_.hidden_size)) * sizeof(std::uint16_t),
            core::TransferDirection::DeviceToDevice, stream);
    }
    if (!hc_enabled())
        ops::rmsnorm(last, *final_norm_, config_.rms_norm_eps, true, normed, stream);
    // The single-lane path projects each chunk's last hidden column alone (prefill_impl: matrix
    // window at T=1, then project). A [vocab, batch] projection is a different column count and
    // therefore a different route, so the merged pass samples each row at T=1 too: the rows'
    // logits then match the single-lane arm's by the same construction every other per-column op
    // here relies on. Greedy output only - the pass carries no per-row sampling state.
    Tensor tokens = work_.alloc(DType::I32, {batch});
    Tensor logits = work_.alloc(DType::BF16, {dimension(config_.vocab_size), 1});
    for (std::int32_t row = 0; row < batch; ++row) {
        project(normed.slice(1, row, 1), *lm_head_, logits, work_, stream);
        Tensor row_token(static_cast<char*>(tokens.data) +
                             static_cast<std::size_t>(row) * tokens.nb[0],
                         DType::I32, {1});
        ops::argmax(logits, row_token,
                    dimension(parameters_.model.resources().public_token_count), stream);
    }
    // Each row's own tail hidden: the next decode step reads it, so it has to land in that lane's
    // sequence rather than in a shared scratch tensor. A four-stream model keeps the
    // pre-final-mixer residual there (the MTP head's conditioning), not the head's sample.
    for (std::int32_t row = 0; row < batch; ++row) {
        Tensor* target = tail_hidden_rows[static_cast<std::size_t>(row)];
        if (hc_enabled() && mtp_frame_width() != config_.hidden_size) {
            const Tensor residual = hc_.residual.view({dimension(mtp_frame_width()), columns});
            const auto column     = valid_columns[static_cast<std::size_t>(row)] - 1;
            const auto flat       = models::text_arch::execution::prefill_batch_flat_column(
                column, row, width);
            core::copy_bytes(target->data,
                             static_cast<const char*>(residual.data) +
                                 static_cast<std::size_t>(flat) * residual.nb[1],
                             target->bytes(), core::TransferDirection::DeviceToDevice, stream);
            continue;
        }
        core::copy_bytes(target->data,
                         static_cast<const char*>(last.data) +
                             static_cast<std::size_t>(row) * last.nb[1],
                         target->bytes(), core::TransferDirection::DeviceToDevice, stream);
    }
    core::copy_bytes(next_tokens.data(), tokens.data, lane_count * sizeof(std::int32_t),
                     core::TransferDirection::DeviceToHost, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (dflash_sink != nullptr && dflash_consume) {
        dflash_consume(dflash_features, d_positions, d_valid);
        if (std::getenv("NINFER_DFLASH_BATCH_SYNC") != nullptr) {
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }
    }
    if (prefill_gpu_timer_ != nullptr) { prefill_gpu_timer_->record_stop(); }
    work_.reset();
}

void TextContext::mtp_forward_decode_batch(const Tensor& ids, const Tensor& hidden,
                                           const Tensor& cache_positions,
                                           const Tensor& rope_positions,
                                           const Tensor& valid_columns, const Tensor& kv_table_rows,
                                           ops::CausalAttentionExecutionEnvelope envelope,
                                           Tensor& mtp_hidden, Tensor* conditioning) {
    if (batch_mtp_kv_ == nullptr) { throw std::runtime_error("MTP forward is not enabled"); }
    const std::int32_t width = ids.ne[0];
    const std::int32_t batch = ids.ne[1];
    if (width <= 0 || width > static_cast<std::int32_t>(kMaximumMtpDraftTokens + 1) || batch <= 0 ||
        batch > static_cast<std::int32_t>(kMaximumConcurrency)) {
        throw std::invalid_argument("MTP decode batch shape is outside the supported domain");
    }
    require_tensor_shape(ids, DType::I32, {width, batch}, "MTP decode batch ids");
    require_tensor_shape(hidden, DType::BF16, {dimension(mtp_frame_width()), width, batch},
                         "MTP decode batch target hidden");
    require_tensor_shape(cache_positions, DType::I32, {width, batch},
                         "MTP decode batch cache positions");
    require_tensor_shape(rope_positions, DType::I32, {width, batch},
                         "MTP decode batch RoPE positions");
    require_tensor_shape(valid_columns, DType::I32, {batch}, "MTP decode batch valid columns");
    require_tensor_shape(kv_table_rows, DType::I32, {batch}, "MTP decode batch KV rows");
    require_tensor_shape(mtp_hidden, DType::BF16, {dimension(config_.hidden_size), width, batch},
                         "MTP decode batch hidden");
    if (conditioning != nullptr && conditioning->data != nullptr) {
        require_tensor_shape(*conditioning, DType::BF16,
                             {dimension(mtp_frame_width()), width, batch},
                             "MTP decode batch conditioning");
    }

    ScopedValue<const Tensor*> backend_binding(active_backend_kv_table_rows_, &kv_table_rows);
    ScopedValue<const Tensor*> valid_binding(active_valid_columns_, &valid_columns);
    ScopedValue<std::int32_t> batch_binding(active_sequence_batch_, batch);
    ScopedValue<std::int32_t> width_binding(active_sequence_width_, width);
    // MTP's own QSA cache uses the MTP table row as the per-lane state slot. Publish the same
    // QSA pass metadata the text indexed layers use: `base` is positions[0,b], record offsets
    // start at zero, valid columns are the MTP live columns, and source/destination tail slots
    // are the MTP table rows. Nothing consumes these yet; the QSA attention branch will.
    QsaPassBinding mtp_qsa;
    if (batch_mtp_kv_->has_qsa()) {
        begin_qsa_pass(work_, config_, batch, mtp_qsa);
    }
    if (mtp_qsa.active) {
        copy_first_row(cache_positions, mtp_qsa.base, ctx_.stream);
        zero_i32(mtp_qsa.offsets, ctx_.stream);
    }
    ScopedValue<const Tensor*> qsa_columns_binding(
        active_qsa_columns_, mtp_qsa.active ? &valid_columns : nullptr);
    ScopedValue<const Tensor*> qsa_base_binding(active_qsa_base_positions_,
                                                mtp_qsa.active ? &mtp_qsa.base : nullptr);
    ScopedValue<const Tensor*> qsa_offsets_binding(active_qsa_offsets_,
                                                   mtp_qsa.active ? &mtp_qsa.offsets : nullptr);
    ScopedValue<const Tensor*> qsa_source_binding(active_qsa_source_slots_,
                                                  mtp_qsa.active ? &kv_table_rows : nullptr);
    ScopedValue<const Tensor*> qsa_destination_binding(
        active_qsa_destination_slots_, mtp_qsa.active ? &kv_table_rows : nullptr);
    mtp_forward_core(ids, hidden, cache_positions, rope_positions, envelope, mtp_hidden,
                     conditioning, nullptr);
}

void TextContext::mtp_propose_batch(const Tensor& hidden, Tensor& logits, Tensor& draft_tokens) {
    const std::int32_t batch = hidden.ne[1];
    require_tensor_shape(hidden, DType::BF16, {dimension(config_.hidden_size), batch},
                         "MTP proposal batch hidden");
    require_tensor_shape(logits, DType::BF16, {dimension(config_.vocab_size), batch},
                         "MTP proposal batch logits");
    require_tensor_shape(draft_tokens, DType::I32, {batch}, "MTP proposal batch tokens");
    proposal_argmax(hidden, logits, draft_tokens);
}

void TextContext::mtp_propose_topk(const Tensor& hidden, Tensor& logits, Tensor& draft_tokens,
                                   Tensor* candidate_ids, Tensor* proposal_q,
                                   std::int32_t top_k, ops::SamplingMask mask) {
    const std::int32_t batch = hidden.ne[1];
    require_tensor_shape(hidden, DType::BF16, {dimension(config_.hidden_size), batch},
                         "MTP propose-topk hidden");
    if (candidate_ids == nullptr || proposal_q == nullptr) {
        throw std::logic_error("mtp_propose_topk requires candidate_ids and proposal_q outputs");
    }
    require_tensor_shape(*candidate_ids, DType::I32, {top_k, batch}, "MTP topk candidate ids");
    require_tensor_shape(*proposal_q, DType::FP32, {top_k, batch}, "MTP topk proposal q");

    if (mask.words != nullptr) {
        // Constrained: take the candidates from a masked copy of the full-vocabulary logits. The
        // reduced proposal head is skipped because its ids live in another domain than the bitmap.
        auto proposal_scope  = work_.scope();
        const auto domain    = dimension(config_.vocab_size);
        Tensor output_logits = work_.alloc(DType::BF16, {domain, batch});
        project(hidden, *lm_head_, output_logits, work_, ctx_.stream);
        Tensor masked = work_.alloc(DType::BF16, {domain, batch});
        ops::apply_sampling_mask(output_logits, masked, mask, ctx_.stream);
        ops::logits_topk_softmax(masked, *candidate_ids, *proposal_q, draft_tokens, nullptr, top_k,
                                 0, ctx_.stream);
        return;
    }

    auto proposal_scope = work_.scope();
    nvtx::ScopedRange proposal_range(nvtx::Name::MtpProposal, nvtx::Category::Mtp,
                                     static_cast<std::uint64_t>(batch));

    if (mtp_tier0_active_ && tier0_head_ != nullptr) {
        Tensor proposal_logits = work_.alloc(DType::BF16, {tier0_n_, batch});
        project(hidden, *tier0_head_, proposal_logits, work_, ctx_.stream);
        ops::logits_topk_softmax(proposal_logits, *candidate_ids, *proposal_q, draft_tokens,
                                 nullptr, top_k, 0, ctx_.stream);
        return;
    }
    if (proposal_head_ != nullptr) {
        Tensor proposal_logits = work_.alloc(DType::BF16, {proposal_head_n_, batch});
        project(hidden, *proposal_head_, proposal_logits, work_, ctx_.stream);
        ops::logits_topk_softmax(proposal_logits, *candidate_ids, *proposal_q, draft_tokens,
                                 proposal_head_ids_, top_k, 0, ctx_.stream);
    } else {
        Tensor output_logits = work_.alloc(DType::BF16,
                                           {dimension(config_.vocab_size), batch});
        project(hidden, mtp_->output_head, output_logits, work_, ctx_.stream);
        ops::logits_topk_softmax(output_logits, *candidate_ids, *proposal_q, draft_tokens,
                                 nullptr, top_k, 0, ctx_.stream);
    }
}

void TextContext::mtp_propose_topk_strided(const Tensor& hidden, Tensor& logits,
                                           Tensor& draft_tokens, Tensor& candidate_ids,
                                           Tensor& proposal_q, std::int32_t top_k,
                                           std::int32_t column_stride, ops::SamplingMask mask,
                                           std::int32_t mask_column,
                                           std::int32_t mask_window_words) {
    const std::int32_t batch = hidden.ne[1];
    require_tensor_shape(hidden, DType::BF16, {dimension(config_.hidden_size), batch},
                         "MTP propose-topk hidden");
    require_tensor_shape(draft_tokens, DType::I32, {batch}, "MTP topk draft tokens");
    if (mask.words != nullptr && mask_column > 0) {
        // Move inside the row: every batch row then sits one window further along.
        mask.words = mask.words + static_cast<std::ptrdiff_t>(mask_column) * mask.stride;
    }

    auto proposal_scope = work_.scope();
    nvtx::ScopedRange proposal_range(nvtx::Name::MtpProposal, nvtx::Category::Mtp,
                                     static_cast<std::uint64_t>(batch));

    if (mask.words != nullptr) {
        if (probe_env("NINFER_MTP_DEBUG") != nullptr) {
            static bool reported = false;
            if (!reported) {
                reported = true;
                std::fprintf(stderr, "[mtp-mask] strided reached with bitmap stride=%d\n",
                             mask.stride);
            }
        }
        Tensor output_logits =
            work_.alloc(DType::BF16, {dimension(config_.vocab_size), batch});
        project(hidden, *lm_head_, output_logits, work_, ctx_.stream);
        Tensor masked = work_.alloc(DType::BF16, {dimension(config_.vocab_size), batch});
        ops::apply_sampling_mask(output_logits, masked, mask, ctx_.stream, mask_window_words);
        ops::logits_topk_softmax(masked, candidate_ids, proposal_q, draft_tokens, nullptr, top_k,
                                 column_stride, ctx_.stream);
        return;
    }

    if (mtp_tier0_active_ && tier0_head_ != nullptr) {
        Tensor proposal_logits = work_.alloc(DType::BF16, {tier0_n_, batch});
        project(hidden, *tier0_head_, proposal_logits, work_, ctx_.stream);
        ops::logits_topk_softmax(proposal_logits, candidate_ids, proposal_q, draft_tokens, nullptr,
                                 top_k, column_stride, ctx_.stream);
        return;
    }
    if (proposal_head_ != nullptr) {
        Tensor proposal_logits = work_.alloc(DType::BF16, {proposal_head_n_, batch});
        project(hidden, *proposal_head_, proposal_logits, work_, ctx_.stream);
        ops::logits_topk_softmax(proposal_logits, candidate_ids, proposal_q, draft_tokens,
                                 proposal_head_ids_, top_k, column_stride, ctx_.stream);
    } else {
        Tensor output_logits =
            work_.alloc(DType::BF16, {dimension(config_.vocab_size), batch});
        project(hidden, mtp_->output_head, output_logits, work_, ctx_.stream);
        ops::logits_topk_softmax(output_logits, candidate_ids, proposal_q, draft_tokens, nullptr,
                                 top_k, column_stride, ctx_.stream);
    }
}

namespace {
// Diagnosis (NINFER_GDN_DUMP=<dir>): write one linear-attention layer's operands and results as
// raw planes, so a recomputation from the artifact can be compared tensor by tensor against what
// the engine actually computed. NINFER_GDN_DUMP_LAYERS selects layers by compact index (a comma
// list, -1 for all, default "0"). A plane is [rows, cols] at the engine's own column pitch, which
// is token-major: the feature axis is the contiguous one.
bool gdn_dump_wants(std::int32_t layer) {
    const char* dir = probe_env("NINFER_GDN_DUMP");
    if (dir == nullptr || *dir == '\0') { return false; }
    const char* list = probe_env("NINFER_GDN_DUMP_LAYERS");
    if (list == nullptr || *list == '\0') { return layer == 0; }
    const char* cursor = list;
    while (*cursor != '\0') {
        char* end        = nullptr;
        const long value = std::strtol(cursor, &end, 10);
        if (end == cursor) { break; }
        if (value < 0 || static_cast<std::int32_t>(value) == layer) { return true; }
        cursor = *end == ',' ? end + 1 : end;
    }
    return false;
}

void gdn_dump_plane(const char* tag, const Tensor& value, std::int32_t rows, std::int32_t cols,
                    std::int32_t layer, cudaStream_t stream) {
    const char* dir = probe_env("NINFER_GDN_DUMP");
    if (dir == nullptr || *dir == '\0' || value.data == nullptr || rows <= 0 || cols <= 0) { return; }
    if (value.ne[0] != rows) { return; }
    const std::size_t item = value.dtype == DType::FP32 ? 4U : 2U;
    if (value.dtype != DType::FP32 && value.dtype != DType::BF16) { return; }
    const std::size_t pitch  = static_cast<std::size_t>(value.nb[1]);
    const std::size_t run    = static_cast<std::size_t>(rows) * item;
    if (pitch < run) { return; }
    std::vector<std::uint8_t> host(run * static_cast<std::size_t>(cols));
    if (cudaMemcpy2DAsync(host.data(), run, value.data, pitch, run,
                          static_cast<std::size_t>(cols), cudaMemcpyDeviceToHost,
                          stream) != cudaSuccess) {
        std::fprintf(stderr, "[gdn-dump] %s copy failed\n", tag);
        return;
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess) { return; }
    char path[1024];
    std::snprintf(path, sizeof path, "%s/gdn-l%d-%s-%dx%d-%s.bin", dir, layer, tag, rows, cols,
                  item == 4U ? "fp32" : "bf16");
    if (FILE* file = std::fopen(path, "wb")) {
        std::fwrite(host.data(), 1, host.size(), file);
        std::fclose(file);
    } else {
        std::fprintf(stderr, "[gdn-dump] cannot open %s\n", path);
    }
    std::fprintf(stderr, "[gdn-dump] %s\n", path);
    std::fflush(stderr);
}

// Diagnosis (NINFER_RESIDUAL_DUMP=<dir>): one plane per layer and stage, [streams*hidden, T] at
// the engine's own column pitch, so a recomputation can name the step that first diverges.
void residual_dump(const char* stage, const Tensor& value, std::int32_t rows, std::int32_t cols,
                   int layer, cudaStream_t stream) {
    const char* dir = probe_env("NINFER_RESIDUAL_DUMP");
    if (dir == nullptr || *dir == '\0' || value.data == nullptr || rows <= 0 || cols <= 0) { return; }
    if (const char* list = probe_env("NINFER_RESIDUAL_DUMP_LAYERS")) {
        bool wanted = false;
        for (const char* cursor = list; *cursor != '\0';) {
            char* end        = nullptr;
            const long entry = std::strtol(cursor, &end, 10);
            if (end == cursor) { break; }
            if (entry < 0 || static_cast<int>(entry) == layer) { wanted = true; break; }
            cursor = *end == ',' ? end + 1 : end;
        }
        if (!wanted) { return; }
    }
    if (value.ne[0] != rows) { return; }
    const std::size_t item = value.dtype == DType::FP32 ? 4U : 2U;
    const std::size_t pitch = static_cast<std::size_t>(value.nb[1]);
    const std::size_t run   = static_cast<std::size_t>(rows) * item;
    if (pitch < run) { return; }
    std::vector<std::uint8_t> host(run * static_cast<std::size_t>(cols));
    if (cudaMemcpy2DAsync(host.data(), run, value.data, pitch, run,
                          static_cast<std::size_t>(cols), cudaMemcpyDeviceToHost,
                          stream) != cudaSuccess) {
        return;
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess) { return; }
    char path[1024];
    std::snprintf(path, sizeof path, "%s/res-l%d-%s-%dx%d-%s.bin", dir, layer, stage, rows, cols,
                  item == 4U ? "fp32" : "bf16");
    if (FILE* file = std::fopen(path, "wb")) {
        std::fwrite(host.data(), 1, host.size(), file);
        std::fclose(file);
    } else {
        std::fprintf(stderr, "[res-dump] cannot open %s\n", path);
    }
    std::fprintf(stderr, "[res-dump] %s\n", path);
    std::fflush(stderr);
}

// Diagnosis (NINFER_SPLIT_TIMING): what split geometry the attention call just made ACTUALLY
// dispatched. The values come from the ops-side channel (int8/plan_probe.h), which the gate fills
// from the launch's own partition and key tile - so this is the models side reading the dispatch,
// not a second computation of it. Printed once per process, and only when the record belongs to a
// gated call (`sequence != 0`); a path with no record leaves this silent rather than printing a
// geometry nobody used.
void kv_plan_report(int layer) {
    if (probe_env("NINFER_SPLIT_TIMING") == nullptr) { return; }
    static bool printed = false;
    if (printed) { return; }
    const auto& plan = ops::detail::int8_kv_plan_last();
    if (plan.sequence == 0) { return; }
    printed = true;
    std::fprintf(stderr,
                 "[kv-plan] layer %d: partition(capacity=%d target=%d key_shift=%d) key_rows=%d "
                 "family=%s q_heads=%d kv_heads=%d width=%d batch=%d\n",
                 layer, plan.partition.capacity, plan.partition.target, plan.partition.key_shift,
                 plan.key_rows, plan.family, plan.query_heads, plan.kv_heads, plan.width,
                 plan.batch);
    std::fflush(stderr);
}

} // namespace

void TextContext::attn_mix(const BlockParameters& w, Tensor& x, int fidx, Phase ph,
                           const Tensor* normalized) {
    const auto& p  = std::get<AttentionParameters>(w.mixer);
    cudaStream_t s = ctx_.stream;
    const int T    = x.ne[1];
    if (active_causal_attention_envelope_ == nullptr) {
        throw std::logic_error("Text GQA execution envelope is not set");
    }

    const auto projection = workspace::text_attention_projection(work_, config_, T);
    Tensor h              = normalized != nullptr ? *normalized : projection.hidden;
    if (normalized == nullptr) ops::rmsnorm(x, w.input_norm, config_.rms_norm_eps, true, h, s);

    Tensor q         = projection.query.view({dimension(config_.attention->head_dim),
                                              dimension(config_.attention->num_attention_heads), T});
    Tensor gate      = projection.gate.view({dimension(config_.attention->head_dim),
                                             dimension(config_.attention->num_attention_heads), T});
    Tensor k         = projection.key.view({dimension(config_.attention->head_dim),
                                            dimension(config_.attention->num_key_value_heads), T});
    Tensor v         = projection.value.view({dimension(config_.attention->head_dim),
                                              dimension(config_.attention->num_key_value_heads), T});
    Tensor q_flat    = q.view({dimension(config_.attention->query_width()), T});
    Tensor gate_flat = gate.view({dimension(config_.attention->query_width()), T});
    Tensor k_flat    = k.view({dimension(config_.attention->key_width()), T});
    Tensor v_flat    = v.view({dimension(config_.attention->key_width()), T});
    attention_projection(h, p, q_flat, gate_flat, k_flat, v_flat, work_, s);
    if (loop_hook_active_ && loop_hook_compact_ == fidx) {
        // gated_workspace QSA hooks on the dense attention arm (same sites as qsa_mix).
        const int loop_N  = static_cast<int>(dimension(config_.hidden_size));
        const int loop_QW = static_cast<int>(dimension(config_.attention->query_width()));
        const int loop_KW = static_cast<int>(dimension(config_.attention->key_width()));
        ninfer::loop::loop_lora_add_bf16_rows(h.data, loop_N, q_flat.data, loop_QW, loop_hook_pass_,
                                              loop_hook_layer_, ninfer::loop::LoopTarget::kQsaQ, T, 0, loop_QW, s);
        ninfer::loop::loop_lora_add_bf16_rows(h.data, loop_N, gate_flat.data, loop_QW, loop_hook_pass_,
                                              loop_hook_layer_, ninfer::loop::LoopTarget::kQsaQ, T, loop_QW,
                                              loop_QW, s);
        ninfer::loop::loop_lora_add_bf16(h.data, loop_N, k_flat.data, loop_KW, loop_hook_pass_, loop_hook_layer_,
                                         ninfer::loop::LoopTarget::kQsaK, T, s);
        ninfer::loop::loop_lora_add_bf16(h.data, loop_N, v_flat.data, loop_KW, loop_hook_pass_, loop_hook_layer_,
                                         ninfer::loop::LoopTarget::kQsaV, T, s);
    }
    nan_probe_tensor("attn-proj-q", q_flat, 100 + std::size_t(fidx), s);
    nan_probe_tensor("attn-proj-k", k_flat, 100 + std::size_t(fidx), s);
    nan_probe_tensor("attn-proj-v", v_flat, 100 + std::size_t(fidx), s);

    const auto results = workspace::text_attention_results(work_, config_, T);
    Tensor qn =
        results.normalized_query.view({dimension(config_.attention->head_dim),
                                       dimension(config_.attention->num_attention_heads), T});
    Tensor kn = results.normalized_key.view({dimension(config_.attention->head_dim),
                                             dimension(config_.attention->num_key_value_heads), T});
    ops::rmsnorm(q, p.query_norm, config_.rms_norm_eps, true, qn, s);
    ops::rmsnorm(k, p.key_norm, config_.rms_norm_eps, true, kn, s);
    nan_probe_tensor("attn-qn", qn.view({dimension(config_.attention->query_width()), T}),
                     100 + std::size_t(fidx), s);
    const Tensor& cache_positions =
        active_cache_positions_ != nullptr ? *active_cache_positions_ : io_.pos;
    const Tensor& rope_positions =
        active_rope_positions_ != nullptr ? *active_rope_positions_ : io_.rope_pos;
    Tensor rope_for_op = active_sequence_batch_ != 0 ? rope_positions.view({T}) : rope_positions;
    text_rope(rope_for_op, *config_.rope_parameters, qn, kn, ctx_.execution_view());
    // Diagnosis: the normalized-and-rotated Q/K/V the dense arm feeds its append, so the same
    // tensors can be compared against prepare's own output instead of being inferred through
    // attention.
    qsa_dump_tensor("NINFER_QSA_LAYER_DUMP", "query", qn, fidx, T, s);
    qsa_dump_tensor("NINFER_QSA_LAYER_DUMP", "key_in", kn, fidx, T, s);
    qsa_dump_tensor("NINFER_QSA_LAYER_DUMP", "value_in", v, fidx, T, s);

    Tensor a = results.attention.view({dimension(config_.attention->head_dim),
                                       dimension(config_.attention->num_attention_heads), T});
    const Tensor& kv_table_rows =
        active_kv_table_rows_ != nullptr ? *active_kv_table_rows_ : io_.text_kv_table_row;
    // Split ownership (default off): mirror this layer's pages, Q/positions and the row's block
    // table so the CPU-partial gate has a view to read. Armed by the gate's own knob
    // (NINFER_KV_CPU_PARTITION) or by the mirror's consistency check; unarmed costs one cached bool,
    // and nothing is installed. Both call shapes below are covered because the decode pass runs the
    // batch form with batch == 1 (ordinary_decode_batch binds width 1, no valid columns) - the same
    // unmasked single-batch call the gate admits.
    const bool mirror_ready =
        detail::kv_host_split_mirror_armed() &&
        kv_split_mirror_.prepare(qn, cache_positions, kv_table_rows,
                                 batch_text_kv_->batch_layer_view(fidx), fidx, s);
    if (mirror_ready) { detail::KvHostSplitMirror::install(&kv_split_mirror_.view()); }
    if (ph == Phase::Verify && tree16_attention_ != nullptr && active_sequence_batch_ != 0) {
        // T16 dense-only tree verify (default off; bound only when the readiness gate is active):
        // stage this row's K/V columns into the lane's VRAM scratch and run the masked tree
        // attention. The chain append below is skipped, so no intermediate node writes the
        // persistent KV cache. Accepted path columns are committed after accept.
        const Tree16AttentionBinding& tb = *tree16_attention_;
        const std::int32_t tb_width = active_sequence_width_;
        if (tb.rows == nullptr || tb.batch != active_sequence_batch_ || tb.columns != tb_width ||
            tb_width * tb.batch != T) {
            throw std::logic_error("text: tree verify binding does not match the verify rectangle");
        }
        const int head_dim = static_cast<int>(dimension(config_.attention->head_dim));
        const int q_heads = static_cast<int>(dimension(config_.attention->num_attention_heads));
        const int kv_heads = static_cast<int>(dimension(config_.attention->num_key_value_heads));
        const auto tree_cache = batch_text_kv_->batch_layer_view(static_cast<std::uint32_t>(fidx));
        if (tree_cache.storage != KvCacheStorage::BFloat16) {
            throw std::logic_error("text: tree masked dense attention needs a BF16 paged KV cache");
        }
        const int logical_pages = tree_cache.block_tables.ne[0];
        const std::size_t q_row_elems =
            static_cast<std::size_t>(head_dim) * q_heads * static_cast<std::size_t>(tb_width);
        const std::size_t kv_row_elems =
            static_cast<std::size_t>(head_dim) * kv_heads * static_cast<std::size_t>(tb_width);
        const std::size_t kv_layer_bytes = tb.kv_layer_stride_bytes;
        const auto* table_rows = static_cast<const std::int32_t*>(kv_table_rows.data);
        for (std::int32_t row = 0; row < tb.batch; ++row) {
            const Tree16AttentionRow& tr = tb.rows[row];
            auto* k_scratch = static_cast<std::uint8_t*>(tr.kv_k) +
                              static_cast<std::size_t>(fidx) * kv_layer_bytes;
            auto* v_scratch = static_cast<std::uint8_t*>(tr.kv_v) +
                              static_cast<std::size_t>(fidx) * kv_layer_bytes;
            const auto* k_row = static_cast<const std::uint16_t*>(kn.data) + row * kv_row_elems;
            const auto* v_row = static_cast<const std::uint16_t*>(v.data) + row * kv_row_elems;
            const auto* q_row = static_cast<const std::uint16_t*>(qn.data) + row * q_row_elems;
            auto* out_row = static_cast<std::uint16_t*>(a.data) + row * q_row_elems;
            strata::kernels::df2_tree16_stage_kv_bf16(k_row, v_row, k_scratch, v_scratch, head_dim,
                                                      kv_heads, tb_width, 1, s);
            strata::kernels::df2_tree16_attention_masked_bf16(
                q_row, k_scratch, v_scratch, tr.cache_positions, tr.visible, tr.valid_nodes,
                tree_cache.k_pages.data, tree_cache.v_pages.data,
                static_cast<const std::int32_t*>(tree_cache.block_tables.data),
                table_rows + row, head_dim, q_heads, kv_heads, tb_width, 1, logical_pages,
                static_cast<float>(1.0 / std::sqrt(static_cast<double>(head_dim))), out_row, s);
        }
    } else if (active_sequence_batch_ != 0) {
        const std::int32_t width = active_sequence_width_;
        if (width <= 0 || width * active_sequence_batch_ != T) {
            throw std::logic_error("Text sequence batch binding does not match aggregate columns");
        }
        Tensor q_batch        = qn.view({dimension(config_.attention->head_dim),
                                         dimension(config_.attention->num_attention_heads), width,
                                         active_sequence_batch_});
        Tensor k_batch        = kn.view({dimension(config_.attention->head_dim),
                                         dimension(config_.attention->num_key_value_heads), width,
                                         active_sequence_batch_});
        Tensor v_batch        = v.view({dimension(config_.attention->head_dim),
                                        dimension(config_.attention->num_key_value_heads), width,
                                        active_sequence_batch_});
        Tensor a_batch        = a.view({dimension(config_.attention->head_dim),
                                        dimension(config_.attention->num_attention_heads), width,
                                        active_sequence_batch_});
        Tensor position_batch = cache_positions.view({width, active_sequence_batch_});
        const Tensor valid = active_valid_columns_ != nullptr ? *active_valid_columns_ : Tensor{};
        ops::causal_softmax_attention(
            q_batch, k_batch, v_batch, position_batch, valid, kv_table_rows,
            {dimension(config_.attention->head_dim),
             dimension(config_.attention->num_attention_heads),
             dimension(config_.attention->num_key_value_heads)},
            static_cast<float>(1.0 / std::sqrt(static_cast<double>(config_.attention->head_dim))),
            batch_text_kv_->batch_layer_view(fidx), *active_causal_attention_envelope_, work_,
            a_batch, ctx_.execution_view());
    } else {
        ops::causal_softmax_attention(
            qn, kn, v, cache_positions, Tensor{}, kv_table_rows,
            {dimension(config_.attention->head_dim),
             dimension(config_.attention->num_attention_heads),
             dimension(config_.attention->num_key_value_heads)},
            static_cast<float>(1.0 / std::sqrt(static_cast<double>(config_.attention->head_dim))),
            batch_text_kv_->batch_layer_view(fidx), *active_causal_attention_envelope_, work_, a,
            ctx_.execution_view());
    }
    if (mirror_ready) { detail::KvHostSplitMirror::install(nullptr); }
    // P4.2: read back the geometry the call above dispatched (read-only channel; one line under
    // NINFER_SPLIT_TIMING). Placed here because this is the only place a model can say "this
    // attention call's partition", and the record is written by that very call.
    kv_plan_report(fidx);
    ops::sigmoid_mul(gate, a, s);
    // The same file the sparse arm writes: the two arms' attention outputs are the S3 gate.
    qsa_dump_tensor("NINFER_QSA_LAYER_DUMP", "attention",
                    a.view({dimension(config_.attention->head_dim),
                            dimension(config_.attention->num_attention_heads), T}),
                    fidx, T, s);
    // This arm appends through the dense Op, so its K plane is the reference the byte gate compares
    // prepare's write against.
    qsa_dump_tensor("NINFER_QSA_KV_DUMP", "main_key",
                    batch_text_kv_->batch_layer_view(static_cast<std::uint32_t>(fidx)).k_pages, fidx,
                    0, s);
    qsa_dump_tensor("NINFER_QSA_KV_DUMP", "main_value",
                    batch_text_kv_->batch_layer_view(static_cast<std::uint32_t>(fidx)).v_pages, fidx,
                    0, s);

    {
        Tensor attn_out = a.view({dimension(config_.attention->query_width()), T});
        nan_probe_tensor("attn-out", attn_out, 100 + std::size_t(fidx), s);
        if (normalized != nullptr) {
            // The four-stream correction owns the residual, so the projection is a pure write.
            ops::linear(attn_out, p.output.weight, x, p.output.policy, work_, s);
        } else if (ops::w4a8_supported(p.output.weight, T)) {
            ops::w4a8_linear_add(attn_out, p.output.weight, x, work_, s);
        } else {
            ops::linear_add(attn_out, p.output.weight, x, p.output.policy, work_, s);
        }
        if (loop_hook_active_ && loop_hook_compact_ == fidx) {
            const int loop_N  = static_cast<int>(dimension(config_.hidden_size));
            const int loop_QW = static_cast<int>(dimension(config_.attention->query_width()));
            ninfer::loop::loop_lora_add_bf16(attn_out.data, loop_QW, x.data, loop_N, loop_hook_pass_,
                                             loop_hook_layer_, ninfer::loop::LoopTarget::kQsaO, T, s);
        }
    }
}

void TextContext::gdn_mix(const BlockParameters& w, Tensor& x, int gidx, Phase ph,
                          const Tensor* normalized) {
    const auto& p  = std::get<GdnParameters>(w.mixer);
    cudaStream_t s = ctx_.stream;
    const int T    = x.ne[1];
    // gated_workspace per-target LoRA hooks (v3 loop adapter): the step run_layers is running.
    const bool loop_hook = loop_hook_active_ && loop_hook_compact_ == gidx;
    const int loop_N  = static_cast<int>(dimension(config_.hidden_size));
    const int loop_hv = static_cast<int>(dimension(config_.gdn->linear_num_value_heads));
    const int loop_ZV = static_cast<int>(dimension(config_.gdn->value_width()));
    const int loop_C  = 2 * static_cast<int>(dimension(config_.gdn->key_width())) + loop_ZV;
    const auto loop_hook_add = [&](const Tensor& in, int in_ld, Tensor& out, int out_ld,
                                   ninfer::loop::LoopTarget target) {
        if (!loop_hook) { return; }
        ninfer::loop::loop_lora_add_bf16(in.data, in_ld, out.data, out_ld, loop_hook_pass_,
                                         loop_hook_layer_, target, T, s);
    };
    // NINFER_GDN_SKIP_* (diagnostic, single-token only): leave one stage of the GDN mixer out of the
    // step so its share of the per-token GPU time is read from the decode rate. Numbers are
    // meaningless with any of these set.
    static const bool gdn_skip_ctrl = std::getenv("NINFER_GDN_SKIP_CTRL") != nullptr;
    static const bool gdn_skip_proj = std::getenv("NINFER_GDN_SKIP_PROJ") != nullptr;
    static const bool gdn_skip_rec  = std::getenv("NINFER_GDN_SKIP_REC") != nullptr;
    static const bool gdn_skip_norm = std::getenv("NINFER_GDN_SKIP_NORM") != nullptr;
    static const bool gdn_skip_out  = std::getenv("NINFER_GDN_SKIP_OUT") != nullptr;
    // NINFER_GDN_OP_TIMING: the prefill mixer's host chain, one stamp per Op group. Host clock only:
    // no sync, no order change, so the sum is the CPU time the layer's submissions cost. Every stamp
    // starts at the layer start so a branch that skips a group reports zero rather than an epoch.
    static const bool gdn_op_timing = std::getenv("NINFER_GDN_OP_TIMING") != nullptr;
    std::array<std::chrono::steady_clock::time_point, 7> gdn_stamp{};
    if (gdn_op_timing) {
        gdn_stamp.fill(std::chrono::steady_clock::now());
    }

    const auto control = workspace::gdn_control(work_, config_, T);
    Tensor h           = normalized != nullptr ? *normalized : control.hidden;
    Tensor g           = control.g;
    Tensor beta        = control.beta;
    if (normalized != nullptr) {
        // The four-stream correction already produced the grouped norm, so only the two control
        // projections remain. A gated_workspace adapter's kGdnA/kGdnB LoRAs are added to the raw
        // (pre-epilogue) alpha/beta accumulators: run the projection in raw mode, add both deltas,
        // then apply the same -exp(a_log) * softplus(alpha + dt_bias) / sigmoid epilogue.
        if (!(gdn_skip_ctrl && T == 1)) {
            const auto& la = ninfer::loop::loop_adapter();
            const bool loop_ab = loop_hook &&
                                 (la.has_lora(loop_hook_pass_, loop_hook_layer_, ninfer::loop::LoopTarget::kGdnA) ||
                                  la.has_lora(loop_hook_pass_, loop_hook_layer_, ninfer::loop::LoopTarget::kGdnB));
            if (loop_ab) {
                ops::gdn_control_proj(h, p.control, p.a_log, p.dt_bias, {g, beta, true}, work_,
                                      ctx_.execution_view());
                ninfer::loop::loop_lora_add_bf16_f32(h.data, loop_N, static_cast<float*>(g.data),
                                                    loop_hv, loop_hook_pass_, loop_hook_layer_,
                                                    ninfer::loop::LoopTarget::kGdnA, T, s);
                ninfer::loop::loop_lora_add_bf16_f32(h.data, loop_N, static_cast<float*>(beta.data),
                                                    loop_hv, loop_hook_pass_, loop_hook_layer_,
                                                    ninfer::loop::LoopTarget::kGdnB, T, s);
                ninfer::loop::loop_gdn_control_epilogue(static_cast<float*>(g.data),
                                                        static_cast<float*>(beta.data),
                                                        static_cast<const float*>(p.a_log.data),
                                                        static_cast<const float*>(p.dt_bias.data),
                                                        loop_hv, T, s);
            } else {
                ops::gdn_control_proj(h, p.control, p.a_log, p.dt_bias, {g, beta}, work_,
                                      ctx_.execution_view());
            }
        }
    } else {
        if (!(gdn_skip_ctrl && T == 1)) {
            // Non-HC dense (qwen3_5 / Qwen3.8-27B): the residual is the single bf16 stream x. A
            // gated_workspace adapter's kGdnA/kGdnB LoRAs still land on the raw alpha/beta
            // accumulators, so normalize ourselves and run the raw projection + shared epilogue
            // exactly like the HC branch.
            const auto& la = ninfer::loop::loop_adapter();
            const bool loop_ab = loop_hook &&
                                 (la.has_lora(loop_hook_pass_, loop_hook_layer_, ninfer::loop::LoopTarget::kGdnA) ||
                                  la.has_lora(loop_hook_pass_, loop_hook_layer_, ninfer::loop::LoopTarget::kGdnB));
            if (loop_ab) {
                ops::rmsnorm(x, w.input_norm, config_.rms_norm_eps, true, h, s);
                ops::gdn_control_proj(h, p.control, p.a_log, p.dt_bias, {g, beta, true}, work_,
                                      ctx_.execution_view());
                ninfer::loop::loop_lora_add_bf16_f32(h.data, loop_N, static_cast<float*>(g.data),
                                                    loop_hv, loop_hook_pass_, loop_hook_layer_,
                                                    ninfer::loop::LoopTarget::kGdnA, T, s);
                ninfer::loop::loop_lora_add_bf16_f32(h.data, loop_N, static_cast<float*>(beta.data),
                                                    loop_hv, loop_hook_pass_, loop_hook_layer_,
                                                    ninfer::loop::LoopTarget::kGdnB, T, s);
                ninfer::loop::loop_gdn_control_epilogue(static_cast<float*>(g.data),
                                                        static_cast<float*>(beta.data),
                                                        static_cast<const float*>(p.a_log.data),
                                                        static_cast<const float*>(p.dt_bias.data),
                                                        loop_hv, T, s);
            } else {
                gdn_norm_control(x, w.input_norm, config_.rms_norm_eps, p, h, g, beta, work_,
                                 ctx_.execution_view());
            }
        }
    }

    nan_probe_tensor("gdn-h-in", h, gidx, s);
    if (gdn_op_timing) { gdn_stamp[1] = std::chrono::steady_clock::now(); }
    const bool dump_gdn = gdn_dump_wants(gidx);
    if (dump_gdn) {
        gdn_dump_plane("h", h, dimension(config_.hidden_size), T, gidx, s);
        gdn_dump_plane("g", g, dimension(config_.gdn->linear_num_value_heads), T, gidx, s);
        gdn_dump_plane("beta", beta, dimension(config_.gdn->linear_num_value_heads), T, gidx, s);
    }
    const auto projection = workspace::gdn_projection(work_, config_, T);    Tensor z  = projection.output_gate.view({dimension(config_.gdn->linear_value_head_dim),
                                             dimension(config_.gdn->linear_num_value_heads), T});
    Tensor qc = projection.query;
    Tensor kc = projection.key;
    Tensor vc = projection.value;
    // T16 GDN per-node (task-50): active only when the tree binding carries the GDN scratch and
    // host schedule mirrors. Outputs are produced in the recurrence section below (which also runs
    // the full-rectangle projection); the chain conv/recurrence branches are skipped.
    const bool tree_gdn_active = ph == Phase::Verify && tree16_attention_ != nullptr &&
                                 tree16_attention_->gdn_scratch != nullptr &&
                                 tree16_attention_->live_nodes_host != nullptr &&
                                 tree16_attention_->parents_host != nullptr &&
                                 tree16_attention_->batch == active_sequence_batch_ &&
                                 tree16_attention_->columns == active_sequence_width_;
    if (ph == Phase::Verify && !tree_gdn_active) {
        if (active_sequence_batch_ == 0 || active_linear_state_source_slots_ == nullptr) {
            throw std::logic_error(
                "Verify GDN requires an explicit sequence batch and state slots");
        }
        const std::int32_t width = active_sequence_width_;
        if (width <= 0 || width * active_sequence_batch_ != T) {
            throw std::logic_error("GDN sequence batch binding does not match aggregate columns");
        }
        if (gdn_state_action_ == GdnStateAction::UpdateInPlace &&
            active_linear_state_destination_slots_ == nullptr) {
            throw std::logic_error(
                "In-place batched GDN update requires bound destination state slots");
        }
        Tensor projection_input =
            h.view({dimension(config_.hidden_size), width, active_sequence_batch_});
        Tensor query_output =
            qc.view({dimension(config_.gdn->key_width()), width, active_sequence_batch_});
        Tensor key_output =
            kc.view({dimension(config_.gdn->key_width()), width, active_sequence_batch_});
        Tensor value_output =
            vc.view({dimension(config_.gdn->value_width()), width, active_sequence_batch_});
        Tensor gate_output =
            z.view({dimension(config_.gdn->value_width()), width, active_sequence_batch_});
        Tensor conv_states = state_.layer_view(static_cast<std::uint32_t>(gidx)).conv;
        const std::int64_t conv_state_stride =
            state_.conv_slot_stride_bytes() /
            static_cast<std::int64_t>(sizeof(std::uint16_t));
        const Tensor valid = active_valid_columns_ != nullptr ? *active_valid_columns_ : Tensor{};
        if (loop_hook) {
            // v3 gated_workspace hooks: the fused projection+convolution paths below hide the
            // pre-conv projection output the kGdnQkv/kGdnZ LoRAs have to land on. Run the same
            // composition the prefill path uses instead: project, add the two deltas, convolve
            // against the bound state slots. Everything here is device-only and graph safe.
            Tensor z_flat_hook = z.view({dimension(config_.gdn->value_width()), T});
            if (gdn_state_action_ == GdnStateAction::RecordForReplay) {
                if (replay_records_ == nullptr) {
                    throw std::logic_error("Replay-record GDN has no record storage");
                }
                GdnReplayRecordLayer records =
                    replay_records_->layer_for_pass(gidx, loop_pass_index_, active_sequence_batch_);
                Tensor record_flat(records.conv.data, records.conv.dtype, {loop_C, T});
                gdn_projection(h, p, record_flat, z_flat_hook, work_, s);
                loop_hook_add(h, loop_N, record_flat, loop_C, ninfer::loop::LoopTarget::kGdnQkv);
                loop_hook_add(h, loop_N, z_flat_hook, loop_ZV, ninfer::loop::LoopTarget::kGdnZ);
                // The record plane is the packed [channels, width, rows] projection; the record
                // launch reads it and leaves the history alone.
                ops::detail::gdn_projected_conv_record_launch(
                    records.conv, p.convolution, conv_states, valid,
                    *active_linear_state_source_slots_, query_output, key_output, value_output, s,
                    conv_state_stride);
            } else {
                Tensor qkv = workspace::gdn_prefill_conv(work_, config_, T);
                gdn_projection(h, p, qkv, z_flat_hook, work_, s);
                loop_hook_add(h, loop_N, qkv, loop_C, ninfer::loop::LoopTarget::kGdnQkv);
                loop_hook_add(h, loop_N, z_flat_hook, loop_ZV, ninfer::loop::LoopTarget::kGdnZ);
                Tensor projected = qkv.view({loop_C, width, active_sequence_batch_});
                ops::detail::gdn_projected_conv_snapshot_launch(
                    projected, p.convolution, conv_states, valid,
                    *active_linear_state_source_slots_, *active_linear_state_destination_slots_,
                    query_output, key_output, value_output, s, conv_state_stride);
            }
        } else if (gdn_state_action_ == GdnStateAction::RecordForReplay) {
            if (replay_records_ == nullptr) {
                throw std::logic_error("Replay-record GDN has no record storage");
            }
            GdnReplayRecordLayer records =
                replay_records_->layer_for_pass(gidx, loop_pass_index_, active_sequence_batch_);
            gdn_projection_record(projection_input, p, *config_.gdn, conv_states, valid,
                                  *active_linear_state_source_slots_, records.conv, query_output,
                                  key_output, value_output, gate_output, work_, s,
                                  conv_state_stride);
        } else if (width > 1) {
            // The merged prefill rectangle (UpdateInPlace, W>1; only prefill_batch binds this).
            // It runs the single-lane prefill chunk's own conv form per row: the aggregate
            // projection at the rectangle's column count, then the SAME causal_conv1d_silu_split op
            // on each row's slice with that row's state slots. The conv outputs and the
            // destination conv state are therefore the single-lane results by construction - no
            // snapshot column scratch is borrowed from the state pool, so the pass needs no slot
            // spans, and the state lands in the row's destination slot where the fork settle
            // expects it.
            if (active_valid_columns_host_.empty() ||
                active_linear_state_source_slots_host_.empty() ||
                active_linear_state_destination_slots_host_.empty()) {
                throw std::logic_error(
                    "merged prefill GDN requires the pass's host state bindings");
            }
            Tensor qkv = workspace::gdn_prefill_conv(work_, config_, T);
            Tensor z_flat = z.view({dimension(config_.gdn->value_width()), T});
            gdn_projection(h, p, qkv, z_flat, work_, s);
            loop_hook_add(h, loop_N, qkv, loop_C, ninfer::loop::LoopTarget::kGdnQkv);
            loop_hook_add(h, loop_N, z_flat, loop_ZV, ninfer::loop::LoopTarget::kGdnZ);
            // Column-window helper: the split op takes writable Tensor& operands and Tensor::slice
            // returns a temporary, so each row's window is built explicitly from the base pointer.
            const auto row_window = [](Tensor& source, std::int32_t first, std::int32_t columns) {
                return Tensor(
                    static_cast<char*>(source.data) +
                        static_cast<std::size_t>(first) * source.nb[1],
                    source.dtype, {source.ne[0], columns});
            };
            for (std::int32_t row = 0; row < active_sequence_batch_; ++row) {
                const std::int32_t count = active_valid_columns_host_[static_cast<std::size_t>(row)];
                const std::int32_t base  = row * width;
                Tensor conv_state_in =
                    state_.conv_slot(static_cast<std::uint32_t>(gidx),
                                     active_linear_state_source_slots_host_[static_cast<std::size_t>(row)]);
                Tensor conv_state_out = state_.conv_slot(
                    static_cast<std::uint32_t>(gidx),
                    active_linear_state_destination_slots_host_[static_cast<std::size_t>(row)]);
                Tensor query_out   = row_window(qc, base, count);
                Tensor key_out     = row_window(kc, base, count);
                Tensor value_out   = row_window(vc, base, count);
                Tensor projected_in = row_window(qkv, base, count);
                ops::causal_conv1d_silu_split(projected_in, p.convolution, conv_state_in,
                                              conv_state_out, query_out, key_out, value_out, s);
            }
        } else {
            if (!(gdn_skip_proj && T == 1)) {
                gdn_projection_snapshot(projection_input, p, *config_.gdn, conv_states, valid,
                                        *active_linear_state_source_slots_,
                                        *active_linear_state_destination_slots_, query_output,
                                        key_output, value_output, gate_output, work_, s,
                                        conv_state_stride);
            }
        }
    } else if (tree_gdn_active) {
        // Tree GDN: projection, per-node conv/recurrent and records are produced by
        // tree16_gdn_verify in the recurrence section below.
    } else {
        Tensor qkv    = workspace::gdn_prefill_conv(work_, config_, T);
        Tensor z_flat = z.view({dimension(config_.gdn->value_width()), T});
        // Diagnosis: a finite sentinel in the projection's destinations shows whether a token column
        // the probe reports as NaN was computed or simply never written.
        if (probe_env("NINFER_NAN_PROBE_FILL") != nullptr) {
            CUDA_CHECK(cudaMemsetAsync(qkv.data, 0x80, qkv.bytes(), s));
        }
        gdn_projection(h, p, qkv, z_flat, work_, s);
        loop_hook_add(h, loop_N, qkv, loop_C, ninfer::loop::LoopTarget::kGdnQkv);
        loop_hook_add(h, loop_N, z_flat, loop_ZV, ninfer::loop::LoopTarget::kGdnZ);
    if (gdn_op_timing) { gdn_stamp[2] = std::chrono::steady_clock::now(); }
        if (dump_gdn) {
            gdn_dump_plane("qkv", qkv,
                           dimension(config_.gdn->key_width()) * 2 +
                               dimension(config_.gdn->value_width()),
                           T, gidx, s);
        }
        Tensor conv_state_in =
            state_.conv_slot(static_cast<std::uint32_t>(gidx), linear_state_source_slot_);
        Tensor conv_state_out =
            state_.conv_slot(static_cast<std::uint32_t>(gidx), linear_state_destination_slot_);
        nan_probe_tensor("gdn-qkv-in", qkv, gidx, s);
        nan_probe_tensor("gdn-conv-in-state", conv_state_in, gidx, s);
        ops::causal_conv1d_silu_split(qkv, p.convolution, conv_state_in, conv_state_out, qc, kc, vc,
                                      s);
        nan_probe_tensor("gdn-kc", kc, gidx, s);
    if (gdn_op_timing) { gdn_stamp[3] = std::chrono::steady_clock::now(); }
    }
    nan_probe_tensor("gdn-qc", qc, gidx, s);
    nan_probe_tensor("gdn-vc", vc, gidx, s);
    nan_probe_tensor("gdn-gate", z.view({dimension(config_.gdn->value_width()), T}), gidx, s);
    if (dump_gdn) {
        gdn_dump_plane("qc", qc, dimension(config_.gdn->key_width()), T, gidx, s);
        gdn_dump_plane("kc", kc, dimension(config_.gdn->key_width()), T, gidx, s);
        gdn_dump_plane("vc", vc, dimension(config_.gdn->value_width()), T, gidx, s);
        gdn_dump_plane("z", z.view({dimension(config_.gdn->value_width()), T}),
                       dimension(config_.gdn->value_width()), T, gidx, s);
    }

    Tensor q_recurrent = qc.view({dimension(config_.gdn->linear_key_head_dim),
                                  dimension(config_.gdn->linear_num_key_heads), T});
    Tensor k_recurrent = kc.view({dimension(config_.gdn->linear_key_head_dim),
                                  dimension(config_.gdn->linear_num_key_heads), T});

    // The artifact states the value heads in HF's grouped order (the converter applies the one
    // permutation llama.cpp's tiled layout needs), so the recurrence's head pairing is read
    // straight from the projected tensors.

    Tensor vv = vc.view({dimension(config_.gdn->linear_value_head_dim),
                         dimension(config_.gdn->linear_num_value_heads), T});
    Tensor o  = workspace::gdn_recurrent_output(work_, config_, T)
                   .view({dimension(config_.gdn->linear_value_head_dim),
                          dimension(config_.gdn->linear_num_value_heads), T});
    if (tree_gdn_active) {
        // T16 GDN per-node verify: DFS schedule per row (host parent array), working + saved state
        // copies in the lane's VRAM GDN scratch, persistent StateImage read-only. Records for the
        // accepted-path fold are written into the existing ReplaySSM plane.
        const Tree16AttentionBinding& tb = *tree16_attention_;
        const std::int32_t width = active_sequence_width_;
        if (replay_records_ == nullptr) {
            throw std::logic_error("Tree verify GDN needs the ReplaySSM record planes");
        }
        if (tb.state_source_slots_host == nullptr || tb.gdn_scratch == nullptr ||
            active_sequence_batch_ > 8) {
            throw std::logic_error("Tree verify GDN binding is incomplete");
        }
        std::array<Tree16GdnRowPlan, 8> plans{};
        std::array<Tree16GdnRow, 8> rows{};
        for (std::int32_t row = 0; row < active_sequence_batch_; ++row) {
            const std::int32_t* parent =
                tb.parents_host + static_cast<std::size_t>(row) * static_cast<std::size_t>(width);
            if (!tree16_gdn_plan_row(parent, tb.live_nodes_host[row], width,
                                     plans[static_cast<std::size_t>(row)])) {
                throw std::logic_error("Tree verify GDN parent plan is invalid");
            }
            rows[static_cast<std::size_t>(row)] = {
                &plans[static_cast<std::size_t>(row)],
                tb.state_source_slots_host[row],
                tb.state_destination_slots_host != nullptr ? tb.state_destination_slots_host[row]
                                                           : tb.state_source_slots_host[row],
                tb.gdn_scratch[row]};
        }
        const Tree16GdnVerifyBinding binding{
            rows.data(), active_sequence_batch_, width, tb.gdn_state_copies,
            const_cast<GdnReplayRecords*>(replay_records_), gidx};
        const Tensor conv_layer = state_.layer_view(static_cast<std::uint32_t>(gidx)).conv;
        const Tensor rec_layer = state_.layer_view(static_cast<std::uint32_t>(gidx)).recurrent;
        Tensor z_flat_tree = z.view({dimension(config_.gdn->value_width()), T});
        Tensor o_flat_tree = o.view({dimension(config_.gdn->value_width()), T});
        tree16_gdn_verify(h, p, *config_.gdn, g, beta, conv_layer, rec_layer,
                          state_.conv_slot_stride_bytes(), state_.recurrent_slot_stride_bytes(),
                          binding, work_, ctx_.execution_view(), qc, kc, vc, z_flat_tree,
                          o_flat_tree);
    } else if (ph == Phase::Verify) {
        Tensor recurrent_states  = state_.layer_view(static_cast<std::uint32_t>(gidx)).recurrent;
        const std::int64_t recurrent_state_stride =
            state_.recurrent_slot_stride_bytes() / static_cast<std::int64_t>(sizeof(float));
        const std::int32_t width = active_sequence_width_;
        Tensor q_batch           = q_recurrent.view({dimension(config_.gdn->linear_key_head_dim),
                                                     dimension(config_.gdn->linear_num_key_heads), width,
                                                     active_sequence_batch_});
        Tensor k_batch           = k_recurrent.view({dimension(config_.gdn->linear_key_head_dim),
                                                     dimension(config_.gdn->linear_num_key_heads), width,
                                                     active_sequence_batch_});
        Tensor v_batch           = vv.view({dimension(config_.gdn->linear_value_head_dim),
                                            dimension(config_.gdn->linear_num_value_heads), width,
                                            active_sequence_batch_});
        Tensor g_batch =
            g.view({dimension(config_.gdn->linear_num_value_heads), width, active_sequence_batch_});
        Tensor beta_batch = beta.view(
            {dimension(config_.gdn->linear_num_value_heads), width, active_sequence_batch_});
        Tensor out_batch =
            o.view({dimension(config_.gdn->linear_value_head_dim),
                    dimension(config_.gdn->linear_num_value_heads), width, active_sequence_batch_});
        const Tensor valid = active_valid_columns_ != nullptr ? *active_valid_columns_ : Tensor{};
        if (gdn_state_action_ == GdnStateAction::RecordForReplay) {
            GdnReplayRecordLayer records =
                replay_records_->layer_for_pass(gidx, loop_pass_index_, active_sequence_batch_);
            ops::gated_delta_net_replay_record(
                q_batch, k_batch, v_batch, g_batch, beta_batch,
                static_cast<float>(
                    1.0 / std::sqrt(static_cast<double>(config_.gdn->linear_key_head_dim))),
                recurrent_states, valid, *active_linear_state_source_slots_, records.key,
                records.value, records.gate, out_batch, s, recurrent_state_stride);
        } else if (width > 1) {
            // The merged rectangle's recurrence runs each row through the same kernel its
            // single-lane counterpart runs (chunked above the minimum, sequential below), with
            // the row's own state slots and live prefix - the entry whose op-level contract is
            // per-row bit-identity with gated_delta_net.
            ops::gated_delta_net_batch(
                q_batch, k_batch, v_batch, g_batch, beta_batch,
                static_cast<float>(
                    1.0 / std::sqrt(static_cast<double>(config_.gdn->linear_key_head_dim))),
                /*normalize_qk=*/true, work_, recurrent_states, valid,
                *active_linear_state_source_slots_, *active_linear_state_destination_slots_,
                out_batch, ctx_.execution_view(), recurrent_state_stride);
        } else {
            if (!(gdn_skip_rec && T == 1)) {
                ops::gated_delta_net_batch_update(
                    q_batch, k_batch, v_batch, g_batch, beta_batch,
                    static_cast<float>(
                        1.0 / std::sqrt(static_cast<double>(config_.gdn->linear_key_head_dim))),
                    /*normalize_qk=*/true, recurrent_states, *active_linear_state_source_slots_,
                    *active_linear_state_destination_slots_, out_batch, s,
                    recurrent_state_stride);
            }
        }
    } else {
        Tensor recurrent_state_in =
            state_.recurrent_slot(static_cast<std::uint32_t>(gidx), linear_state_source_slot_);
        Tensor recurrent_state_out =
            state_.recurrent_slot(static_cast<std::uint32_t>(gidx), linear_state_destination_slot_);
        ops::gated_delta_net(q_recurrent, k_recurrent, vv, g, beta,
                             static_cast<float>(1.0 / std::sqrt(static_cast<double>(
                                                          config_.gdn->linear_key_head_dim))),
                             /*normalize_qk=*/true, work_, recurrent_state_in, recurrent_state_out,
                             o, ctx_.execution_view());
    }
    if (ph == Phase::Verify && active_sequence_batch_ > 0) {
        // The recurrence's own output per column: a column that did not start from its predecessor's
        // state reads at the noise floor here, before any gate or projection can hide it.
        Tensor o4 = o.view({dimension(config_.gdn->linear_value_head_dim),
                            dimension(config_.gdn->linear_num_value_heads), active_sequence_width_,
                            active_sequence_batch_});
        verify_column_probe("gdn-out", o4,
                            dimension(config_.gdn->linear_value_head_dim) *
                                dimension(config_.gdn->linear_num_value_heads),
                            static_cast<std::int32_t>(o4.nb[2]), active_sequence_width_,
                            static_cast<std::int32_t>(gidx), s);
    }

    // Diagnosis (NINFER_NAN_PROBE only): re-read the conv outputs after the recurrence, so a NaN
    // that only shows up here is an overwrite by the scan's own scratch rather than a conv result.
    if (gdn_op_timing) { gdn_stamp[4] = std::chrono::steady_clock::now(); }
    nan_probe_tensor("gdn-qc-post", qc, gidx, s);
    nan_probe_tensor("gdn-vc-post", vc, gidx, s);

    Tensor on = workspace::gdn_normalized_output(work_, config_, T)
                    .view({dimension(config_.gdn->linear_value_head_dim),
                           dimension(config_.gdn->linear_num_value_heads), T});
    // The artifact names the output gate's activation, and the parse already resolved that name
    // against the family's identity: `sigmoid` for a family whose reference applies the sigmoid to
    // the gate, the rectified gate this path has always used otherwise. Keeping the choice in the
    // config means a wrong gate can never scale every linear-attention layer.
    switch (config_.gdn_gate) {
    case GdnGateKind::Silu:
        if (!(gdn_skip_norm && T == 1)) {
            ops::silu_gated_rmsnorm(o, p.norm, z, config_.rms_norm_eps, on, ctx_.execution_view());
        }
        break;
    case GdnGateKind::Sigmoid:
        ops::sigmoid_gated_rmsnorm(o, p.norm, z, config_.rms_norm_eps, on, ctx_.execution_view());
        break;
    }
    if (gdn_op_timing) { gdn_stamp[5] = std::chrono::steady_clock::now(); }
    // Ledger 213: the probe's base vs the tensor the kernel wrote into. If they differ, the
    // "first=0 all bad" reading is an artifact of the probe seeing a different buffer.
    if (probe_env("NINFER_PTR_CHECK") != nullptr) {
        const auto v = o.view({dimension(config_.gdn->value_width()), T});
        std::fprintf(stderr, "[ptr] gidx=%d o.data=%p view.data=%p o.nb0=%lld view.nb0=%lld T=%d\n",
                     gidx, o.data, v.data, static_cast<long long>(o.nb[0]),
                     static_cast<long long>(v.nb[0]), int(T));
        std::fflush(stderr);
    }
    nan_probe_tensor("gdn-recurrent-o",
                     o.view({dimension(config_.gdn->value_width()), T}), gidx, s);
    nan_probe_tensor("gdn-normed-on",
                     on.view({dimension(config_.gdn->value_width()), T}), gidx, s);
    if (dump_gdn) {
        gdn_dump_plane("o", o.view({dimension(config_.gdn->value_width()), T}),
                       dimension(config_.gdn->value_width()), T, gidx, s);
        gdn_dump_plane("on", on.view({dimension(config_.gdn->value_width()), T}),
                       dimension(config_.gdn->value_width()), T, gidx, s);
    }

    {
        // The output projection's columns are in the same grouped order as the value heads.
        Tensor gdn_out = on.view({dimension(config_.gdn->value_width()), T});
        if (normalized != nullptr) {
            ops::linear(gdn_out, p.output.weight, x, p.output.policy, work_, s);
        } else if (ops::w4a8_supported(p.output.weight, T)) {
            ops::w4a8_linear_add(gdn_out, p.output.weight, x, work_, s);
        } else {
            if (!(gdn_skip_out && T == 1)) {
                ops::linear_add(gdn_out, p.output.weight, x, p.output.policy, work_, s);
            }
        }
        // kGdnOut: the adapter's out_proj LoRA reads the gated/normalized recurrent output and adds
        // to the projection result already in x (the block product).
        loop_hook_add(gdn_out, loop_ZV, x, loop_N, ninfer::loop::LoopTarget::kGdnOut);
    }
    if (gdn_op_timing) {
        gdn_stamp[6] = std::chrono::steady_clock::now();
        const auto ms = [&](int a, int b) {
            return std::chrono::duration<double, std::milli>(gdn_stamp[b] - gdn_stamp[a]).count();
        };
        std::fprintf(stderr,
                     "[gdn-t] layer=%d host: control=%.3f proj=%.3f conv=%.3f rec=%.3f norm=%.3f "
                     "out=%.3f total=%.3f ms" "\n",
                     gidx, ms(0, 1), ms(1, 2), ms(2, 3), ms(3, 4), ms(4, 5), ms(5, 6), ms(0, 6));
        std::fflush(stderr);
    }
}

ops::SparseMoeHints TextContext::next_projection_hints(int layer) const {
    const auto next = static_cast<std::size_t>(layer) + 1;
    return next < parameters_.text.layers.size() ? parameters_.text.layers[next].projection_prefetch
                                                 : ops::SparseMoeHints{};
}

void TextContext::mlp_tail(const BlockParameters& weights, Tensor& x, Phase phase,
                           const ops::SparseMoeHints& hints, int layer,
                           const Tensor* normalized) {
    Tensor h = normalized != nullptr ? *normalized
                                     : workspace::post_mixer_hidden(work_, config_, x.ne[1]);
    if (normalized == nullptr)
        ops::rmsnorm(x, weights.post_attention_norm, config_.rms_norm_eps, true, h, ctx_.stream);
    // [P1 probe] optional per-token int8 activation round-trip (NINFER_ACT_A8)
    ops::act_quant_a8_roundtrip_bf16(h.data, h.ne[0], h.ne[1], ctx_.stream);
    // Q68b: hand the NEXT layer's routed block in, so the prediction computed after this layer's
    // residual is the one that layer will consume. Layer indices here are the block ordinal, which is
    // also the expert bank's index, so `+1` names both.
    const auto next = static_cast<std::size_t>(layer) + 1;
    const RoutedMoeParameters* predict_next = nullptr;
    if (next < parameters_.text.layers.size()) {
        const auto& ffn_next = parameters_.text.layers[next].ffn;
        if (const auto* moe_next = std::get_if<RoutedMoeParameters>(&ffn_next)) {
            predict_next = moe_next;
        }
        if (layer == 0 && probe_env("NINFER_EXPERT_TIMING") != nullptr) {
            std::fprintf(stderr, "[pred] probe layer=0 this.variant=%zu next.variant=%zu stream=%d\n",
                         weights.ffn.index(), ffn_next.index(),
                         predict_next != nullptr && predict_next->stream != nullptr ? 1 : 0);
            std::fflush(stderr);
        }
    }
    // P2: a prefill chunk is hundreds of tokens wide. Scoring the next layer's router on it would cost
    // a full routing pass per layer to produce a set that the layer it is for will overrun in the same
    // call, so no prediction is requested there. Before P2 the width test inside predict_next_layer
    // did this by accident (`ne[1] != 1`); making it explicit is what allows the decode and verify
    // rectangles - one token, or one anchor plus the draft window - to predict at all.
    // V13 P3m: the prefill plan re-enables it deliberately. Here the "prediction" is the same router
    // the next layer will run, scored on the residual this layer just produced, so the set is exact -
    // and reading it one layer early is what lets the next layer's upload run under its attention
    // and router instead of in front of its GEMM.
    static const bool prefill_plan = [] {
        const char* v = probe_env("NINFER_PREFILL_PLAN");
        return v != nullptr && *v != '\0' && std::strtol(v, nullptr, 10) != 0;
    }();
    if (phase == Phase::Prefill && !prefill_plan) { predict_next = nullptr; }
    // P2/`prev`: this layer's neighbours were recorded by their own ensure(). Hand the next layer's
    // recorded set to its region NOW - before this layer's routed GEMM is queued - so the copies run
    // under this layer's compute instead of after it. This is the one placement order that can beat
    // the demand path, and the reason the signal switch exists.
    if (predict_next != nullptr && predict_next->stream) {
        predict_next->stream->stage_history(ctx_.stream);
    }
    ffn(h, weights.ffn, x, hints, work_, ctx_.execution_view(), false,
        // Q68b probe: score this layer's router against the residual stream the previous layer left
        // behind, then record this layer's own for the next one. Both calls are no-ops unless
        // NINFER_LAYER_PROBE=2.
        router_probe_input(ctx_.execution_view().device()), predict_next,
        loop_hook_active_ ? loop_hook_pass_ : -1,
        loop_hook_active_ ? static_cast<int>(loop_hook_layer_) : -1);
    router_probe_save(x);
    // Q30/P6: the prediction is handed to the next layer's region right here, between the layers, so
    // the copy is in flight before that layer's kernels are queued. Doing it in the next layer's
    // ensure() is too late: by then its routes are known and the "prediction" is the demand set.
    if (predict_next != nullptr && predict_next->stream) {
        predict_next->stream->stage_predicted(ctx_.stream);
    }
}

namespace {
// NINFER_LAYER_GPU (diagnostic): one event per layer boundary. Created before any capture, recorded
// while the decode step is captured (so they become event nodes and fire on every replay), and read
// once after a few replays by ninfer_layer_gpu_report(). Nothing is synchronised on the hot path.
struct LayerGpuEvents {
    cudaEvent_t events[64] = {};
    bool created = false;
    bool recorded = false;
    int layers = 0;
    bool reported = false;
};
LayerGpuEvents& layer_gpu_events() {
    static LayerGpuEvents state;
    return state;
}
bool layer_gpu_enabled() {
    static const bool on = std::getenv("NINFER_LAYER_GPU") != nullptr;
    return on;
}
} // namespace

namespace {
// NINFER_PREFILL_GPU (diagnostic): the prefill path has no capture to hang layer events on, so the
// chunk records its own boundary events and reports one phase table after the layer loop. A step
// marks six boundaries (begin / after PLE / after the mixer / after the correction / after the FFN /
// layer end); the report sums each interval over the chunk. Observation only - nothing synchronises
// until the report, and the encodings and launches are untouched.
struct PrefillGpuEvents {
    static constexpr int kSteps  = 64;
    static constexpr int kMarks  = 6;
    cudaEvent_t events[kSteps * kMarks] = {};
    bool created = false;
    bool enabled = false;
    int steps    = 0;
    bool reported = false;
};
PrefillGpuEvents& prefill_gpu_events() {
    static PrefillGpuEvents state;
    return state;
}
bool prefill_gpu_enabled() {
    static const bool on = std::getenv("NINFER_PREFILL_GPU") != nullptr;
    return on;
}
void prefill_gpu_begin(cudaStream_t stream) {
    (void)stream;
    auto& state = prefill_gpu_events();
    if (!prefill_gpu_enabled()) { return; }
    if (!state.created) {
        for (auto& event : state.events) { (void)cudaEventCreate(&event); }
        state.created = true;
    }
    state.reported = false;
    // One report per prefill chunk: the chunk's own layer loop runs 40 steps, and the 64-slot event
    // ring was previously consumed by the first chunk of the process only (warmup), so every later
    // chunk's [prefill-gpu] line was silently skipped. Reset the cursor with the report flag.
    state.steps = 0;
}
void prefill_gpu_step_begin(cudaStream_t stream) {
    auto& state = prefill_gpu_events();
    if (!state.created || state.steps >= PrefillGpuEvents::kSteps) { return; }
    cudaStreamCaptureStatus capture_state = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &capture_state) == cudaSuccess &&
        capture_state != cudaStreamCaptureStatusNone) {
        // Event records inside a capture become graph nodes; this probe only reports eager runs.
        state.created = false;
        return;
    }
    (void)cudaEventRecord(state.events[state.steps * PrefillGpuEvents::kMarks], stream);
}
void prefill_gpu_mark(int mark, cudaStream_t stream) {
    auto& state = prefill_gpu_events();
    if (!state.created || state.steps >= PrefillGpuEvents::kSteps) { return; }
    (void)cudaEventRecord(state.events[state.steps * PrefillGpuEvents::kMarks + mark], stream);
}
void prefill_gpu_step_end(cudaStream_t stream) {
    auto& state = prefill_gpu_events();
    if (!state.created || state.steps >= PrefillGpuEvents::kSteps) { return; }
    (void)cudaEventRecord(state.events[state.steps * PrefillGpuEvents::kMarks + PrefillGpuEvents::kMarks - 1], stream);
    ++state.steps;
}
void prefill_gpu_report(std::int32_t tokens) {
    auto& state = prefill_gpu_events();
    if (!state.created || state.reported || state.steps == 0) { return; }
    state.reported = true;
    (void)cudaEventSynchronize(
        state.events[state.steps * PrefillGpuEvents::kMarks - 1]);
    double sum[PrefillGpuEvents::kMarks] = {};
    double total = 0.0;
    for (int step = 0; step < state.steps; ++step) {
        for (int mark = 1; mark < PrefillGpuEvents::kMarks; ++mark) {
            float ms = 0.0F;
            if (cudaEventElapsedTime(
                    &ms, state.events[step * PrefillGpuEvents::kMarks + mark - 1],
                    state.events[step * PrefillGpuEvents::kMarks + mark]) != cudaSuccess) {
                continue;
            }
            sum[mark - 1] += static_cast<double>(ms);
            total += static_cast<double>(ms);
        }
    }
    std::fprintf(stderr,
                 "[prefill-gpu] tokens=%d steps=%d total=%.2f ms | ple=%.2f mixer=%.2f post=%.2f "
                 "ffn=%.2f tail=%.2f\n",
                 tokens, state.steps, total, sum[0], sum[1], sum[2], sum[3], sum[4]);
    std::fflush(stderr);
}
} // namespace

extern "C" void ninfer_layer_gpu_report() {
    if (!layer_gpu_enabled()) { return; }
    auto& state = layer_gpu_events();
    if (!state.created || !state.recorded || state.reported || state.layers <= 0) { return; }
    state.reported = true;
    (void)cudaEventSynchronize(state.events[state.layers]);
    float total = 0.0F;
    (void)cudaEventElapsedTime(&total, state.events[0], state.events[state.layers]);
    std::fprintf(stderr, "[layer-gpu] layers=%d total=%.3f ms\n", state.layers,
                 static_cast<double>(total));
    for (int i = 0; i < state.layers; ++i) {
        float span = 0.0F;
        (void)cudaEventElapsedTime(&span, state.events[i], state.events[i + 1]);
        std::fprintf(stderr, "[layer-gpu] layer=%d gpu=%.3f ms\n", i, static_cast<double>(span));
    }
    std::fflush(stderr);
}

template <class Tap>
void TextContext::run_layers(Tensor& x, Phase ph, Tap& tap) {
    // Loop adapter: a loaded, non-bypassed adapter drives the looped schedule. There is no
    // experiment env gate; stock T=1 is the runtime bypass that /control/loop can leave.
    const bool prefill = ph == Phase::Prefill;
    const auto nan_probe = [&](const char* tag, const Tensor& value, std::size_t layer) {
        if (probe_env("NINFER_NAN_PROBE") == nullptr || value.data == nullptr) { return; }
        cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(ctx_.stream, &capture_status) == cudaSuccess &&
            capture_status != cudaStreamCaptureStatusNone) {
            return;
        }
        const auto rows = value.ne[0], cols = value.ne[1];
        std::vector<std::uint16_t> host(static_cast<std::size_t>(rows) * cols);
        core::copy_bytes(host.data(), value.data, host.size() * sizeof(std::uint16_t),
                         core::TransferDirection::DeviceToHost, ctx_.stream);
        CUDA_CHECK(cudaStreamSynchronize(ctx_.stream));
        std::size_t bad = 0;
        int first = -1;
        for (int c = 0; c < cols; ++c) {
            std::size_t token_bad = 0;
            for (int r = 0; r < rows; ++r) {
                const auto bits = host[static_cast<std::size_t>(c) * rows + r];
                if ((bits & 0x7f80U) == 0x7f80U && (bits & 0x7fU) != 0U) { ++token_bad; }
            }
            if (token_bad != 0) {
                ++bad;
                if (first < 0) { first = c; }
            }
        }
        std::fprintf(stderr, "[nan-probe] layer=%zu %s columns=%d bad_columns=%zu first=%d\n", layer,
                     tag, cols, bad, first);
        std::fflush(stderr);
    };
    // Qwen4Exp: the embedding becomes four residual streams once, and every block reads a folded
    // single-stream view of them. The tensors are roots of the call, so they are allocated here and
    // live to its end; the plan reserves them from the same recipe in the same order.
    // Loop adapter: remember the pass-0 scalar state slots before any recurrent pass rebinds them
    // (the single-row chunked prefill path reads them; set by the caller).
    loop_base_source_slot_      = linear_state_source_slot_;
    loop_base_destination_slot_ = linear_state_destination_slot_;
    loop_pass_bindings_pass_    = 0;
    loop_plain_residual_        = hc_enabled() ? nullptr : x.data;
    if (hc_enabled()) hc_stem(x, x.ne[1]);
    {
        auto& gpu = layer_gpu_events();
        if (layer_gpu_enabled()) {
            cudaStreamCaptureStatus capture_state = cudaStreamCaptureStatusNone;
            const bool capturing =
                cudaStreamIsCapturing(ctx_.stream, &capture_state) == cudaSuccess &&
                capture_state != cudaStreamCaptureStatusNone;
            if (!gpu.created && !capturing) {
                for (auto& event : gpu.events) { (void)cudaEventCreate(&event); }
                gpu.created = true;
            }
            if (gpu.created && capturing && !gpu.recorded) {
                gpu.layers = static_cast<int>(parameters_.text.layers.size());
                (void)cudaEventRecord(gpu.events[0], ctx_.stream);
                gpu.recorded = true;
            }
        }
    }
    // Dual-coda LoRA targets: the owner's adapter attaches block-output LoRAs (kAttn after the token
    // mixer, kMlp after the MoE block) on every extra-pass core layer and on the coda layers. The
    // pass-0 prelude and the pass-0 core have no LoRA, which is what makes T=1 bit-identical.
    const auto loop_lora_applies = [&](const ninfer::loop::LoopStep& step) {
        const auto& adapter = ninfer::loop::loop_adapter();
        if (!adapter.loaded() || ninfer::loop::loop_adapter_bypass()) {
            return false;
        }
        if (step.pass >= 1) { return true; }
        return step.layer >= adapter.core_end;
    };
    const auto loop_lora_add_block = [&](const ninfer::loop::LoopStep& step,
                                         ninfer::loop::LoopTarget target, std::int32_t tokens) {
        if (!hc_enabled() || hc_.input.data == nullptr || hc_.output.data == nullptr) { return; }
        const int width = static_cast<int>(dimension(config_.hidden_size));
        const auto& adapter = ninfer::loop::loop_adapter();
        if (loop_cd_flag_gating_enabled() && active_loop_cd_flags_ != nullptr &&
            adapter.dual_coda && step.pass == 0 &&
            step.layer >= adapter.core_end) {
            if (active_loop_cd_flags_->dtype != DType::FP32 ||
                active_loop_cd_flags_->numel() < tokens) {
                throw std::logic_error("loop CD flags do not match the coda token count");
            }
            ninfer::loop::loop_lora_add_gated_bf16(
                hc_.input.data, width, hc_.output.data, width, step.pass, step.layer, target,
                tokens, ctx_.stream, static_cast<const float*>(active_loop_cd_flags_->data));
            return;
        }
        ninfer::loop::loop_lora_add_bf16(hc_.input.data, width, hc_.output.data, width, step.pass,
                                         step.layer, target, tokens, ctx_.stream);
    };
    const auto run_one_layer = [&](const ninfer::loop::LoopStep& step) {
        const std::size_t layer = static_cast<std::size_t>(step.layer);
        // Loop pass >= 1: the residual is rebuilt (or mixed) from the anchor and the previous pass's
        // exit state, written back into the HC residual for the layer to run on, and read back after
        // it. The core layers run on the pass's own GDN state image slot.
        const auto& loop_adapter_now = ninfer::loop::loop_adapter();
        const bool loop_pass = loop_adapter_now.loaded() &&
                               !ninfer::loop::loop_adapter_bypass() && step.pass >= 1;
        // gated_workspace LoRA hooks: the per-target projections (GDN/QSA/MoE) read this (pass,
        // layer) from the context while this step runs. Only the v3 gated_workspace format has
        // those targets; the dual-coda format keeps its own kAttn/kMlp block-output path below.
        loop_hook_active_ = loop_adapter_now.loaded() &&
                            !loop_adapter_now.dual_coda && !ninfer::loop::loop_adapter_bypass();
        loop_hook_pass_   = step.pass;
        loop_pass_index_  = step.pass;
        loop_hook_layer_  = step.layer;
        const std::int32_t loop_tokens = x.ne[1];
        if (loop_pass) {
            if (!loop_scratch_resize(loop_tokens)) {
                throw std::logic_error("loop: R scratch allocation failed for this pass");
            }
            if (step.run_workspace_entry) {
                ninfer::loop::loop_workspace_entry(loop_anchor_, loop_mprev_, loop_work_,
                                                   step.pass - 1, loop_tokens, ctx_.stream);
            }
            if (step.run_cross_pass_mixer) {
                if (!step.run_workspace_entry) {
                    loop_capture_residual(loop_work_, loop_tokens);
                }
                ninfer::loop::loop_cross_pass_mixer(loop_work_, loop_mprev_, loop_work_, step.pass - 1,
                                                    step.core_step, loop_tokens, ctx_.stream);
            }
            if (step.run_workspace_entry || step.run_cross_pass_mixer) {
                loop_apply_residual(loop_work_, loop_tokens);
            }
        }
        // Per-lane recurrent-pass bindings (state slot = base + pass * base_slots, KV row = lane row
        // + pass * max_concurrency), derived from the pass's active ingress. Prepared once per
        // pass per call and reused by every layer of the pass.
        const bool loop_bound = loop_pass && loop_prepare_pass_bindings(step.pass);
        if (loop_bound && active_sequence_batch_ == 0) {
            // Single-row chunked prefill: the GDN conv/recurrent paths read the scalar slots.
            set_linear_state_slots(loop_pass_scalar_src_, loop_pass_scalar_dst_);
        }
        // Only a recurrent pass rebinds the slot tensors: the stock path must leave the frame's own
        // bindings untouched (an unconditional ScopedValue nulled them and crashed every run).
        std::optional<ScopedValue<const Tensor*>> loop_lin_src;
        std::optional<ScopedValue<const Tensor*>> loop_lin_dst;
        std::optional<ScopedValue<const Tensor*>> loop_qsa_src;
        std::optional<ScopedValue<const Tensor*>> loop_qsa_dst;
        if (loop_bound) {
            loop_lin_src.emplace(active_linear_state_source_slots_, &loop_pass_src_slots_);
            loop_lin_dst.emplace(active_linear_state_destination_slots_, &loop_pass_dst_slots_);
            loop_qsa_src.emplace(active_qsa_source_slots_, &loop_pass_src_slots_);
            loop_qsa_dst.emplace(active_qsa_destination_slots_, &loop_pass_dst_slots_);
        }
        // Only a recurrent pass rebinds the KV row: the stock path must leave the frame's own
        // binding in place. An unconditional null here cleared the batched decode's row table and
        // failed the QSA metadata check on every c=8 request.
        std::optional<ScopedValue<const Tensor*>> loop_row_binding;
        if (loop_bound) { loop_row_binding.emplace(active_kv_table_rows_, &loop_pass_kv_rows_); }
        // qsa_layer's host-driven demand branch picks the blocks to pin from
        // active_qsa_table_rows_host_, not from the device kv_table_rows tensor the pass bound
        // above; leaving the caller's pass-0 host row there makes a deep prefill pin and upload the
        // pass-0 row while the pass's prepare writes the pass's row. Bind the per-lane pass rows
        // (and, for a merged prefill rectangle, the per-lane pass state slots) on the host side too.
        std::optional<ScopedValue<std::span<const std::int32_t>>> loop_row_host_binding;
        std::optional<ScopedValue<std::span<const std::int32_t>>> loop_src_host_binding;
        std::optional<ScopedValue<std::span<const std::int32_t>>> loop_dst_host_binding;
        if (loop_bound) {
            loop_row_host_binding.emplace(
                active_qsa_table_rows_host_,
                std::span<const std::int32_t>(loop_pass_host_rows_.data(), loop_pass_host_count_));
            if (!active_linear_state_source_slots_host_.empty() ||
                !active_linear_state_destination_slots_host_.empty()) {
                loop_src_host_binding.emplace(
                    active_linear_state_source_slots_host_,
                    std::span<const std::int32_t>(loop_pass_host_src_slots_.data(),
                                                  loop_pass_host_count_));
                loop_dst_host_binding.emplace(
                    active_linear_state_destination_slots_host_,
                    std::span<const std::int32_t>(loop_pass_host_dst_slots_.data(),
                                                  loop_pass_host_count_));
            }
        }
        // port (sm_89): the layer's whole wall, host sections included. A 242-token prefill was
        // measured at 21.8 s with 36.8 ms of kernels, 1 s of tier fill and 0.8 s of upload - the rest
        // is host time that no other counter owns, so it gets one here, next to the loop it belongs
        // to and shared by both precisions.
        prefill_gpu_step_begin(ctx_.stream);
        const auto layer_begin = std::chrono::steady_clock::now();
        gap_stamp("layer.begin", layer);
        PartitionProbe::layer_begin(layer);
        auto mixer_done        = layer_begin;
        // port (sm_89): `mixer 0.18-0.22 ms` covers three different things and nsys says the
        // attention kernels themselves are only 2.5 ms a token - so most of it is host submit, and
        // the segment it is charged to also runs PLE's per-layer apply and two four-stream
        // combinations. Three stamps separate them: the PLE apply, the norm plus the attention call,
        // and the post-attention combination.
        auto mx_ple_done  = layer_begin;
        auto mx_attn_done = layer_begin;
        const auto& block = parameters_.text.layers[layer];
        // The config owns the dispatch: an indexed layer is a full-attention mixer whose softmax
        // runs over the indexer's selected KV blocks (see `qsa_mix`).
        const auto kind     = config_.layer_types[layer];
        const bool full     = attention_mixer(kind);
        const bool indexed  = kind == MixerKind::IndexedAttention;
        // task-29: only the flagged last block of an opt-in single-lane prefill chunk runs the
        // state-only path. Every other layer and phase keeps the full mixer + FFN.
        const bool prune_last =
            prune_last_layer_ && indexed && layer + 1 == parameters_.text.layers.size();
        const auto compact  = dimension(config_.compact_layer_indices[layer]);
        loop_hook_compact_  = compact;
        const bool hc       = hc_enabled();
        const int tokens    = x.ne[1];
        // NINFER_SKIP_HC (diagnostic, decode only): leave the four-stream mixers out of the step so
        // their share of the per-token GPU time is read from the decode rate; meaningless numbers.
        static const bool skip_hc = std::getenv("NINFER_SKIP_HC") != nullptr;
        // NINFER_SKIP_MIXER (diagnostic, decode only): skip the attention/GDN projection work (the
        // hc and FFN stages still run) to read that share of the per-token GPU time.
        static const bool skip_mixer = std::getenv("NINFER_SKIP_MIXER") != nullptr;
        static const bool skip_qsa = std::getenv("NINFER_SKIP_QSA") != nullptr;
        static const bool skip_gdn = std::getenv("NINFER_SKIP_GDN") != nullptr;
        // With four streams the mixer and the FFN write their own product and the correction folds
        // it in; otherwise both add straight into the residual `x`.
        Tensor& product     = hc ? hc_.output : x;
        const Tensor* folded = nullptr;
        nvtx::ScopedRange layer_range(
            full ? (prefill ? nvtx::Name::PrefillLayerFull : nvtx::Name::VerifyLayerFull)
                 : (prefill ? nvtx::Name::PrefillLayerGdn : nvtx::Name::VerifyLayerGdn),
            full ? nvtx::Category::Attention : nvtx::Category::Gdn, layer);
        try {
            {
                ninfer::detail::SpanClock clk_mixer("mixer");
                nvtx::ScopedRange mixer_range(
                    full ? (prefill ? nvtx::Name::PrefillAttention : nvtx::Name::VerifyAttention)
                         : (prefill ? nvtx::Name::PrefillGdn : nvtx::Name::VerifyGdn),
                    full ? nvtx::Category::Attention : nvtx::Category::Gdn, layer);
                auto scope = work_.scope();
                const bool trace_stage =
                    probe_env("NINFER_ALLOC_DEBUG") != nullptr && layer == 0;
                if (trace_stage) {
                    std::fprintf(stderr, "[stage] layer %zu mixer start: used %zu\n", layer,
                                 work_.used());
                    std::fflush(stderr);
                }
                PartitionProbe::first_submit();
                if (block.ple) {
                    // Qwen4Exp's n-gram embedding runs here because this is the one point that
                    // holds both the four-stream residual the layer writes and the token ids the
                    // window was gathered from, and it precedes both mixer branches. PLE rewrites
                    // `residual` and re-derives `normalized` from it with THIS block's input norm,
                    // which is exactly what hc_mix_into consumes below.
                    if (!ple_ || !ple_->window_open()) {
                        throw std::logic_error(
                            "text: a PLE block ran without a table window; this pass does not "
                            "drive PLE (prefill, batch prefill, ordinary decode and the verify "
                            "rectangle do)");
                    }
                    if (!hc) {
                        throw std::logic_error(
                            "text: a PLE block ran on a stack without the four residual streams");
                    }
                    const auto streams = dimension(config_.hc->count);
                    const auto width   = dimension(config_.hidden_size);
                    // A batch pass runs the rectangle as T*B flat columns, so the four-stream
                    // residual holds one row per sequence only when it is viewed at the pass's own
                    // (width, batch): the history pool is per sequence and the convolution must not
                    // read one sequence's columns as another's past. The flat layout is
                    // `b*width + t` in both forms, so this is a view, not a copy.
                    const std::int32_t seq_batch =
                        active_sequence_batch_ > 1 ? active_sequence_batch_ : 1;
                    const std::int32_t seq_width =
                        seq_batch > 1 ? active_sequence_width_ : tokens;
                    if (std::int64_t(seq_width) * seq_batch != tokens || seq_width < 1) {
                        throw std::logic_error(
                            "text: the PLE block's columns do not factor into the pass's rows");
                    }
                    if (seq_width != ple_->window_tokens()) {
                        throw std::logic_error(
                            "text: the PLE window's width differs from the block's columns");
                    }
                    Tensor residual = hc_.residual.view({width, streams, seq_width, seq_batch});
                    Tensor normalized = hc_.normalized.view({width, streams, seq_width, seq_batch});
                    if (hc) { hc_flush_pending(); }
                    ple_->stage().apply(static_cast<std::uint32_t>(layer), residual, normalized,
                                        block.input_norm.view({width, streams}),
                                        config_.rms_norm_eps, ctx_.execution_view());
                    // A verify rectangle's acceptance is only known after the verifier runs, so its
                    // window is committed by commit_verify(); every other pass accepts the columns
                    // it just ran.
                    if (!ple_->window_deferred())
                        ple_->stage().commit(static_cast<std::uint32_t>(layer),
                                             ctx_.execution_view());
                }
                mx_ple_done = std::chrono::steady_clock::now();
                gap_stamp("mixer.ple", layer);
                prefill_gpu_mark(1, ctx_.stream);
                if (full) {
                    if (hc) {
                        if (!(skip_hc && tokens == 1)) { hc_mix_into(*block.input_hc, tokens); }
                        folded = &hc_.input;
                    }
                    gap_stamp("mixer.hc_in", layer);
                    // An indexed layer writes its own KV through prepare and reads it back through
                    // the indexer's selection; NINFER_QSA_FORCE_FULL keeps the old dense mixer as
                    // the reference arm of both QSA gates.
                    if (indexed && !qsa_dense_arm()) {
                        if (!(skip_mixer && tokens == 1) && !(skip_qsa && tokens == 1)) {
                            qsa_mix(block, product, compact, ph, folded,
                                    /*state_only=*/prune_last);
                        }
                    } else {
                        if (indexed) { note_dense_indexed_arm(); }
                        if (!(skip_mixer && tokens == 1)) { attn_mix(block, product, compact, ph, folded); }
                    }
                } else {
                    if (hc) {
                        hc_mix_into(*block.input_hc, tokens);
                        folded = &hc_.input;
                    }
                    if (!(skip_mixer && tokens == 1) && !(skip_gdn && tokens == 1)) { gdn_mix(block, product, compact, ph, folded); }
                }
                mx_attn_done = std::chrono::steady_clock::now();
                gap_stamp("mixer.attn", layer);
                prefill_gpu_mark(2, ctx_.stream);
                if (prune_last) {
                    // task-29: the state-only last layer left hc_.output untouched. The
                    // post-attention correction and the post-mixer probes read that hidden, so
                    // skip them; mark 3 closes the mixer span for the GPU report.
                    prefill_gpu_mark(3, ctx_.stream);
                } else {
                if (hc) {
                    if (loop_lora_applies(step)) {
            loop_lora_add_block(step, ninfer::loop::LoopTarget::kAttn, tokens);
        }
        nan_probe("pre-combine-residual", hc_.residual, layer);
                    nan_probe("pre-combine-product", hc_.output, layer);
                    residual_dump("pre-mixer-combine", hc_.residual, 10240, tokens,
                                  static_cast<int>(layer), ctx_.stream);
                    residual_dump("mixer-product", hc_.output, 2560, tokens,
                                  static_cast<int>(layer), ctx_.stream);
                    residual_dump("mixer-block-input", hc_.input, 2560, tokens,
                                  static_cast<int>(layer), ctx_.stream);
                    residual_dump("mixer-inject", hc_.injection, 4, tokens,
                                  static_cast<int>(layer), ctx_.stream);
                    residual_dump("mixer-input-normed", hc_.normalized, 10240, tokens,
                                  static_cast<int>(layer), ctx_.stream);
                    if (!(skip_hc && tokens == 1)) { hc_combine(product, block.post_attention_norm, tokens); }
                    residual_dump("post-mixer-combine", hc_.residual, 10240, tokens,
                                  static_cast<int>(layer), ctx_.stream);
                    residual_dump("post-mixer-normed", hc_.normalized, 10240, tokens,
                                  static_cast<int>(layer), ctx_.stream);
                    if (probe_env("NINFER_RESIDUAL_DUMP_ONLY") != nullptr && layer > 2) {
                        std::fprintf(stderr, "[res-dump] stopping after layer %zu\n", layer);
                        std::fflush(stderr);
                        std::exit(0);
                    }
                    nan_probe("post-combine-residual", hc_.residual, layer);
                    nan_probe("post-combine-normed", hc_.normalized, layer);
                    nan_probe("post-mixer-combine", hc_.input, layer);
                    if (!(skip_hc && tokens == 1)) { hc_mix_into(*block.post_attention_hc, tokens); }
                    folded = &hc_.input;
                    gap_stamp("mixer.combine", layer);
                    prefill_gpu_mark(3, ctx_.stream);
                }
                nan_probe("post-mixer", hc ? hc_.input : x, layer);
                if (trace_stage) {
                    std::fprintf(stderr, "[stage] layer %zu mixer end: used %zu\n", layer,
                                 work_.used());
                    std::fflush(stderr);
                }
                if (probe_env("NINFER_ALLOC_DEBUG") != nullptr &&
                    work_.used() * 10 >= work_.capacity() * 9) {
                    std::fprintf(stderr, "[stage] layer %zu %s mixer: used %zu of %zu\n", layer,
                                 full ? "full" : "gdn", work_.used(), work_.capacity());
                    std::fflush(stderr);
                }
                }
            }
            // port (sm_89): the layer's three parts, sampled the same way as its wall. 90 ms a layer
            // against 0.8 ms of kernels leaves nothing to guess from: the mixers and the FFN have to
            // be told apart before any of it can be attributed to a mechanism.
            mixer_done = std::chrono::steady_clock::now();
            gap_stamp("mixer.end", layer);
            PartitionProbe::mixer_end();
            if (prune_last) {
                // task-29: the state-only last layer has no FFN product to combine. Close the
                // post-mixer probe and GPU report spans without running mlp_tail.
                PartitionProbe::ffn_end();
                prefill_gpu_mark(4, ctx_.stream);
            } else
            {
                nvtx::ScopedRange range(prefill ? nvtx::Name::PrefillPostMixer
                                                : nvtx::Name::VerifyPostMixer,
                                        nvtx::Category::PostMixer, layer);
                auto scope = work_.scope();
                const bool trace_stage =
                    probe_env("NINFER_ALLOC_DEBUG") != nullptr && layer == 0;
                if (trace_stage) {
                    std::fprintf(stderr, "[stage] layer %zu post-mixer start: used %zu\n", layer,
                                 work_.used());
                    std::fflush(stderr);
                }
                if (hc) {
                    // The FFN family adds into its residual operand, so the product starts empty; a
                    // write form would save this fill and is the next step for this path.
                    // NINFER_HC_PRODUCT_WRITE (decode only): the split MoE layer writes the shared
                    // expert first and accumulates the routed term, so the fill is dead work.
                    static const bool product_write = [] {
                        const char* value = std::getenv("NINFER_HC_PRODUCT_WRITE");
                        return value == nullptr || value[0] != '0';
                    }();
                    bool skip_fill = product_write && tokens == 1;
                    if (skip_fill) {
                        const auto* moe = std::get_if<RoutedMoeParameters>(&block.ffn);
                        skip_fill = moe != nullptr && moe->split.has_value() &&
                                    moe->stream == nullptr;
                    }
                    if (!skip_fill) {
                        CUDA_CHECK(cudaMemsetAsync(product.data, 0, product.bytes(), ctx_.stream));
                    }
                }
                gap_stamp("post.memset", layer);
                residual_dump("ffn-input-arg", product, 2560, tokens,
                              static_cast<int>(layer), ctx_.stream);
                // NINFER_SKIP_FFN (diagnostic, decode only): leave the FFN out of the step so its
                // share of the per-token GPU time can be read from the decode rate. The product then
                // holds the previous layer's bytes; the run is numerically meaningless by design.
                static const bool skip_ffn = std::getenv("NINFER_SKIP_FFN") != nullptr;
                if (!(skip_ffn && tokens == 1)) {
                    mlp_tail(block, product, ph, next_projection_hints(static_cast<int>(layer)),
                             static_cast<int>(layer), folded);
                }
                // dual-coda block-output LoRA on the MoE side: x is the HC-mixed FFN input,
                // y is the MoE product before the four-stream correction folds it in.
                if (loop_lora_applies(step)) {
                    loop_lora_add_block(step, ninfer::loop::LoopTarget::kMlp, tokens);
                }
                gap_stamp("post.ffn", layer);
                PartitionProbe::ffn_end();
                prefill_gpu_mark(4, ctx_.stream);
                // The tensor the mixer wrote into, dumped by its own name: `moe-product` below reads
                // `hc_.output`, and whether those are the same bytes is exactly the question a
                // recomputation from the weights needs answered before it can compare anything.
                residual_dump("ffn-product-arg", product, 2560, tokens,
                              static_cast<int>(layer), ctx_.stream);
                nan_probe("post-mlp", hc ? hc_.input : x, layer);
                if (trace_stage) {
                    std::fprintf(stderr, "[stage] layer %zu post-mixer end: used %zu\n", layer,
                                 work_.used());
                    std::fflush(stderr);
                }
                if (probe_env("NINFER_ALLOC_DEBUG") != nullptr &&
                    work_.used() * 10 >= work_.capacity() * 9) {
                    std::fprintf(stderr, "[stage] layer %zu post-mixer: used %zu of %zu\n", layer,
                                 work_.used(), work_.capacity());
                    std::fflush(stderr);
                }
            }
            if (hc && !prune_last) {
                // The block that consumes the normalized view supplies the norm: the next block's
                // attention correction, or the final one after the last block.
                const auto next = layer + 1;
                residual_dump("pre-moe-combine", hc_.residual, 10240, tokens,
                              static_cast<int>(layer), ctx_.stream);
                residual_dump("moe-product", hc_.output, 2560, tokens,
                              static_cast<int>(layer), ctx_.stream);
                residual_dump("moe-inject", hc_.injection, 4, tokens,
                              static_cast<int>(layer), ctx_.stream);
                hc_combine(product,
                           next < parameters_.text.layers.size()
                               ? parameters_.text.layers[next].input_norm
                               : *final_norm_,
                           tokens);
                residual_dump("post-moe-combine", hc_.residual, 10240, tokens,
                              static_cast<int>(layer), ctx_.stream);
                residual_dump("post-moe-normed", hc_.normalized, 10240, tokens,
                              static_cast<int>(layer), ctx_.stream);
                nan_probe("pre-next-input", hc_.input, layer);
                gap_stamp("post.combine", layer);
            }
            if constexpr (Tap::enabled) {
                // Loop target verify: a core layer's continuation state is its LAST active pass
                // (the schedule runs the extra passes before the coda), never an earlier pass's
                // or a prelude/coda step's intermediate residual. Non-core layers exist only in
                // pass 0. Stock/bypass runs capture every layer as before. Same rule as
                // loop_tap_pass, but keyed on active_passes (what build_loop_schedule runs), not
                // the startup capacity num_passes.
                const auto& tap_adapter = ninfer::loop::loop_adapter();
                const bool tap_visible =
                    !tap_adapter.loaded() || ninfer::loop::loop_adapter_bypass() ||
                    ((step.layer >= tap_adapter.core_start && step.layer < tap_adapter.core_end)
                         ? step.pass == tap_adapter.active_passes - 1
                         : step.pass == 0);
                if (tap_visible && !prune_last) {
                    if (hc) { hc_tap_publish(layer, tokens); }
                    tap.capture_layer(static_cast<int>(layer), hc ? hc_.input : x, ctx_.stream);
                }
            }
        } catch (const ops::detail::qsa::KvStreamHostSsdRefused&) {
            // Preserve the typed SSD backing refusal so the Engine can fail only the affected
            // request(s) instead of converting it into a generic worker failure.
            throw;
        } catch (const std::exception& error) {
            // The arena state at the failure is the only thing that says whether the plan sized the
            // workspace for this width or whether the request outgrew it. Printed before the rethrow
            // so the numbers survive the single-line error the caller reports.
            if (probe_env("NINFER_ALLOC_DEBUG") != nullptr) {
                std::fprintf(stderr,
                             "[alloc] layer %zu %s failed at columns=%d: arena peak %zu of %zu\n",
                             layer, prefill ? "prefill" : "verify", x.ne[1], work_.peak_used(),
                             work_.capacity());
                std::fflush(stderr);
            }
            throw std::runtime_error("text/layers/" + std::to_string(layer) +
                                     (prefill ? " prefill" : " verify") +
                                     " columns=" + std::to_string(x.ne[1]) + ": " + error.what());
        }
        gap_stamp("layer.end", layer);
        prefill_gpu_step_end(ctx_.stream);
        {
            auto& gpu = layer_gpu_events();
            if (gpu.recorded && layer + 1 < sizeof(gpu.events) / sizeof(gpu.events[0])) {
                (void)cudaEventRecord(gpu.events[layer + 1], ctx_.stream);
            }
        }
        PartitionProbe::layer_end();
        // See the note at the top of the loop: one wall per layer, and the columns it ran at, so a
        // prefill chunk and a decode step can be told apart without guessing from the average.
        if (probe_env("NINFER_STAGE_TIMING") != nullptr) {
            static double sum_ms = 0.0, sum_mixer = 0.0, sum_ffn = 0.0;
            static double sum_ple = 0.0, sum_attn = 0.0, sum_post = 0.0;
            static std::uint64_t ran = 0;
            const auto layer_end = std::chrono::steady_clock::now();
            const auto mx_ms = [](auto from, auto to) {
                return std::chrono::duration<double, std::milli>(to - from).count();
            };
            const double mixer_ms =
                std::chrono::duration<double, std::milli>(mixer_done - layer_begin).count();
            const double ffn_ms =
                std::chrono::duration<double, std::milli>(layer_end - mixer_done).count();
            sum_ms += mixer_ms + ffn_ms;
            sum_mixer += mixer_ms;
            sum_ffn += ffn_ms;
            // Accumulated here, not inside the print: the first version added one layer's segments
            // and divided by eight, which read 0.020 against a mixer of 0.18.
            sum_ple += mx_ms(layer_begin, mx_ple_done);
            sum_attn += mx_ms(mx_ple_done, mx_attn_done);
            sum_post += mx_ms(mx_attn_done, mixer_done);
            if (++ran % 8 == 0) {
                std::fprintf(stderr,
                             "[layer] %.2f ms/layer columns=%d prefill=%d (mixer %.2f + ffn %.2f)\n",
                             sum_ms / 8.0, x.ne[1], prefill ? 1 : 0, sum_mixer / 8.0,
                             sum_ffn / 8.0);
                std::fprintf(stderr, "[mixer] per layer: ple_apply=%.3f attn=%.3f post=%.3f ms\n",
                             sum_ple / 8.0, sum_attn / 8.0, sum_post / 8.0);
                std::fflush(stderr);
                sum_ms = sum_mixer = sum_ffn = 0.0;
                sum_ple = sum_attn = sum_post = 0.0;
            }
        }
        if (step.save_mprev_after) {
            loop_capture_residual(loop_mprev_, loop_tokens);
        }
        if (loop_pass) {
            // Restore the caller's pass-0 base slots, not zero: after the last extra core pass
            // the schedule runs the pass-0 coda layers (32..47 on Flash-Next), which are not
            // loop_pass and would otherwise read/write scalar state slot 0 (a T1 checkpoint's
            // base slot) instead of this request's active base slot.
            set_linear_state_slots(loop_base_source_slot_, loop_base_destination_slot_);
        } else if (loop_adapter_now.loaded() && !ninfer::loop::loop_adapter_bypass() &&
                   step.pass == 0 && step.layer + 1 == loop_adapter_now.core_start) {
            if (loop_scratch_resize(loop_tokens)) {
                // Default-on for a loaded loop adapter (pass0, not bypassed): the per-(device,
                // state_pool) anchor/mprev/work planes outlive requests and checkpoint restore; a
                // short suffix prefill overwrites only rows 0..tokens-1, leaving prior-request rows
                // visible to pass>=1 stages. Zero the complete persistent capacity once per pass-0
                // call, before this call's anchor capture (mprev is captured at core_end after
                // this point). NINFER_LOOP_ZERO_SCRATCH=0 opts out (diagnostic only).
                const char* zero_scratch_env = std::getenv("NINFER_LOOP_ZERO_SCRATCH");
                const bool zero_scratch = zero_scratch_env == nullptr ||
                                          zero_scratch_env[0] != '0' || zero_scratch_env[1] != '\0';
                if (zero_scratch && loop_anchor_ != nullptr && loop_mprev_ != nullptr &&
                    loop_work_ != nullptr) {
                    const std::size_t bytes = static_cast<std::size_t>(loop_scratch_rows_) *
                                              static_cast<std::size_t>(loop_scratch_hd_) *
                                              sizeof(float);
                    CUDA_CHECK(cudaMemsetAsync(loop_anchor_, 0, bytes, ctx_.stream));
                    CUDA_CHECK(cudaMemsetAsync(loop_mprev_, 0, bytes, ctx_.stream));
                    CUDA_CHECK(cudaMemsetAsync(loop_work_, 0, bytes, ctx_.stream));
                }
                loop_capture_residual(loop_anchor_, loop_tokens);
            }
        }
        loop_hook_active_ = false;
    };
    // Execute the layer stack through the loop schedule. With no adapter loaded, or with the
    // runtime bypass on, build_loop_schedule returns the stock [0, n_layers) range with pass 0,
    // so this is the same single pass the loop above ran. It is the seam the recurrent passes
    // extend; a pass >= 1 step without the per-pass state slots is refused, never silently run.
    const std::int64_t schedule_layers =
        static_cast<std::int64_t>(parameters_.text.layers.size());
    const bool loop_loaded = ninfer::loop::loop_adapter().loaded();
    const auto layer_schedule = loop_loaded
        ? ninfer::loop::build_loop_schedule(schedule_layers, 1, 0, schedule_layers,
                                             ninfer::loop::loop_adapter_bypass())
        : [&] {
              std::vector<ninfer::loop::LoopStep> identity;
              identity.reserve(parameters_.text.layers.size());
              for (std::size_t layer = 0; layer < parameters_.text.layers.size(); ++layer) {
                  identity.push_back(
                      ninfer::loop::LoopStep{.layer = static_cast<std::int64_t>(layer)});
              }
              return identity;
          }();
    for (const auto& step : layer_schedule) { run_one_layer(step); }
}

// Prefill layer-stack capture.
//
// Measured 2026-11-23 on this 27B dense artifact: the layer stack is capturable
// (`cudaStreamBeginCapture`/`EndCapture`/`Instantiate` all succeed) and a replay costs 0.0 ms of
// host time against 9.6 ms to record. Captured, the engine's `submit` phase goes 28.3 s -> 41 ms
// on a cold 163k prefill because the wait that used to sit inside the layer loop moves into the
// step's own sync.
//
// The correctness question is addresses: a captured node holds the pointers its kernels were
// launched with, and the layer bodies allocate workspace from a rotating arena. The graph is
// therefore keyed on the buffers a chunk's layers read - chunk length, hidden/residual, positions,
// ids - and drops the instantiation whenever any of them changes. `NINFER_PREFILL_GRAPH=0` turns
// the whole thing off; the gates (bit-exact PPL and dump) are what decide whether this stays.
class PrefillLayerGraphs {
public:
    static PrefillLayerGraphs& instance() {
        static PrefillLayerGraphs graphs;
        return graphs;
    }

    [[nodiscard]] bool enabled() const noexcept { return enabled_; }

    void run(std::uint64_t key, cudaStream_t stream, const std::function<void()>& work) {
        if (exec_ != nullptr && key_ == key) {
            (void)cudaGraphLaunch(exec_, stream);
            ++replays_;
            report();
            return;
        }
        if (exec_ != nullptr) {
            (void)cudaGraphExecDestroy(exec_);
            exec_ = nullptr;
            key_  = 0;
        }
        const auto begin = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
        work();
        cudaGraph_t graph = nullptr;
        const auto ended  = cudaStreamEndCapture(stream, &graph);
        if (begin == cudaSuccess && ended == cudaSuccess && graph != nullptr) {
            cudaGraphExec_t fresh = nullptr;
            if (cudaGraphInstantiate(&fresh, graph, nullptr, nullptr, 0) == cudaSuccess) {
                exec_ = fresh;
                key_  = key;
                ++captures_;
            }
            (void)cudaGraphDestroy(graph);
        }
        if (exec_ != nullptr && key_ == key) {
            (void)cudaGraphLaunch(exec_, stream);
        } else {
            // The capture recorded instead of executed and could not be kept: run it for real, and
            // switch the whole mechanism off. That is the MoE case -- a layer that needs a host fetch
            // synchronizes inside the step, which a capture forbids -- so it pays ONE failed
            // recording and never again, while a dense artifact keeps replaying.
            enabled_ = false;
            work();
        }
        if (probe_env("NINFER_PREFILL_GRAPH_DEBUG") != nullptr) {
            std::fprintf(stderr, "[pfgraph] captures=%llu replays=%llu\n",
                         static_cast<unsigned long long>(captures_),
                         static_cast<unsigned long long>(replays_));
            std::fflush(stderr);
        }
    }

    ~PrefillLayerGraphs() {
        if (exec_ != nullptr) { (void)cudaGraphExecDestroy(exec_); }
    }

private:
    // Printed on hits too: a counter that only prints on a miss reads as "replays=0" while the
    // graph is being replayed every chunk, which is exactly the wrong conclusion to draw from it.
    void report() const {
        if (probe_env("NINFER_PREFILL_GRAPH_DEBUG") == nullptr) { return; }
        std::fprintf(stderr, "[pfgraph] captures=%llu replays=%llu (replay)\n",
                     static_cast<unsigned long long>(captures_),
                     static_cast<unsigned long long>(replays_));
        std::fflush(stderr);
    }

    PrefillLayerGraphs()
        : enabled_([] {
              // Default ON. The stack is capturable on this artifact and the replay removes the wait
              // that used to sit inside the layer loop: measured at 163k, `submit` 28.3 s -> 42.9 ms
              // with the same total wall time (the wait moves to the step's own sync).
              // `NINFER_PREFILL_GRAPH=0` turns it off; the bit-exact gates are what keep it honest.
              const char* value = probe_env("NINFER_PREFILL_GRAPH");
              return !(value != nullptr && value[0] == '0');
          }()) {}
    cudaGraphExec_t exec_    = nullptr;
    std::uint64_t key_       = 0;
    std::uint64_t captures_  = 0;
    std::uint64_t replays_   = 0;
    bool enabled_            = false;
};

void TextContext::run_layers(Tensor& x, Phase ph) {
    NullTap tap;
    run_layers(x, ph, tap);
}

template <class Tap>
PrefillChunkResult
TextContext::prefill_impl(std::span<const int> ids, const TextPrefill* text_prefill,
                          const MultimodalPrefill* multimodal, Tap& tap, bool finalize_at_end) {
    runtime::ExecutionTimingRecorder timing;
    if (ids.empty()) { throw std::invalid_argument("TextContext::prefill requires tokens"); }
    if (ids.size() > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::overflow_error("TextContext::prefill token count exceeds int32");
    }
    cudaStream_t s           = ctx_.stream;
    const int T              = static_cast<int>(ids.size());
    const int chunk          = static_cast<int>(prefill_chunk_);
    const std::uint32_t base = text_kv_base_;

    if (text_prefill != nullptr) {
        if (multimodal != nullptr || base != text_prefill->begin ||
            text_prefill->token_ids.size() < static_cast<std::size_t>(base) + ids.size()) {
            throw std::invalid_argument("text prefill chunk does not match its full prompt");
        }
    }
    if (multimodal != nullptr) {
        if (base != multimodal->begin ||
            multimodal->token_ids.size() < static_cast<std::size_t>(base) + ids.size()) {
            throw std::invalid_argument("multimodal prefill suffix does not match its cache base");
        }
        if (multimodal->positions.size() != 3 * multimodal->token_ids.size()) {
            throw std::invalid_argument("multimodal positions must have shape [3,T]");
        }
        if (multimodal->vision == nullptr) {
            throw std::invalid_argument("multimodal prefill requires a Vision session");
        }
        rope_delta_ = multimodal->rope_delta;
    } else if (text_kv_base_ == 0) {
        rope_delta_ = 0;
    }
    ops::set_i32_scalar(io_.rope_delta, rope_delta_, s);

    // Prefix-append prefill continues an existing cache: positions are absolute (start at the
    // resident length) and KV/GDN state is not reset. For a reset prefill base == 0.
    if (static_cast<std::uint64_t>(base) + static_cast<std::uint64_t>(T) >
        static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::overflow_error("TextContext::prefill absolute position exceeds int32");
    }
    const int base_i = static_cast<int>(base);

    const std::int64_t base64    = static_cast<std::int64_t>(base);
    const std::int64_t split_abs = prefill_split_frontier_;
    const bool has_split = split_abs > base64 && split_abs <= base64 + static_cast<std::int64_t>(T);
    const int split_rel  = has_split ? static_cast<int>(split_abs - base64) : -1;
    const bool prepare_mtp_prompt = mtp_enabled() && io_.mtp.has_value();
    if (prepare_mtp_prompt &&
        mtp_proposal_extent_ > static_cast<std::uint32_t>(io_.mtp->draft_tokens.ne[0])) {
        throw std::logic_error("MTP proposal extent exceeds the configured draft window");
    }
    int t0 = 0;
    bool last_layer_pruned = false;
    // NINFER_PREFILL_FIRST_CHUNK=<n> (default off): make only the first pass of a prompt shorter.
    // The first 2048-column pass after a decode carries the coldest device-pool state: its route
    // union (~194-214 experts/bank) spills the overflow to the mapped host tier, which measured
    // 315 ms of FFN GPU time against 105-115 ms for the steady passes. A smaller first pass keeps
    // its union inside the 188-slot pool; the remaining passes keep the full chunk, so the extra
    // host ensure turns are paid once rather than doubling them across the prompt (an all-1024
    // run measured 2.1 s against 1.8 s at 2048).
    int first_chunk = chunk;
    if (const char* value = std::getenv("NINFER_PREFILL_FIRST_CHUNK");
        value != nullptr && *value != '\0') {
        const int parsed = std::atoi(value);
        if (parsed > 0) { first_chunk = std::min(chunk, parsed); }
    }
    for (; t0 < T;) {
        // base == 0 is the first pass of a fresh prompt (the engine calls prefill once per
        // chunk, so t0 alone cannot tell the first chunk from the rest).
        int len = std::min((t0 == 0 && base == 0) ? first_chunk : chunk, T - t0);
        if (split_rel > 0 && t0 < split_rel && t0 + len > split_rel) { len = split_rel - t0; }
        // port (sm_89): one line per pass. The layer wall below reported columns=2 for a 55-token
        // prompt, which cannot be true of a 1024-column chunk unless something upstream hands this
        // loop its own chunk - so the three numbers that decide it (the request length, the chunk
        // size and the length this pass actually took) are printed at the place that splits.
        if (probe_env("NINFER_STAGE_TIMING") != nullptr) {
            static std::uint64_t pass = 0;
            std::fprintf(stderr, "[pass] %llu t0=%d len=%d T=%d chunk=%d\n",
                         static_cast<unsigned long long>(++pass), t0, len, T, chunk);
            std::fflush(stderr);
        }
        work_.reset();
        PartitionProbe::block_begin();

        VisionChunk vision_chunk;
        const std::uint32_t prompt_t0 = base + static_cast<std::uint32_t>(t0);
        if (multimodal != nullptr) {
            if (multimodal->vision == nullptr) {
                throw std::logic_error("multimodal prefill has no Vision session");
            }
            vision_chunk =
                multimodal->vision->prepare_chunk(prompt_t0, static_cast<std::uint32_t>(len));
            len = vision_chunk.length;
        }
        std::vector<float> loop_cd_flags_host;
        const bool loop_cd_gating = loop_cd_flag_gating_enabled();
        if (loop_cd_gating) {
            const auto& adapter = ninfer::loop::loop_adapter();
            const int* full_tokens = ids.data();
            std::size_t full_count = ids.size();
            if (text_prefill != nullptr) {
                full_tokens = text_prefill->token_ids.data();
                full_count = text_prefill->token_ids.size();
            } else if (multimodal != nullptr) {
                full_tokens = multimodal->token_ids.data();
                full_count = multimodal->token_ids.size();
            }
            const std::size_t start =
                (text_prefill != nullptr || multimodal != nullptr)
                    ? static_cast<std::size_t>(prompt_t0)
                    : static_cast<std::size_t>(t0);
            if (start + static_cast<std::size_t>(len) > full_count) {
                throw std::logic_error("prefill loop CD flags exceed the full prompt");
            }
            const bool in_thinking = ninfer::loop::loop_think_state_after(
                full_tokens, start, adapter.think_start_id, adapter.think_end_id, false);
            loop_cd_flags_host.resize(static_cast<std::size_t>(len));
            ninfer::loop::loop_cd_fill_omega(full_tokens + start, len, adapter.cd_omega,
                                             adapter.cd_thinking, adapter.think_start_id,
                                             adapter.think_end_id, in_thinking,
                                             loop_cd_flags_host.data());
        }
        // Vision has its own interval. The Program-owned pair measures this text chunk,
        // including MTP alignment or the draft feature consumer submitted below.
        if (prefill_gpu_timer_) { prefill_gpu_timer_->start(); }
        const bool is_last = finalize_at_end && (t0 + len == T);
        // task-29: decide once per chunk whether the last layer's post-append work is dead. The
        // predicate lives in prefill_last_layer_prune.h (host-tested): opt-in only, last layer is
        // a QSA layer, every consumer of the chunk's hidden rows is absent, and diagnostics that
        // read those rows are off. The scoped flag is the only way run_layers enters the state-only
        // path; batch/verify never arm it.
        const std::size_t layer_count = parameters_.text.layers.size();
        bool tap_reads_last_layer = false;
        if constexpr (requires { tap.wants_layer(int{}); }) {
            if (layer_count > 0) {
                tap_reads_last_layer = tap.wants_layer(static_cast<int>(layer_count - 1));
            }
        }
        const bool last_layer_indexed =
            layer_count > 0 && layer_count == config_.layer_types.size() &&
            config_.layer_types.back() == MixerKind::IndexedAttention && !qsa_dense_arm();
        const bool loop_active_for_prune =
            ninfer::loop::loop_adapter().loaded() && !ninfer::loop::loop_adapter_bypass();
        const bool split_at_chunk_end = split_rel > 0 && t0 + len == split_rel;
        const bool diagnostics_read_hidden =
            probe_env("NINFER_NAN_PROBE") != nullptr ||
            probe_env("NINFER_RESIDUAL_DUMP") != nullptr ||
            probe_env("NINFER_RESIDUAL_DUMP_LAYERS") != nullptr ||
            probe_env("NINFER_RESIDUAL_DUMP_ONLY") != nullptr;
        last_layer_pruned = prefill_last_layer_prune_allowed(PrefillLastLayerPruneInputs{
            .opt_in = prefill_last_layer_prune_env_enabled(probe_env("NINFER_PREFILL_PRUNE_L39")),
            .request_mtp = prepare_mtp_prompt,
            .final_chunk = is_last,
            .head_sample = head_sample_output_ != nullptr,
            .split_checkpoint = split_at_chunk_end,
            .tap_reads_last_layer = tap_reads_last_layer,
            .loop_active = loop_active_for_prune,
            .merged_or_batch = active_sequence_batch_ != 0,
            .last_layer_indexed = last_layer_indexed,
            .hc_enabled = config_.hc.has_value(),
            .diagnostics = diagnostics_read_hidden,
        });
        ScopedValue<bool> prune_last_layer_binding(prune_last_layer_, last_layer_pruned);
        nvtx::ScopedRange chunk_range(nvtx::Name::PrefillChunk, nvtx::Category::Prefill,
                                      static_cast<std::uint64_t>(len));
        ChunkProbe chunk_probe(s);

        {
            std::vector<std::int32_t> local_scatter_indices;
            std::int32_t visual_begin = 0;
            if (vision_chunk.control != nullptr) {
                const auto scatter =
                    std::span<const std::int32_t>(vision_chunk.control->scatter_indices);
                const auto begin = std::lower_bound(scatter.begin(), scatter.end(), prompt_t0);
                const auto end   = std::lower_bound(begin, scatter.end(), prompt_t0 + len);
                const auto count = static_cast<std::int32_t>(end - begin);
                visual_begin     = static_cast<std::int32_t>(begin - scatter.begin());
                local_scatter_indices.resize(static_cast<std::size_t>(count));
                for (std::int32_t i = 0; i < count; ++i) {
                    local_scatter_indices[static_cast<std::size_t>(i)] =
                        begin[i] - static_cast<std::int32_t>(prompt_t0);
                }
            }

            const std::int32_t rope_axes = multimodal != nullptr ? 3 : (rope_delta_ != 0 ? 1 : 0);
            const auto roots             = workspace::text_prefill_roots(
                work_, config_, len, rope_axes,
                static_cast<std::int32_t>(local_scatter_indices.size()));
            Tensor ids_device = roots.ids;
            copy_i32(ids.data() + t0, ids_device, s);
            Tensor d_loop_cd_flags;
            if (!loop_cd_flags_host.empty()) {
                d_loop_cd_flags = work_.alloc(DType::FP32, {len});
                core::copy_bytes(d_loop_cd_flags.data, loop_cd_flags_host.data(),
                                 loop_cd_flags_host.size() * sizeof(float),
                                 core::TransferDirection::HostToDevice, s);
            }

            Tensor positions = roots.positions;
            ops::fill_i32_positions(positions, base_i + t0, s);

            Tensor rope_positions = positions;
            std::vector<std::int32_t> rope_positions_host;
            if (multimodal != nullptr) {
                rope_positions = roots.rope_positions;
                rope_positions_host.resize(static_cast<std::size_t>(3) * len);
                const std::size_t prompt_tokens = multimodal->token_ids.size();
                for (int axis = 0; axis < 3; ++axis) {
                    const auto* src = multimodal->positions.data() +
                                      static_cast<std::size_t>(axis) * prompt_tokens + prompt_t0;
                    std::copy_n(src, len,
                                rope_positions_host.data() + static_cast<std::size_t>(axis) * len);
                }
                copy_i32(rope_positions_host.data(), rope_positions, s);
            } else if (rope_delta_ != 0) {
                rope_positions = roots.rope_positions;
                ops::offset_i32_positions(positions, io_.rope_delta, rope_positions, s);
            }
            ScopedPositions scoped_cache(active_cache_positions_, positions);
            ScopedPositions scoped_rope(active_rope_positions_, rope_positions);
            ScopedValue<const Tensor*> loop_flags_binding(
                active_loop_cd_flags_, loop_cd_gating ? &d_loop_cd_flags : nullptr);
            const auto visible = static_cast<std::uint32_t>(base_i + t0 + len);
            const ops::CausalAttentionExecutionEnvelope chunk_envelope{visible, visible};
            ScopedEnvelope scoped_envelope(active_causal_attention_envelope_, chunk_envelope);
            // The same host bound tells the QSA plan that this chunk's prefix is short: with a
            // budget covering it the dense full-prefix kernel applies instead of the per-query
            // sparse one.
            ScopedValue<std::int32_t> qsa_visible_binding(
                active_qsa_visible_tokens_,
                static_cast<std::int32_t>(visible));
            std::vector<std::int32_t> qsa_chunk_positions_host(static_cast<std::size_t>(len));
            for (int i = 0; i < len; ++i)
                qsa_chunk_positions_host[static_cast<std::size_t>(i)] = base_i + t0 + i;
            const std::array<std::int32_t, 1> qsa_chunk_valid_host{len};
            const std::array<std::int32_t, 1> qsa_chunk_table_rows_host{qsa_table_row_host_};
            ScopedValue<std::span<const std::int32_t>> qsa_chunk_positions_binding(
                active_qsa_positions_host_,
                std::span<const std::int32_t>(qsa_chunk_positions_host));
            ScopedValue<std::span<const std::int32_t>> qsa_chunk_valid_binding(
                active_valid_columns_host_, std::span<const std::int32_t>(qsa_chunk_valid_host));
            ScopedValue<std::span<const std::int32_t>> qsa_chunk_table_rows_binding(
                active_qsa_table_rows_host_,
                std::span<const std::int32_t>(qsa_chunk_table_rows_host));

            // This chunk is one row of `len` tokens: every column is live, the record base is the
            // chunk's first absolute position and the record offset is zero. A chunk is never graph
            // captured, so these three are the pass's host values.
            QsaPassBinding qsa;
            begin_qsa_pass(work_, config_, 1, qsa);
            if (qsa.active) {
                std::int32_t columns_host = len;
                std::int32_t base_host    = base_i + t0;
                std::int32_t offset_host  = 0;
                copy_i32(&columns_host, qsa.columns, s);
                copy_i32(&base_host, qsa.base, s);
                copy_i32(&offset_host, qsa.offsets, s);
                copy_i32(&linear_state_source_slot_, qsa.source_slot, s);
                copy_i32(&linear_state_destination_slot_, qsa.destination_slot, s);
            }
            ScopedValue<const Tensor*> qsa_columns_binding(active_qsa_columns_,
                                                           qsa.active ? &qsa.columns : nullptr);
            ScopedValue<const Tensor*> qsa_base_binding(active_qsa_base_positions_,
                                                        qsa.active ? &qsa.base : nullptr);
            ScopedValue<const Tensor*> qsa_offsets_binding(active_qsa_offsets_,
                                                           qsa.active ? &qsa.offsets : nullptr);
            ScopedValue<const Tensor*> qsa_source_binding(active_qsa_source_slots_,
                                                          qsa.active ? &qsa.source_slot : nullptr);
            ScopedValue<const Tensor*> qsa_destination_binding(
                active_qsa_destination_slots_, qsa.active ? &qsa.destination_slot : nullptr);

            Tensor x = roots.residual;
            ops::embedding(ids_device, *embed_, x, s);
            if (!local_scatter_indices.empty()) {
                Tensor indices_device = roots.scatter_indices;
                copy_i32(local_scatter_indices.data(), indices_device, s);
                Tensor embeddings = vision_chunk.embeddings.slice(
                    1, visual_begin, static_cast<std::int32_t>(local_scatter_indices.size()));
                ops::scatter(embeddings, indices_device, x, s);
            }
            chunk_probe.mark(ChunkProbe::kEmbed);
            gap_stamp("chunk.embed", 0);
            if constexpr (Tap::enabled) { tap.begin(x); }
            gap_stamp("chunk.tap", 0);
            PlePassWindow ple_window(ple_, ctx_.execution_view());
            if (ple_) {
                // One window per chunk: the chunk's own ids are the window, every column is live,
                // and the sequence keeps its own lane. `ids` is the pass's Host view, which is what
                // the n-gram hash needs; the Device ids below are a separate copy of it.
                const std::array<std::int32_t, 1> slot{ple_lane_};
                const std::array<std::uint32_t, 1> live{static_cast<std::uint32_t>(len)};
                const ple::PleStepWindow window{
                    .ids           = std::span<const std::int32_t>(ids.data(), std::size_t(len)),
                    .slots         = slot,
                    .valid_columns = live,
                    .tokens        = len};
                // Ledger 122: a chunk window is one gather of every page the chunk hashes to (~40k
                // pages at 3039 columns) and the first block that reads it is the PLE block, so the
                // window is opened here and awaited there (`PleTextStage::apply`). The three
                // conditions a captured layer stack needs keep this synchronous: the upload has to
                // be outside the capture, and only a stack that cannot be captured runs blocks that
                // wait for the Host. A window too narrow to be worth hiding stays synchronous too.
                const bool defer =
                    len >= kPleDeferMinColumns &&
                    !(PrefillLayerGraphs::instance().enabled() && layer_stack_capturable());
                ple_->stage().begin(window, ctx_.execution_view(), defer);
                gap_stamp("chunk.ple_open", 0);
                ple_window.opened(len, false);
            }
            auto& stack_graphs = PrefillLayerGraphs::instance();
            gap_stamp("chunk.layers_in", 0);
            // The stack is only capturable when no layer can take the expert split path: its host
            // fetch synchronises the stream, which a capture forbids. The engine sets this once the
            // pool exists (ExpertCache::all_experts_resident()).
            prefill_gpu_begin(s);
            const bool loop_active =
                ninfer::loop::loop_adapter().loaded() && !ninfer::loop::loop_adapter_bypass();
            if (!loop_cd_gating && !loop_active && stack_graphs.enabled() &&
                layer_stack_capturable()) {
                std::uint64_t key = 1469598103934665603ULL;
                const auto mix    = [&key](std::uintptr_t value) {
                    key ^= value;
                    key *= 1099511628211ULL;
                };
                mix(static_cast<std::uintptr_t>(len));
                mix(reinterpret_cast<std::uintptr_t>(x.data));
                mix(reinterpret_cast<std::uintptr_t>(positions.data));
                mix(reinterpret_cast<std::uintptr_t>(rope_positions.data));
                mix(reinterpret_cast<std::uintptr_t>(ids_device.data));
                // task-29: the pruned body is a different node list from the full last layer, so
                // the two must never share a captured graph for the same buffer pointers/length.
                mix(static_cast<std::uintptr_t>(last_layer_pruned ? 1U : 0U));
                stack_graphs.run(key, s, [&] { run_layers(x, Phase::Prefill, tap); });
                if (probe_env("NINFER_PREFILL_GRAPH_DEBUG") != nullptr) {
                    std::fprintf(stderr, "[pfkey] len=%d x=%p pos=%p rope=%p ids=%p key=%016llx\n",
                                 len, x.data, positions.data, rope_positions.data, ids_device.data,
                                 static_cast<unsigned long long>(key));
                    std::fflush(stderr);
                }
            } else {
                run_layers(x, Phase::Prefill, tap);
            }
            gap_stamp("chunk.layers_out", 0);
            ple_window.close();
            gap_stamp("chunk.ple_close", 0);
            if constexpr (requires { tap.capture_positions(positions, s); }) {
                tap.capture_positions(positions, s);
            }
            chunk_probe.mark(ChunkProbe::kLayers);

            prefill_gpu_report(len);
            // task-29: a pruned chunk published no hidden rows. Its final_chunk/MTP/checkpoint
            // gates are all closed by the predicate, so skip the final fold, the sample/xf write
            // and the MTP/checkpoint consumers; the chunk probe still records its phase marks.
            if (!last_layer_pruned) {
            // The frame the Program keeps per column is the MTP conditioning feature: the
            // pre-final-mixer residual on a four-stream model, the head's sample otherwise. The
            // sample is still needed for the sampled token and for the checkpoint's hidden, so both
            // are produced (and coincide on the single-stream form).
            const bool streams = mtp_frame_width() != config_.hidden_size;
            Tensor xf = prefill_hidden_.data != nullptr
                            ? matrix_window(prefill_hidden_, len)
                            : work_.alloc(DType::BF16, {dimension(mtp_frame_width()), len});
            // With four streams the frame and the head's sample are different tensors: the frame is the
            // pre-final-mixer residual (MTP's conditioning) and the sample is the final mixer's 2560
            // output. A caller that asked for the sample by name gets it written here; otherwise it is
            // the pass's own scratch, exactly as before. Publishing it does not touch the frame.
            Tensor sample =
                !streams    ? xf
                : head_sample_output_ != nullptr
                    ? matrix_window(*head_sample_output_, len)
                    : work_.alloc(DType::BF16, {dimension(config_.hidden_size), len});
            final_hidden(x, sample, len);
            residual_dump("sample", sample, 2560, len, -100, s);
            if (streams) {
                const Tensor residual = hc_.residual.view({dimension(mtp_frame_width()), len});
                core::copy_bytes(xf.data, residual.data, residual.bytes(),
                                 core::TransferDirection::DeviceToDevice, s);
            }

            if (is_last) {
                Tensor last_xf = sample.slice(1, len - 1, 1);
                Tensor logits  = matrix_window(io_.logits, 1);
                project(last_xf, *lm_head_, logits, work_, s);
                // Set io_.pos to the bonus token's absolute position (base + T) before picking so
                // the sampler RNG is keyed by it (prefill purpose keeps it distinct from the first
                // decode step, which reuses the same io_.pos).
                ops::set_i32_scalar(io_.pos, base_i + T, s);
                ops::set_i32_scalar(io_.rope_pos, base_i + T + rope_delta_, s);
                if (sampling_config_ != nullptr) {
                    ops::sample(logits, io_.token,
                                dimension(parameters_.model.resources().public_token_count),
                                sampling_config_, io_.pos, ops::kSamplePurposePrefill, work_, s);
                } else {
                    ops::argmax(logits, io_.token,
                                dimension(parameters_.model.resources().public_token_count), s);
                }
            }

            chunk_probe.mark(ChunkProbe::kFinal);
            gap_stamp("chunk.final", 0);

            if (prepare_mtp_prompt) {
                const std::uint32_t alignment_tokens =
                    multimodal != nullptr ? static_cast<std::uint32_t>(multimodal->token_ids.size())
                    : text_prefill != nullptr
                        ? static_cast<std::uint32_t>(text_prefill->token_ids.size())
                        : static_cast<std::uint32_t>(T);
                const std::uint32_t alignment_begin =
                    multimodal != nullptr || text_prefill != nullptr
                        ? prompt_t0
                        : static_cast<std::uint32_t>(t0);
                const text_arch::MtpAlignmentWindow mtp_window = text_arch::plan_mtp_alignment_window(
                    alignment_tokens, alignment_begin, static_cast<std::uint32_t>(len));
                const std::span<const int> alignment_ids =
                    multimodal != nullptr     ? multimodal->token_ids
                    : text_prefill != nullptr ? text_prefill->token_ids
                                              : ids;
                const int prompt_columns =
                    len - static_cast<int>(mtp_window.final_column_uses_generated_token);
                Tensor mtp_ids = work_.alloc(DType::I32, {len});
                if (prompt_columns != 0) {
                    Tensor prompt_mtp_ids = mtp_ids.slice(0, 0, prompt_columns);
                    copy_i32(alignment_ids.data() + mtp_window.shifted_embedding_begin,
                             prompt_mtp_ids, s);
                }
                if (mtp_window.final_column_uses_generated_token) {
                    Tensor generated_mtp_id = mtp_ids.slice(0, len - 1, 1);
                    core::copy_bytes(generated_mtp_id.data, io_.token.data, sizeof(std::int32_t),
                                     core::TransferDirection::DeviceToDevice, s);
                }

                Tensor mtp_input_embeddings;
                const Tensor* mtp_input_embeddings_ptr = nullptr;
                if (multimodal != nullptr) {
                    mtp_input_embeddings =
                        work_.alloc(DType::BF16, {dimension(config_.hidden_size), len});
                    ops::embedding(mtp_ids, *embed_, mtp_input_embeddings, s);
                    if (vision_chunk.control != nullptr) {
                        const text_arch::MtpVisualOverlap overlap = text_arch::shifted_visual_overlap(
                            vision_chunk.control->scatter_indices, alignment_tokens, mtp_window);
                        if (!overlap.empty()) {
                            Tensor shifted_indices = workspace::visual_scatter_indices(
                                work_, static_cast<std::int32_t>(overlap.size()));
                            text_arch::detail::scatter_shifted_visual_embeddings(
                                mtp_input_embeddings, vision_chunk.embeddings, overlap,
                                shifted_indices, s);
                        }
                    }
                    mtp_input_embeddings_ptr = &mtp_input_embeddings;
                }
                if (is_last && mtp_proposal_extent_ != 0) {
                    Tensor logits = matrix_window(io_.logits, 1);
                    Tensor draft0 = io_.mtp->draft_tokens.slice(0, 0, 1);
                    mtp_prefill_chunk(mtp_ids, xf, mtp_input_embeddings_ptr, positions,
                                      rope_positions, chunk_envelope, true, &io_.mtp->ar_hidden,
                                      &io_.mtp->ar_conditioning, &logits, &draft0);

                    Tensor ar_position = io_.mtp->position.slice(0, 0, 1);
                    ops::set_i32_scalar(ar_position, base_i + T, s);
                    for (int i = 1; i < static_cast<int>(mtp_proposal_extent_); ++i) {
                        Tensor prev_token = io_.mtp->draft_tokens.slice(0, i - 1, 1);
                        Tensor next_token = io_.mtp->draft_tokens.slice(0, i, 1);
                        Tensor next_hidden =
                            work_.alloc(DType::BF16, {dimension(config_.hidden_size), 1});
                        const auto ar_visible = static_cast<std::uint32_t>(base_i + T + i);
                        const ops::CausalAttentionExecutionEnvelope ar_envelope{ar_visible,
                                                                                ar_visible};
                        mtp_forward_ar_step(prev_token, io_.mtp->ar_conditioning, ar_position,
                                            ar_envelope, next_hidden, logits, next_token, {},
                                            &io_.mtp->ar_conditioning);
                        core::copy_bytes(io_.mtp->ar_hidden.data, next_hidden.data,
                                         io_.mtp->ar_hidden.bytes(),
                                         core::TransferDirection::DeviceToDevice, s);
                        ops::increment_i32_scalar(ar_position, s);
                    }
                } else {
                    mtp_prefill_chunk(mtp_ids, xf, mtp_input_embeddings_ptr, positions,
                                      rope_positions, chunk_envelope, false, nullptr, nullptr,
                                      nullptr, nullptr);
                }
            }
            chunk_probe.mark(ChunkProbe::kMtp);
            gap_stamp("chunk.mtp", 0);

            if (split_rel > 0 && t0 + len == split_rel &&
                rewrite_checkpoint_hidden_output_ != nullptr) {
                require_tensor_shape(*rewrite_checkpoint_hidden_output_, DType::BF16,
                                     {dimension(mtp_frame_width()), 1},
                                     "rewrite checkpoint hidden output");
                const Tensor checkpoint_hidden = xf.slice(1, len - 1, 1);
                core::copy_bytes(rewrite_checkpoint_hidden_output_->data, checkpoint_hidden.data,
                                 checkpoint_hidden.bytes(),
                                 core::TransferDirection::DeviceToDevice, s);
            }
            } else {
                chunk_probe.mark(ChunkProbe::kFinal);
                gap_stamp("chunk.final", 0);
                chunk_probe.mark(ChunkProbe::kMtp);
                gap_stamp("chunk.mtp", 0);
            }
        }

        if constexpr (requires { tap.consume_prefill_chunk(len, false); }) {
            work_.reset();
            tap.consume_prefill_chunk(len, split_rel > 0 && t0 + len == split_rel);
        }
        chunk_probe.mark(ChunkProbe::kDraftSink);
        chunk_probe.report(len);

        t0 += len;
        break;
    }

    prefill_split_frontier_ = -1;

    if (prefill_gpu_timer_) { prefill_gpu_timer_->record_stop(); }
    timing.begin_wait();
    ctx_.synchronize();
    timing.end_wait();
    PartitionProbe::block_end(static_cast<std::int32_t>(t0));
    if (prefill_gpu_timer_) {
        timing.include({.gpu_elapsed_ns = static_cast<std::uint64_t>(
                            static_cast<double>(prefill_gpu_timer_->elapsed_ms()) * 1.0e6 + 0.5)});
    }
    work_.reset();
    return PrefillChunkResult{.processed_tokens = static_cast<std::uint32_t>(t0),
                              .finalized        = finalize_at_end && t0 == T,
                              .timing           = timing.finish(),
                              .last_layer_pruned = last_layer_pruned};
}

PrefillChunkResult TextContext::prefill_chunk(std::span<const int> full_ids, std::uint32_t begin,
                                              std::uint32_t nominal_length, bool finalize_at_end) {
    if (begin >= full_ids.size() || nominal_length == 0 ||
        nominal_length > full_ids.size() - begin) {
        throw std::invalid_argument("text prefill chunk is outside the prompt");
    }
    const TextPrefill text_prefill{full_ids, begin};
    NullTap tap;
    return prefill_impl(full_ids.subspan(begin, nominal_length), &text_prefill, nullptr, tap,
                        finalize_at_end);
}

PrefillChunkResult TextContext::prefill_chunk(std::span<const int> full_ids, std::uint32_t begin,
                                              std::uint32_t nominal_length, bool finalize_at_end,
                                              DFlashFeatureSink& sink) {
    if (begin >= full_ids.size() || nominal_length == 0 ||
        nominal_length > full_ids.size() - begin) {
        throw std::invalid_argument("text prefill chunk is outside the prompt");
    }
    const TextPrefill text_prefill{full_ids, begin};
    return prefill_impl(full_ids.subspan(begin, nominal_length), &text_prefill, nullptr, sink,
                        finalize_at_end);
}

PrefillChunkResult TextContext::prefill_chunk(const text_arch::PreparedPromptData& input,
                                              std::uint32_t begin, std::uint32_t nominal_length,
                                              VisionPrefillSession& vision, bool finalize_at_end) {
    if (begin >= input.token_ids.size() || nominal_length == 0 ||
        nominal_length > input.token_ids.size() - begin) {
        throw std::invalid_argument("multimodal prefill chunk is outside the prompt");
    }
    const std::span<const int> tokens(input.token_ids);
    const MultimodalPrefill multimodal{tokens, input.positions, &vision, begin, input.rope_delta};
    NullTap tap;
    return prefill_impl(tokens.subspan(begin, nominal_length), nullptr, &multimodal, tap,
                        finalize_at_end);
}

PrefillChunkResult TextContext::prefill_chunk(const text_arch::PreparedPromptData& input,
                                              std::uint32_t begin, std::uint32_t nominal_length,
                                              VisionPrefillSession& vision, bool finalize_at_end,
                                              DFlashFeatureSink& sink) {
    if (begin >= input.token_ids.size() || nominal_length == 0 ||
        nominal_length > input.token_ids.size() - begin) {
        throw std::invalid_argument("multimodal prefill chunk is outside the prompt");
    }
    const std::span<const int> tokens(input.token_ids);
    const MultimodalPrefill multimodal{tokens, input.positions, &vision, begin, input.rope_delta};
    return prefill_impl(tokens.subspan(begin, nominal_length), nullptr, &multimodal, sink,
                        finalize_at_end);
}

const LinearParameters* tier0_vocab_prefix_head(const LinearParameters& base, int rows,
                                                cudaStream_t stream, int* out_rows) noexcept {
    return mtp_tier0_prefix_head(base, rows, stream, out_rows);
}

} // namespace ninfer::models::text_arch::execution
