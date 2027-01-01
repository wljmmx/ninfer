#include "models/common/text_arch/program/graph_execution.h"
#include "models/common/text_arch/execution/linear.h"
#include <cmath>
#include <string>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>
#include "models/common/text_arch/execution/verify_probe.h"
#include "models/common/text_arch/execution/layer_capture.h"
#include "models/common/text_arch/execution/tier0_vocab.h"
#include "models/common/text_arch/execution/tree16_verify.h"
#include "models/common/text_arch/execution/tree16_state.h"
#include "models/common/text_arch/execution/tree16_gdn.h"
#include "ops/softmax_attention/qsa/qsa_tree16.h"
#include "ops/softmax_attention/qsa/qsa_tree16_ops.h"
#include "models/common/text_arch/state/qsa_stream_runtime.h"
#include "core/controller_mode.h"
#include "models/common/text_arch/program/internal.h"
#include "models/common/text_arch/program/execution_context.h"
#include "models/common/text_arch/execution/workspace.h"

#include "core/nvtx.h"
#include "core/transfer.h"
#include "ninfer/ops/argmax.h"
#include "ninfer/ops/dynamic_grouped_conv.h"
#include "ninfer/ops/context_kv_materialize.h"
#include "ninfer/ops/rmsnorm_rope.h"
#include "ninfer/ops/rmsnorm_pack_tail.h"
#include "ninfer/ops/linear_topk.h"
#include "ninfer/ops/logits_topk.h"
#include "ninfer/ops/candidate_selector.h"
#include "ninfer/ops/attn_input_proj.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/kv_cache_append.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/linear_add.h"
#include "ninfer/ops/linear_pair.h"
#include "ninfer/ops/linear_swiglu.h"
#include "ninfer/ops/prepare_masked_block.h"
#include "ninfer/ops/prepare_ragged_prefix.h"
#include "ninfer/ops/rmsnorm.h"
#include "ninfer/ops/rope.h"
#include "ninfer/ops/scalar.h"
#include "ninfer/ops/scatter.h"
#include "ninfer/ops/sliding_window_attention.h"
#include "ninfer/ops/softmax_attention.h"
#include "ninfer/ops/speculative_round.h"
#include "ops/dflash2/pack_drafter.h"
#include "ops/dflash2/strata/kernels/dflash2.hpp"

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <utility>

namespace ninfer::models::text_arch::execution {
namespace {

using detail::DFlashPersistentState;

// T16 task-81/86: per-lane EV width selectors for Tree-16 width clipping (NINFER_DF2_TREE16_EV,
// default off). One selector per engine lane keeps hysteresis/online state independent across rows;
// the cost table is read once from NINFER_DF2_TREE16_EV_* env (see dflash2_tree16.h). All state is
// host-only: Forward picks T with choose_tree16_T, Finish records the live width T it actually
// staged per lane in the feedback router, and decode.cpp feeds back the round's host-measured wall
// time + accepted drafts after its existing stream wait (see tree16_ev_* below; no new sync).
strata::spec::Tree16EvSelector& tree16_ev_selector(int lane) {
    static std::array<strata::spec::Tree16EvSelector,
                      ninfer::dflash2::PackDrafter::kMaxSequences>
        selectors = [] {
            std::array<strata::spec::Tree16EvSelector,
                       ninfer::dflash2::PackDrafter::kMaxSequences>
                out{};
            const strata::spec::Tree16EvConfig cfg =
                strata::spec::df2_tree16_ev_config_from_env();
            for (auto& selector : out) {
                selector = strata::spec::Tree16EvSelector(cfg);
            }
            return out;
        }();
    const int index =
        (lane >= 0 && lane < static_cast<int>(selectors.size())) ? lane : 0;
    return selectors[static_cast<std::size_t>(index)];
}

strata::spec::Tree16EvFeedback& tree16_ev_feedback() {
    static strata::spec::Tree16EvFeedback feedback{};
    return feedback;
}

// NINFER_DFLASH_TIMING=1 splits one DFlash context append into CUDA-event intervals and prints them
// once per call. The profile the append needs is "where does a prefill chunk's draft half go", and
// the answer has to be per segment: a single nvtx range around the call cannot separate a slow GEMM
// from a slow KV append. Default off, and then every method returns before touching CUDA.
class AppendTiming {
public:
    enum Category : int {
        kFeatureProject = 0,
        kContextNorm,
        kContextMaterialize,
        kLayerLinearPair,
        kKeyNorm,
        kRope,
        kKvAppend,
        kCategoryCount,
    };

    static bool enabled() {
        static const bool on = std::getenv("NINFER_DFLASH_TIMING") != nullptr;
        return on;
    }

    explicit AppendTiming(cudaStream_t stream) : stream_(stream) {
        if (!enabled()) { return; }
        // The decode path calls the same append inside a captured graph. Creating or recording a
        // timing event there invalidates the capture, so the probe stands down on a capturing
        // stream instead of corrupting the graph it is trying to measure from the outside.
        cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &status) == cudaSuccess &&
            status != cudaStreamCaptureStatusNone) {
            return;
        }
        for (cudaEvent_t& event : events_) {
            if (cudaEventCreate(&event) != cudaSuccess) { return; }
        }
        created_ = true;
        mark(kCategoryCount);
    }

    AppendTiming(const AppendTiming&)            = delete;
    AppendTiming& operator=(const AppendTiming&) = delete;

    ~AppendTiming() {
        if (!created_) { return; }
        for (cudaEvent_t event : events_) { cudaEventDestroy(event); }
    }

    void mark(Category category) {
        if (!created_ || count_ >= static_cast<int>(events_.size())) { return; }
        if (cudaEventRecord(events_[static_cast<std::size_t>(count_)], stream_) != cudaSuccess) {
            return;
        }
        if (count_ > 0) { interval_category_[static_cast<std::size_t>(count_)] = category; }
        ++count_;
    }

    void report(const char* label, int width, int batch) {
        if (!created_ || count_ < 2) { return; }
        cudaEventSynchronize(events_[static_cast<std::size_t>(count_ - 1)]);
        std::array<double, kCategoryCount> total{};
        double span = 0.0;
        for (int i = 0; i < count_ - 1; ++i) {
            float ms = 0.0F;
            if (cudaEventElapsedTime(&ms, events_[static_cast<std::size_t>(i)],
                                     events_[static_cast<std::size_t>(i + 1)]) != cudaSuccess) {
                continue;
            }
            const int category = interval_category_[static_cast<std::size_t>(i + 1)];
            if (category >= 0 && category < kCategoryCount) {
                total[static_cast<std::size_t>(category)] += static_cast<double>(ms);
            }
            span += static_cast<double>(ms);
        }
        std::fprintf(stderr,
                     "[df] %s width=%d batch=%d intervals=%d total=%.2f ms | feature=%.2f norm=%.2f "
                     "materialize=%.2f kv_proj=%.2f knorm=%.2f rope=%.2f kv_append=%.2f\n",
                     label, width, batch, count_ - 1, span, total[kFeatureProject],
                     total[kContextNorm], total[kContextMaterialize], total[kLayerLinearPair],
                     total[kKeyNorm], total[kRope], total[kKvAppend]);
        std::fflush(stderr);
    }

private:
    static constexpr std::size_t kMaxMarks = 128;

    cudaStream_t stream_ = nullptr;
    bool created_        = false;
    int count_           = 0;
    std::array<cudaEvent_t, kMaxMarks> events_{};
    std::array<int, kMaxMarks> interval_category_{};
};

// task-101 diagnostic: split the pack-native draft round into its actual pieces. Events are
// recorded only on an already-eager Forward (the caller checks !capturing) and only when both this
// timer and the existing phase timer are enabled; finish() piggybacks on the phase timer's accept
// synchronization. C1 only: batch>1 would overwrite the same marks once per lane.
class PackSubphaseTiming {
public:
    enum Event : int {
        kStart = 0,
        kPrep,
        kContext,
        kProposeStart,
        kBlockStart,
        kBlockDone,
        kHeadStart,
        kHeadDone,
        kSelectDone,
        kProposeEnd,
        kD2H,
        kEnd,
        kCount,
    };

    PackSubphaseTiming() {
        const char* path = std::getenv("NINFER_DFLASH2_SUBPHASE_TIMER");
        if (path == nullptr || *path == '\0') { return; }
        file_ = std::fopen(path, "wb");
        if (file_ == nullptr) { return; }
        for (cudaEvent_t& event : events_) {
            if (cudaEventCreate(&event) != cudaSuccess) { return; }
        }
        active_ = true;
    }

    [[nodiscard]] bool active() const { return active_; }

    void begin(cudaStream_t stream, int k, int batch, int width) {
        if (!active_ || batch != 1) { return; }
        k_ = k;
        batch_ = batch;
        width_ = width;
        armed_ = cudaEventRecord(events_[kStart], stream) == cudaSuccess;
    }

    void mark(Event event, cudaStream_t stream) {
        if (!active_ || !armed_) { return; }
        (void)cudaEventRecord(events_[event], stream);
    }

    void finish() {
        if (!active_ || !armed_) { return; }
        float ms[kCount] = {};
        for (int i = 0; i + 1 < kCount; ++i) {
            if (cudaEventElapsedTime(&ms[i], events_[i], events_[i + 1]) != cudaSuccess) {
                (void)cudaGetLastError();
                armed_ = false;
                return;
            }
        }
        const double prep = ms[kStart];
        const double context = ms[kPrep];
        const double proposal = ms[kProposeStart] + ms[kBlockStart] + ms[kBlockDone] +
                                ms[kHeadStart] + ms[kHeadDone] + ms[kSelectDone];
        const double block = ms[kBlockStart];
        const double head = ms[kHeadStart];
        const double select = ms[kHeadDone];
        const double proposal_other = proposal - block - head - select;
        const double d2h = ms[kProposeEnd];
        const double verify_prep = ms[kD2H];
        double total = 0.0;
        for (int i = 0; i + 1 < kCount; ++i) { total += ms[i]; }
        std::fprintf(file_,
                     "%llu,%d,%d,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f\n",
                     static_cast<unsigned long long>(round_), k_, batch_, width_, prep, context,
                     proposal, block, head, select, proposal_other, d2h, verify_prep, total);
        std::fflush(file_);
        ++round_;
        armed_ = false;
    }

private:
    std::FILE* file_ = nullptr;
    cudaEvent_t events_[kCount] = {};
    bool active_ = false;
    bool armed_ = false;
    int k_ = 0;
    int batch_ = 0;
    int width_ = 0;
    std::uint64_t round_ = 0;
};

PackSubphaseTiming& pack_subphase_timing() {
    static PackSubphaseTiming timing;
    return timing;
}

// task-101 CPU replay input: save one pack-draft head input (BF16, hidden-fastest column outer) and
// the exact A16 Q5 top-16 (candidate-fastest per column). Off unless the env names a file prefix;
// this is a diagnostic, not a product path.
void dump_pack_head_if_requested(const void* head_bf16, const void* ids_i32, const void* scores_f32,
                                 int hidden, int columns, int top_k, cudaStream_t stream) {
    const char* prefix = std::getenv("NINFER_DFLASH2_HEAD_DUMP");
    if (prefix == nullptr || *prefix == '\0') { return; }
    static bool done = false;
    if (done) { return; }
    done = true;
    std::vector<unsigned char> head(static_cast<std::size_t>(hidden) * columns * 2);
    std::vector<std::int32_t> ids(static_cast<std::size_t>(top_k) * columns);
    std::vector<float> scores(static_cast<std::size_t>(top_k) * columns);
    CUDA_CHECK(cudaMemcpyAsync(head.data(), head_bf16, head.size(), cudaMemcpyDeviceToHost,
                               stream));
    CUDA_CHECK(cudaMemcpyAsync(ids.data(), ids_i32, ids.size() * sizeof(std::int32_t),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(scores.data(), scores_f32, scores.size() * sizeof(float),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const std::string base(prefix);
    const auto write = [&](const char* suffix, const void* data, std::size_t bytes) {
        std::FILE* file = std::fopen((base + suffix).c_str(), "wb");
        if (file == nullptr) { throw std::runtime_error("could not open DFlash head dump file"); }
        const std::size_t wrote = std::fwrite(data, 1, bytes, file);
        std::fclose(file);
        if (wrote != bytes) { throw std::runtime_error("short DFlash head dump write"); }
    };
    write(".head.bin", head.data(), head.size());
    write(".ids.bin", ids.data(), ids.size() * sizeof(std::int32_t));
    write(".scores.bin", scores.data(), scores.size() * sizeof(float));
    std::FILE* meta = std::fopen((base + ".meta.txt").c_str(), "w");
    if (meta != nullptr) {
        std::fprintf(meta,
                     "head=BF16 shape=[%d,%d] layout=hidden-fastest,column-outer\n"
                     "ids=I32 shape=[%d,%d] layout=candidate-fastest,column-outer\n"
                     "scores=FP32 shape=[%d,%d] layout=candidate-fastest,column-outer\n",
                     hidden, columns, top_k, columns, top_k, columns);
        std::fclose(meta);
    }
}

void require_dflash_state(const PrefillContext& state) {
    const auto& draft = state.execution.parameters.model.config().draft;
    const bool pack_native = draft && draft->pack_native;
    if (state.dflash == nullptr ||
        (!pack_native && !state.execution.parameters.draft.has_value())) {
        throw std::logic_error("masked draft schedule requires its weights and state");
    }
}

// Whether this artifact's DFlash2 drafter is the upstream DF2P pack (the pack-native path) rather
// than ninfer draft parameters (the Flash-Next path).
bool pack_draft_native(const execution::Parameters& parameters) {
    const auto& draft = parameters.model.config().draft;
    return draft.has_value() && draft->pack_native;
}

// The pack-native drafter, created on first use from the artifact's `resource/dflash2/pack` host
// bytes. It owns its device weights and rings; the engine's Parameters hold no draft weights.
ninfer::dflash2::PackDrafter* pack_drafter_instance(DFlashPersistentState& dflash,
                                                    ExecutionCore& execution) {
    if (dflash.pack_drafter) {
        return static_cast<ninfer::dflash2::PackDrafter*>(dflash.pack_drafter.get());
    }
    const auto& handle = execution.parameters.model.dflash2_pack();
    if (!handle.has_value()) {
        throw std::logic_error("pack-native DFlash2 artifact has no DF2P pack resource");
    }
    auto drafter = std::make_shared<ninfer::dflash2::PackDrafter>();
    std::string error;
    if (!drafter->load(execution.parameters.model.host_bytes(*handle),
                       execution.device.device, execution.device.stream, error)) {
        throw std::runtime_error("DFlash2 pack load failed: " + error);
    }
    std::fprintf(stderr,
                 "[dflash2] pack-native drafter: hidden=%d layers=%d taps=%zu heads=%d/%d "
                 "inter=%d window=%d rank=%d\n",
                 drafter->geometry().hidden, drafter->geometry().layers,
                 drafter->geometry().taps.size(), drafter->geometry().q_heads,
                 drafter->geometry().kv_heads, drafter->geometry().intermediate,
                 drafter->geometry().window, drafter->geometry().rank);
    std::fflush(stderr);
    dflash.pack_drafter = drafter;
    return drafter.get();
}

DFlashPersistentState& dflash_state(PrefillContext& state) {
    require_dflash_state(state);
    return *state.dflash;
}

DFlashPersistentState& dflash_state(DFlashBatchContext& state) { return state.dflash; }

DFlashPersistentState& dflash_state(DFlashAppendContext& state) { return state.dflash; }

DFlashFeatureSink prefill_feature_sink_impl(PrefillContext& state,
                                            DFlashFeatureSink::PrefillConsumer consume_prefill) {
    {
        require_dflash_state(state);
        const auto& target = state.execution.parameters.model.config().text;
        const auto& config = *state.execution.parameters.model.config().draft;
        return DFlashFeatureSink{
            .features        = &dflash_state(state).prefill_features,
            .positions       = &dflash_state(state).prefill_positions,
            .layers          = std::span<const std::uint32_t>(config.target_layer_ids),
            .consume_prefill = std::move(consume_prefill),
        };
    }
}

DFlashFeatureSink batch_feature_sink_impl(DFlashBatchContext& state, const Tensor& lanes,
                                          const Tensor& valid_columns, std::int32_t width,
                                          std::int32_t batch_size) {
    {
        const auto& target = state.execution.parameters.model.config().text;
        const auto& config = *state.execution.parameters.model.config().draft;
        return DFlashFeatureSink{
            .batch_features      = &dflash_state(state).pending_features,
            .batch_lanes         = &lanes,
            .batch_valid_columns = &valid_columns,
            .batch_width         = width,
            .batch_size          = batch_size,
            .layers              = std::span<const std::uint32_t>(config.target_layer_ids),
        };
    }
}

// The fused context materialization is a geometry contract, not a model identity: five fully local
// layers, the D128/H8 context head, a Q8 kernel projection at the target width, and the eps the
// fused norm uses. A Qwen4-generation draft (2 K/V heads, BF16 or a different width) takes the
// generic per-layer path instead. The RoPE base is an argument, so drafts whose config carries
// another base still take the fused path.
bool dflash2_fused_context(const DraftConfig& config, const TextConfig& target,
                           const DraftParameters& draft) {
    if (!config.dflash2 || draft.layers.empty()) { return false; }
    const auto& head = draft.layers.front().context_key.weight;
    return config.num_hidden_layers == ops::kContextKVMaterializeLayers &&
           config.local_layer_count() == ops::kContextKVMaterializeLayers &&
           config.rms_norm_eps == 1e-6F &&
           dimension(config.attention.key_width()) == 1024 &&
           dimension(config.attention.num_key_value_heads) == 8 &&
           dimension(config.attention.head_dim) == 128 && head.qtype == QType::Q8_G32_FP16 &&
           head.k == dimension(target.hidden_size);
}

// The Qwen4-generation DFlash2 draft is the one whose target taps are block inputs; its attention is
// 16 query / 2 K/V heads and its own rows are causal keys.
bool qwen4_draft_geometry(const DraftConfig& config) {
    return config.dflash2.has_value() && config.block_input_taps;
}

// A row block of a BF16 contiguous parent as a standalone Weight. The fused Q/K/V parent the draft
// binds is one matrix; the Qwen4 path feeds its three projections through three Linears because the
// packed Q8 three-output op is written for the Flash-Next [4096 | 1024 | 1024] row split.
Weight bf16_row_block(const Weight& parent, std::int32_t first_row, std::int32_t rows) {
    Weight out = parent;
    out.n      = rows;
    out.shape[0]        = rows;
    out.padded_shape[0] = rows;
    const auto offset   = static_cast<std::size_t>(first_row) *
                        static_cast<std::size_t>(parent.k) * sizeof(std::uint16_t);
    out.qdata = static_cast<const std::uint8_t*>(parent.qdata) + offset;
    out.payload = out.qdata;
    out.payload_bytes = static_cast<std::uint64_t>(rows) * static_cast<std::uint64_t>(parent.k) *
                        sizeof(std::uint16_t);
    return out;
}

// The draft block's Q/K/V projection. The Flash-Next draft keeps one Q8 parent whose three row
// blocks the packed attn-input op reads; a BF16 Qwen4 parent runs three plain Linears over the same
// rows.
template <class State>
void project_draft_qkv(State& state, const Tensor& input, const DraftBlockParameters& weight,
                       Tensor& query, Tensor& key, Tensor& value, int columns) {
    const auto& config = *state.execution.parameters.model.config().draft;
    const auto& target = state.execution.parameters.model.config().text;
    const auto& fused  = weight.query_key_value;
    const std::int32_t q_rows  = query.ne[0] * query.ne[1];
    const std::int32_t kv_rows = key.ne[0] * key.ne[1];
    Tensor q_flat              = query.view({q_rows, columns});
    Tensor k_flat              = key.view({kv_rows, columns});
    Tensor v_flat              = value.view({kv_rows, columns});
    Tensor x                   = input.view({dimension(target.hidden_size), columns});
    if (!qwen4_draft_geometry(config)) {
        ops::attn_input_proj(x, fused.weight, q_flat, k_flat, v_flat, state.execution.device.stream);
        return;
    }
    if (fused.weight.qtype != QType::BF16 || fused.weight.layout != QuantLayout::Contiguous ||
        fused.weight.n != q_rows + 2 * kv_rows) {
        throw std::invalid_argument(
            "masked draft Q/K/V: the Qwen4 path needs one BF16 contiguous fused parent (qtype=" +
            std::to_string(static_cast<int>(fused.weight.qtype)) +
            " layout=" + std::to_string(static_cast<int>(fused.weight.layout)) +
            " n=" + std::to_string(fused.weight.n) +
            " expected=" + std::to_string(q_rows + 2 * kv_rows) + ")");
    }
    const Weight parent = fused.weight;
    auto scope          = state.execution.work.scope();
    ops::linear(x, bf16_row_block(parent, 0, q_rows), q_flat, fused.policy,
                state.execution.work, state.execution.device.stream);
    ops::linear(x, bf16_row_block(parent, q_rows, kv_rows), k_flat, fused.policy,
                state.execution.work, state.execution.device.stream);
    ops::linear(x, bf16_row_block(parent, q_rows + kv_rows, kv_rows), v_flat, fused.policy,
                state.execution.work, state.execution.device.stream);
}

inline std::int32_t append_pack_lane(const PrefillContext& state, std::int32_t row) {
    if (!state.rows.empty()) {
        return static_cast<std::int32_t>(state.rows[static_cast<std::size_t>(row)].lane);
    }
    return state.lane;
}
inline std::int32_t append_pack_lane(const DFlashAppendContext& state, std::int32_t row) {
    return state.lanes[static_cast<std::size_t>(row)];
}
inline std::int32_t append_pack_lane(const DFlashBatchContext& state, std::int32_t row) {
    return state.host_ingress.active_lanes[static_cast<std::size_t>(row)];
}

template <class Context>
void append_context_impl(Context& state, const Tensor& features, const Tensor& positions,
                         const Tensor& commit_counts, const Tensor& lanes, const Tensor& table_rows,
                         ops::KVCacheAppendPrefixExecutionEnvelope envelope) {
    {
        const auto& target         = state.execution.parameters.model.config().text;
        const auto& config         = *state.execution.parameters.model.config().draft;
        const std::int32_t width   = features.ne[1];
        const std::int32_t batch   = features.ne[2];
        const std::int32_t columns = width * batch;
        nvtx::ScopedRange append_range(nvtx::Name::DFlashContextAppend, nvtx::Category::DFlash,
                                       static_cast<std::uint64_t>(columns));
        if (width <= 0 || batch <= 0 || features.dtype != DType::BF16 ||
            features.ne[0] !=
                dimension(target.hidden_size * std::uint64_t(config.target_layer_ids.size())) ||
            features.ne[3] != 1 || positions.dtype != DType::I32 || positions.ne[0] != width ||
            positions.ne[1] != batch || commit_counts.dtype != DType::I32 ||
            commit_counts.ne[0] != batch || lanes.dtype != DType::I32 || lanes.ne[0] != batch ||
            table_rows.dtype != DType::I32 || table_rows.ne[0] != batch) {
            throw std::invalid_argument("DFlash context append inputs are invalid");
        }
        const bool replace_local_window =
            batch == 1 && width > dimension(config.sliding_window.value_or(0));
        if (replace_local_window && (envelope.min_count != static_cast<std::uint32_t>(width) ||
                                     envelope.max_count != static_cast<std::uint32_t>(width))) {
            throw std::invalid_argument(
                "DFlash oversized local append requires an exact full-prefix commit");
        }
        const int local_offset =
            replace_local_window ? width - dimension(config.sliding_window.value_or(0)) : 0;
        const int local_width =
            replace_local_window ? dimension(config.sliding_window.value_or(0)) : width;
        if (config.pack_native) {
            // The pack-native drafter owns the K/V rings and every context buffer; hand it this
            // append's tap rows and their absolute positions. An oversized prefill window keeps only
            // the tail the ring can hold, exactly like the ring write below.
            if (batch > ninfer::dflash2::PackDrafter::kMaxSequences) {
                throw std::invalid_argument("pack-native DFlash2 batch exceeds kMaxSequences");
            }
            auto* drafter = pack_drafter_instance(dflash_state(state), state.execution);
            const Tensor local_features =
                replace_local_window ? features.slice(1, local_offset, local_width) : features;
            const Tensor local_positions =
                replace_local_window ? positions.slice(0, local_offset, local_width) : positions;
            // How many rows this append actually committed per sequence: the ragged batch's
            // physical width is the round's rectangle, so invalid tail rows (zero taps, repeated
            // last position) must not reach a ring. For a uniform envelope min==max is the exact
            // count; the speculative forward's envelope is {0,k+1}, so read the per-row counts.
            std::array<std::int32_t, ninfer::dflash2::PackDrafter::kMaxSequences> committed{};
            if (envelope.min_count == envelope.max_count) {
                committed.fill(static_cast<std::int32_t>(envelope.min_count));
            } else {
                CUDA_CHECK(cudaMemcpyAsync(
                    committed.data(), commit_counts.data,
                    static_cast<std::size_t>(batch) * sizeof(std::int32_t),
                    cudaMemcpyDeviceToHost, state.execution.device.stream));
                CUDA_CHECK(cudaStreamSynchronize(state.execution.device.stream));
            }
            const bool probe = std::getenv("NINFER_DFLASH2_PACK_PROBE") != nullptr;
            const auto* feat_base = static_cast<const std::uint8_t*>(local_features.data);
            const auto* pos_base =
                static_cast<const std::int32_t*>(local_positions.data);
            const std::size_t feat_row_bytes =
                static_cast<std::size_t>(dimension(local_features.ne[0])) *
                static_cast<std::size_t>(width) * 2U;  // BF16 rows, batch is the slowest axis
            for (std::int32_t row = 0; row < batch; ++row) {
                const std::int32_t live_rows = std::min<std::int32_t>(committed[row], local_width);
                if (probe) {
                    std::fprintf(stderr,
                                 "[pack-probe] append row=%d lane=%d width=%d batch=%d replace=%d "
                                 "live=%d env=%u/%u\n",
                                 row, append_pack_lane(state, row), width, batch,
                                 replace_local_window ? 1 : 0, live_rows, envelope.min_count,
                                 envelope.max_count);
                    std::fflush(stderr);
                }
                if (std::getenv("NINFER_DFLASH2_FEATURE_HASH") != nullptr && live_rows > 0) {
                    const std::size_t feature_row_bytes =
                        static_cast<std::size_t>(dimension(local_features.ne[0])) * 2U;
                    const std::size_t hash_bytes =
                        feature_row_bytes * static_cast<std::size_t>(live_rows);
                    std::vector<std::uint8_t> host_bytes(hash_bytes);
                    CUDA_CHECK(cudaMemcpyAsync(
                        host_bytes.data(),
                        feat_base + static_cast<std::size_t>(row) * feat_row_bytes, hash_bytes,
                        cudaMemcpyDeviceToHost, state.execution.device.stream));
                    CUDA_CHECK(cudaStreamSynchronize(state.execution.device.stream));
                    std::uint64_t hash = 1469598103934665603ULL;
                    for (const std::uint8_t byte : host_bytes) {
                        hash ^= byte;
                        hash *= 1099511628211ULL;
                    }
                    std::fprintf(stderr,
                                 "[feat-hash] batch=%d lane=%d width=%d live=%d bytes=%zu hash=%016llx\n",
                                 batch, append_pack_lane(state, row), width, live_rows, hash_bytes,
                                 static_cast<unsigned long long>(hash));
                    std::fflush(stderr);
                    // Per-token feature hashes: the two arms chunk a prompt differently (single-lane
                    // stops at its capture frontiers, merged caps a row at 1024 columns), so whole
                    // append digests cannot be compared across arms. One line per token lets the two
                    // logs be aligned by absolute position instead.
                    if (const char* per_token = std::getenv("NINFER_DFLASH2_FEATURE_HASH_TOKENS")) {
                        if (per_token[0] != '0') {
                            std::vector<std::int32_t> token_positions(
                                static_cast<std::size_t>(live_rows));
                            CUDA_CHECK(cudaMemcpyAsync(
                                token_positions.data(),
                                pos_base + static_cast<std::size_t>(row) * width,
                                static_cast<std::size_t>(live_rows) * sizeof(std::int32_t),
                                cudaMemcpyDeviceToHost, state.execution.device.stream));
                            CUDA_CHECK(cudaStreamSynchronize(state.execution.device.stream));
                            for (std::int32_t t = 0; t < live_rows; ++t) {
                                std::uint64_t token_hash = 1469598103934665603ULL;
                                const std::uint8_t* token_bytes =
                                    host_bytes.data() + static_cast<std::size_t>(t) * feature_row_bytes;
                                for (std::size_t b = 0; b < feature_row_bytes; ++b) {
                                    token_hash ^= token_bytes[b];
                                    token_hash *= 1099511628211ULL;
                                }
                                std::fprintf(stderr,
                                             "[feat-tok] lane=%d pos=%d hash=%016llx\n",
                                             append_pack_lane(state, row),
                                             static_cast<int>(token_positions[static_cast<std::size_t>(t)]),
                                             static_cast<unsigned long long>(token_hash));
                            }
                            std::fflush(stderr);
                        }
                    }
                }
                if (live_rows <= 0) { continue; }
                std::string error;
                const std::int32_t pack_lane = append_pack_lane(state, row);
                if (!drafter->bind_sequence(pack_lane, state.execution.device.stream, error)) {
                    throw std::runtime_error("DFlash2 pack sequence bind failed: " + error);
                }
                if (!drafter->context(feat_base + static_cast<std::size_t>(row) * feat_row_bytes,
                                      pos_base + static_cast<std::size_t>(row) * width, live_rows,
                                      state.execution.device.stream, error)) {
                    throw std::runtime_error("DFlash2 pack context append failed: " + error);
                }
            }
            return;
        }
        const ops::KVCacheAppendPrefixExecutionEnvelope local_envelope{
            replace_local_window
                ? static_cast<std::uint32_t>(dimension(config.sliding_window.value_or(0)))
                : envelope.min_count,
            replace_local_window
                ? static_cast<std::uint32_t>(dimension(config.sliding_window.value_or(0)))
                : envelope.max_count,
        };
        Tensor local_counts = commit_counts;
        if (replace_local_window) {
            if (!state.execution.io.dflash_prefill) {
                throw std::logic_error("DFlash prefill count storage is unavailable");
            }
            local_counts = state.execution.io.dflash_prefill->local_append_count;
            ops::set_i32_scalar(local_counts, dimension(config.sliding_window.value_or(0)),
                                state.execution.device.stream);
        }

        const int projected_width = config.dflash2.has_value() ? local_width : width;        const Tensor input        = config.dflash2.has_value() && replace_local_window
                                        ? features.slice(1, local_offset, local_width)
                                        : features;
        AppendTiming timing(state.execution.device.stream);
        const auto roots          = workspace::dflash_context(state.execution.work, target, config,
                                                              projected_width * batch);
        Tensor projected          = roots.projected;
        Tensor context            = roots.normalized;
        if (std::getenv("NINFER_DRAFT_PROBE") != nullptr) {
            const auto& fp = state.execution.parameters.draft->feature_projection.weight;
            std::fprintf(stderr, "[draft] use draft=%p fp=%p n=%d k=%d qtype=%d bytes=%llu\n",
                         static_cast<const void*>(&*state.execution.parameters.draft),
                         static_cast<const void*>(&fp), fp.n, fp.k, static_cast<int>(fp.qtype),
                         static_cast<unsigned long long>(fp.payload_bytes));
            std::fflush(stderr);
        }
        project(input.view(
                    {dimension(target.hidden_size * std::uint64_t(config.target_layer_ids.size())),
                     projected_width * batch}),
                state.execution.parameters.draft->feature_projection, projected,
                state.execution.work, state.execution.device.stream);
        timing.mark(AppendTiming::kFeatureProject);
        ops::rmsnorm(projected, state.execution.parameters.draft->context_norm, config.rms_norm_eps,
                     false, context, state.execution.device.stream);
        timing.mark(AppendTiming::kContextNorm);

        const bool fused_context = dflash2_fused_context(config, target, *state.execution.parameters.draft);
        if (fused_context) {
            std::array<ops::ContextKVMaterializeLayerView, ops::kContextKVMaterializeLayers> layers;
            for (int layer = 0; layer < dimension(config.num_hidden_layers); ++layer) {
                const auto& weights = state.execution.parameters.draft->layers[layer];
                layers[layer]       = {weights.context_key.weight, weights.context_value.weight,
                                       weights.key_norm, dflash_state(state).local_layer(layer)};
            }
            const Tensor local_positions =
                replace_local_window ? positions.slice(0, local_offset, local_width) : positions;
            ops::context_kv_materialize(
                context.view({dimension(target.hidden_size), local_width, batch}), local_positions,
                local_counts, lanes, layers, {local_envelope.min_count, local_envelope.max_count},
                config.rope_theta, state.execution.work, state.execution.device.stream);
            timing.mark(AppendTiming::kContextMaterialize);
        } else {
            // The generic path serves DFlash v1 and any DFlash2 draft the fused kernel is not
            // written for. Its two projections run as a pair only on the registered [1024, k]
            // Q8 geometry; the other draft geometries (the Qwen4-35B-A3B 2-K/V-head, BF16 draft)
            // run two plain Linears per layer.
            const bool pair = [&] {
                const auto& context_key =
                    state.execution.parameters.draft->layers.front().context_key.weight;
                return !config.dflash2 && context_key.qtype == QType::Q8_G32_FP16 &&
                       dimension(config.attention.key_width()) == 1024;
            }();
            for (int layer = 0; layer < dimension(config.num_hidden_layers); ++layer) {
                auto layer_scope = state.execution.work.scope();
                const auto& weight =
                    state.execution.parameters.draft->layers.at(static_cast<std::size_t>(layer));
                const bool local_layer =
                    config.layer_types[layer] == DraftAttentionKind::SlidingAttention;
                const int layer_width   = local_layer ? local_width : width;
                const int layer_columns = layer_width * batch;
                Tensor layer_context    = local_layer && replace_local_window
                                              ? context.slice(1, local_offset, local_width)
                                              : context;
                Tensor layer_positions  = local_layer && replace_local_window
                                              ? positions.slice(0, local_offset, local_width)
                                              : positions;
                auto layer_roots = workspace::dflash_context_layer(state.execution.work, target,
                                                                   config, layer_columns);
                Tensor key_raw   = layer_roots.key_raw.view(
                    {dimension(config.attention.head_dim),
                       dimension(config.attention.num_key_value_heads), layer_columns});
                Tensor value = layer_roots.value.view(
                    {dimension(config.attention.head_dim),
                     dimension(config.attention.num_key_value_heads), layer_columns});
                Tensor key_flat =
                    key_raw.view({dimension(config.attention.key_width()), layer_columns});
                Tensor value_flat =
                    value.view({dimension(config.attention.key_width()), layer_columns});
                if (pair) {
                    ops::linear_pair(layer_context, weight.context_key.weight,
                                     weight.context_value.weight, key_flat, value_flat,
                                     state.execution.device.stream);
                } else {
                    // Two plain Linears for a draft geometry the paired Q8 kernel is not written
                    // for; the projection weights are independent LinearParameters either way.
                    project(layer_context, weight.context_key, key_flat, state.execution.work,
                            state.execution.device.stream);
                    project(layer_context, weight.context_value, value_flat, state.execution.work,
                            state.execution.device.stream);
                }
                timing.mark(AppendTiming::kLayerLinearPair);
                Tensor key = layer_roots.key.view({dimension(config.attention.head_dim),
                                                   dimension(config.attention.num_key_value_heads),
                                                   layer_columns});
                ops::rmsnorm(key_raw, weight.key_norm, config.rms_norm_eps, false, key,
                             state.execution.device.stream);
                timing.mark(AppendTiming::kKeyNorm);
                ops::rope(layer_positions.view({layer_columns}),
                          dimension(config.attention.head_dim), config.rope_theta, key,
                          state.execution.device.execution_view());
                timing.mark(AppendTiming::kRope);
                Tensor key_batch =
                    key.view({dimension(config.attention.head_dim),
                              dimension(config.attention.num_key_value_heads), layer_width, batch});
                Tensor value_batch    = value.view({dimension(config.attention.head_dim),
                                                    dimension(config.attention.num_key_value_heads),
                                                    layer_width, batch});
                Tensor position_batch = layer_positions.view({layer_width, batch});
                if (local_layer) {
                    ops::kv_cache_append_prefix(
                        key_batch, value_batch, position_batch, local_counts, lanes, local_envelope,
                        dflash_state(state).local_layer(config.compact_layer_index(layer)),
                        state.execution.device.stream);
                } else {
                    ops::kv_cache_append_prefix(
                        key_batch, value_batch, position_batch, commit_counts, table_rows, envelope,
                        dflash_state(state).full_batch_layer(config.compact_layer_index(layer)),
                        state.execution.device.stream);
                }
                timing.mark(AppendTiming::kKvAppend);
            }
        }
        timing.report("append", width, batch);
    }
}

// NINFER_DFLASH2_BLOCK_PROBE: what a block plane actually holds after the last pass captured it.
// One line per plane column - its absolute position and the first four components of kv head 0 -
// so a width dimension that was written once, or a column that carries another column's row, reads
// as a number. Off unless the caller saw the switch.
void probe_block_plane(const Tensor& plane, const Tensor& positions, int width) {
    const int head_dim = plane.ne[0];
    const int kv_heads = plane.ne[1];
    const std::int64_t column_elements = static_cast<std::int64_t>(head_dim) * kv_heads;
    std::vector<std::uint16_t> host(static_cast<std::size_t>(column_elements) * width);
    std::vector<std::int32_t> host_positions(static_cast<std::size_t>(width));
    // Probe only: the pass loop queues the plane writes on the model stream, and pageable host
    // memory is not ordered against that stream, so the readback waits for the device first.
    cudaDeviceSynchronize();
    // Probe only: pageable host memory, so the synchronous forms are the ones that are defined here.
    const cudaError_t plane_status =
        cudaMemcpy2D(host.data(), static_cast<std::size_t>(column_elements) * 2, plane.data,
                     static_cast<std::size_t>(plane.nb[2]),
                     static_cast<std::size_t>(column_elements) * 2, static_cast<std::size_t>(width),
                     cudaMemcpyDeviceToHost);
    const cudaError_t position_status =
        cudaMemcpy(host_positions.data(), positions.data, static_cast<std::size_t>(width) * sizeof(std::int32_t),
                   cudaMemcpyDeviceToHost);
    if (plane_status != cudaSuccess || position_status != cudaSuccess) {
        std::fprintf(stderr, "[blk-probe] plane readback failed: %s / %s\n",
                     cudaGetErrorName(plane_status), cudaGetErrorName(position_status));
        return;
    }
    const auto to_float = [](std::uint16_t bits) {
        const std::uint32_t wide = static_cast<std::uint32_t>(bits) << 16;
        float value;
        std::memcpy(&value, &wide, sizeof(value));
        return value;
    };
    for (int col = 0; col < width; ++col) {
        const std::uint16_t* base = host.data() + col * column_elements;
        std::fprintf(stderr, "[blk-probe] plane col=%d pos=%d k=[%.5f %.5f %.5f %.5f]\n", col,
                     host_positions[static_cast<std::size_t>(col)], to_float(base[0]),
                     to_float(base[1]), to_float(base[2]), to_float(base[3]));
    }
    std::fflush(stderr);
}

// NINFER_DFLASH2_ROPE_PROBE: what the block hands RoPE and what comes back, column by column. The
// block's whole per-column difference rests on `positions`, so its shape and values are printed
// before the call and the rotated q/k after it: a positions tensor with one value per request (or a
// whole block sharing pos0) would leave every column's RoPE identical, which is indistinguishable
// from a head problem once only the proposals are read.
void probe_rope_columns(const Tensor& positions, const Tensor& query, const Tensor& key, int width,
                        int batch, int layer) {
    const auto bits_to_float = [](std::uint16_t bits) {
        const std::uint32_t wide = static_cast<std::uint32_t>(bits) << 16;
        float value;
        std::memcpy(&value, &wide, sizeof(value));
        return value;
    };
    std::vector<std::int32_t> host_positions(static_cast<std::size_t>(positions.ne[0]) *
                                             static_cast<std::size_t>(positions.ne[1]));
    cudaDeviceSynchronize();
    if (cudaMemcpy(host_positions.data(), positions.data,
                   host_positions.size() * sizeof(std::int32_t), cudaMemcpyDeviceToHost) !=
        cudaSuccess) {
        std::fprintf(stderr, "[rope-probe] positions readback failed\n");
        return;
    }
    std::fprintf(stderr, "[rope-probe] layer=%d positions shape=[%d,%d,%d,%d] nb=[%lld,%lld] vals=[",
                 layer, positions.ne[0], positions.ne[1], positions.ne[2], positions.ne[3],
                 static_cast<long long>(positions.nb[0]), static_cast<long long>(positions.nb[1]));
    for (int col = 0; col < positions.ne[0]; ++col) {
        std::fprintf(stderr, "%s%d", col == 0 ? "" : ",", host_positions[static_cast<std::size_t>(col)]);
    }
    std::fprintf(stderr, "]\n");

    const auto print_columns = [&](const char* name, const Tensor& tensor) {
        const std::int64_t column_elements = tensor.nb[2] / static_cast<std::int64_t>(sizeof(std::uint16_t));
        std::vector<std::uint16_t> host(static_cast<std::size_t>(column_elements) * width);
        if (cudaMemcpy(host.data(), tensor.data, host.size() * sizeof(std::uint16_t),
                       cudaMemcpyDeviceToHost) != cudaSuccess) {
            std::fprintf(stderr, "[rope-probe] %s readback failed\n", name);
            return;
        }
        for (int col = 0; col < width; ++col) {
            const std::uint16_t* base = host.data() + col * column_elements;
            double sum = 0.0;
            for (std::int64_t i = 0; i < column_elements; ++i) {
                const double v = bits_to_float(base[i]);
                sum += v * v;
            }
            std::fprintf(stderr,
                         "[rope-probe] layer=%d %s col=%d rms=%.5f first=[%.5f %.5f %.5f %.5f]\n", layer,
                         name, col, std::sqrt(sum / static_cast<double>(column_elements)),
                         bits_to_float(base[0]), bits_to_float(base[1]), bits_to_float(base[2]),
                         bits_to_float(base[3]));
        }
    };
    print_columns("q", query);
    print_columns("k", key);
    std::fflush(stderr);
}

// NINFER_DFLASH2_CONV_PROBE: the two-tap dynamic convolution, in and out, column by column. The
// Op's contract is (base[h,0,s] + d[0,s])*n[h,i] + I(i>0)*(base[h,1,s] + d[1,s])*n[h,i-1], so the
// printed pair answers which tap each column actually consumes: column 0 can only consume its own,
// column 1 the anchor's, and every later column the masked row before it.
void probe_conv_taps(const Tensor& residual, const Tensor& prepared, const Tensor& base_kernel,
                     int projection_rows, int projection_columns, int width, int layer) {
    const auto bits_to_float = [](std::uint16_t bits) {
        const std::uint32_t wide = static_cast<std::uint32_t>(bits) << 16;
        float value;
        std::memcpy(&value, &wide, sizeof(value));
        return value;
    };
    const auto print_columns = [&](const char* name, const Tensor& tensor) {
        const std::int64_t column_elements =
            tensor.nb[1] / static_cast<std::int64_t>(sizeof(std::uint16_t));
        std::vector<std::uint16_t> host(static_cast<std::size_t>(column_elements) * width);
        if (cudaMemcpy(host.data(), tensor.data, host.size() * sizeof(std::uint16_t),
                       cudaMemcpyDeviceToHost) != cudaSuccess) {
            std::fprintf(stderr, "[conv-probe] %s readback failed\n", name);
            return;
        }
        for (int col = 0; col < width; ++col) {
            const std::uint16_t* base = host.data() + col * column_elements;
            double sum                = 0.0;
            for (std::int64_t i = 0; i < column_elements; ++i) {
                const double v = bits_to_float(base[i]);
                sum += v * v;
            }
            std::fprintf(stderr,
                         "[conv-probe] layer=%d %s col=%d rms=%.5f first=[%.5f %.5f %.5f %.5f]\n",
                         layer, name, col, std::sqrt(sum / static_cast<double>(column_elements)),
                         bits_to_float(base[0]), bits_to_float(base[1]), bits_to_float(base[2]),
                         bits_to_float(base[3]));
        }
    };
    std::vector<std::uint16_t> host_base(static_cast<std::size_t>(base_kernel.numel()));
    cudaDeviceSynchronize();
    if (cudaMemcpy(host_base.data(), base_kernel.data, host_base.size() * sizeof(std::uint16_t),
                   cudaMemcpyDeviceToHost) != cudaSuccess) {
        std::fprintf(stderr, "[conv-probe] base kernel readback failed\n");
        return;
    }
    std::fprintf(stderr,
                 "[conv-probe] layer=%d base_kernel shape=[%d,%d,%d] proj=[%d,%d] "
                 "h0 tap0/1 side0=[%.5f %.5f] side1=[%.5f %.5f]\n",
                 layer, base_kernel.ne[0], base_kernel.ne[1], base_kernel.ne[2], projection_rows,
                 projection_columns, bits_to_float(host_base[0]), bits_to_float(host_base[1]),
                 bits_to_float(host_base[2]), bits_to_float(host_base[3]));
    print_columns("in", residual);
    print_columns("out", prepared);
    std::fflush(stderr);
}

void prepare_dynamic_branch(ExecutionCore& execution, const Tensor& residual, const Tensor& norm,
                            float eps, const DynamicConvParameters& weights,
                            workspace::DFlash2BranchRoots& branch) {
    auto scope      = execution.work.scope();
    const int width = residual.ne[1], batch = residual.ne[2];
    WorkspaceArena scratch(execution.work.alloc_bytes(
        ops::rmsnorm_dynamic_grouped_conv_prepare_workspace_capacity_bytes(
            residual.ne[0], width, width, batch, batch)));
    ops::rmsnorm_dynamic_grouped_conv_prepare(
        residual, norm, eps, weights.base_kernel, weights.kernel_projection.weight, branch.prepared,
        branch.finish_delta, scratch, execution.device.stream);
}

void finish_dynamic_branch(ExecutionCore& execution, const Tensor& input,
                           const LinearParameters& projection, const DynamicConvParameters& weights,
                           const Tensor& finish_delta, Tensor& residual) {
    auto scope      = execution.work.scope();
    const int width = input.ne[1], batch = input.ne[2];
    WorkspaceArena scratch(
        execution.work.alloc_bytes(ops::linear_dynamic_grouped_conv_add_workspace_capacity_bytes(
            residual.ne[0], input.ne[0], width, width, batch, batch)));
    ops::linear_dynamic_grouped_conv_add(input, projection.weight, weights.base_kernel,
                                         finish_delta, residual, scratch, execution.device.stream);
}

void propose_dflash2_batch(DFlashBatchContext& state, text_arch::DFlashDecodeState& frame, int batch,
                           int k, DFlashEnvelopes envelopes) {
    if (state.execution.parameters.model.config().draft->dflash2) {
        const auto& target = state.execution.parameters.model.config().text;
        const auto& config = *state.execution.parameters.model.config().draft;
        if (config.rms_norm_eps != 1e-6F) {
            throw std::invalid_argument(
                "DFlash2: fused norm/RoPE requires epsilon=1e-6");
        }

        const int width                = k + 1;
        const int columns              = width * batch;
        const int mask_columns         = k * batch;
        auto& work                     = state.execution.work;
        const cudaStream_t stream      = state.execution.device.stream;
        const DraftParameters& weights = *state.execution.parameters.draft;
        Tensor anchors                 = frame.anchors.slice(0, 0, batch);
        Tensor frontiers               = frame.execution_frontiers.slice(0, 0, batch);
        Tensor valid_columns           = frame.proposal_valid_columns.slice(0, 0, batch);
        Tensor state_slots             = frame.state_destination_slots.slice(0, 0, batch);
        Tensor ids                     = frame.proposal_ids.slice(1, 0, batch);
        Tensor positions               = frame.proposal_positions.slice(1, 0, batch);
        work.reset();
        ops::prepare_masked_block(anchors, frontiers, valid_columns,
                                  dimension(config.mask_token_id), ids, positions, stream);
        Tensor residual = work.alloc(DType::BF16, {dimension(target.hidden_size), width, batch});
        Tensor flat_residual = residual.view({dimension(target.hidden_size), columns});
        // NINFER_DFLASH2_BLOCK_PASSES > 1 only: per-layer K/V planes so a later pass can read the
        // rows an earlier one fixed. The reference block reads the ring alone, so the default path
        // allocates nothing here; see the register entry for why the replay is kept at all.
        const std::int32_t stack_runs = [&] {
            if (std::getenv("NINFER_DFLASH2_BLOCK_LEGACY") != nullptr) { return 1; }
            if (const char* widened = std::getenv("NINFER_DFLASH2_BLOCK_PASSES")) {
                return std::clamp(std::atoi(widened), 1, width);
            }
            return 1;
        }();
        const bool stage_planes = stack_runs > 1;
        std::vector<Tensor> block_keys;
        std::vector<Tensor> block_values;
        if (stage_planes) {
            block_keys.reserve(weights.layers.size());
            block_values.reserve(weights.layers.size());
            for (std::size_t layer_index = 0; layer_index < weights.layers.size(); ++layer_index) {
                block_keys.push_back(work.alloc(DType::BF16,
                                                {dimension(config.attention.head_dim),
                                                 dimension(config.attention.num_key_value_heads),
                                                 width, batch}));
                block_values.push_back(work.alloc(DType::BF16,
                                                  {dimension(config.attention.head_dim),
                                                   dimension(config.attention.num_key_value_heads),
                                                   width, batch}));
            }
        }

        // NINFER_DFLASH2_BLOCK_LEGACY drops the bound, which is what this tree did before it
        // existed; kept only so the A/B can name both sides from one binary.
        const bool causal = std::getenv("NINFER_DFLASH2_BLOCK_LEGACY") == nullptr;
        const auto run_stack = [&](std::int32_t live_block_rows) {
            ops::embedding(ids.view({columns}), state.execution.parameters.text.token_embedding,
                           flat_residual, stream);
            for (std::size_t layer_index = 0; layer_index < weights.layers.size(); ++layer_index) {
                const auto& layer = weights.layers[layer_index];
                nvtx::ScopedRange layer_range(nvtx::Name::DFlashLayer, nvtx::Category::DFlash,
                                              layer_index);
                {
                    auto scope  = work.scope();
                    auto branch = workspace::dflash2_branch(work, target, config, width, batch);
                    prepare_dynamic_branch(state.execution, residual, layer.input_norm,
                                           config.rms_norm_eps, *layer.attention_conv, branch);
                    {
                        static const bool conv_probe =
                            std::getenv("NINFER_DFLASH2_ROW_PROBE") != nullptr;
                        if (conv_probe && layer_index == 0) {
                            verify_column_probe("dconv-prepared", branch.prepared,
                                                dimension(target.hidden_size),
                                                static_cast<std::int32_t>(branch.prepared.nb[1]),
                                                width, 0, state.execution.device.stream);
                        }
                    }
                    if (std::getenv("NINFER_DFLASH2_CONV_PROBE") != nullptr && layer_index == 0) {
                        probe_conv_taps(residual, branch.prepared, layer.attention_conv->base_kernel,
                                        layer.attention_conv->kernel_projection.weight.n,
                                        layer.attention_conv->kernel_projection.weight.k, width,
                                        static_cast<int>(layer_index));
                    }
                    Tensor query = work.alloc(
                        DType::BF16, {dimension(config.attention.head_dim),
                                      dimension(config.attention.num_attention_heads), width, batch});
                    Tensor key = work.alloc(
                        DType::BF16, {dimension(config.attention.head_dim),
                                      dimension(config.attention.num_key_value_heads), width, batch});
                    Tensor value = work.alloc(
                        DType::BF16, {dimension(config.attention.head_dim),
                                      dimension(config.attention.num_key_value_heads), width, batch});
                    project_draft_qkv(state, branch.prepared, layer, query, key, value, columns);
                    ops::rmsnorm_rope(positions, layer.query_norm, layer.key_norm, query, key,
                                      config.rope_theta, stream);
                    if (std::getenv("NINFER_DFLASH2_ROPE_PROBE") != nullptr && layer_index == 0) {
                        probe_rope_columns(positions, query, key, width, batch,
                                           static_cast<int>(layer_index));
                    }
                    Tensor attention = work.alloc(
                        DType::BF16, {dimension(config.attention.head_dim),
                                      dimension(config.attention.num_attention_heads), width, batch});
                    ops::sliding_window_attention(
                        query, key, value, positions, valid_columns, state_slots,
                        {dimension(config.attention.head_dim),
                         dimension(config.attention.num_attention_heads),
                         dimension(config.attention.num_key_value_heads)},
                        dimension(config.sliding_window.value_or(0)),
                        static_cast<float>(1.0 / std::sqrt(double(config.attention.head_dim))),
                        state.dflash.local_layer(static_cast<std::uint32_t>(layer_index)),
                        envelopes.local, work, attention, stream,
                        // DFlash2 only: the block's rows are [anchor, mask, mask, ...], and the
                        // reference block reads the committed ring alone - no block row sees the
                        // anchor or its siblings. The planes below exist only for the diagnostic
                        // replay (NINFER_DFLASH2_BLOCK_PASSES > 1); the v1 path keeps the default.
                        /*block_causal=*/causal,
                        live_block_rows > 0 ? &block_keys[layer_index] : nullptr,
                        live_block_rows > 0 ? &block_values[layer_index] : nullptr,
                        live_block_rows);
                    finish_dynamic_branch(
                        state.execution,
                        attention.view({dimension(config.attention.query_width()), width, batch}),
                        layer.output, *layer.attention_conv, branch.finish_delta, residual);
                    if (stage_planes) {
                        // V10-12: every plain cudaMemcpyAsync in this file names its direction here.
                        // The blocking cudaMemcpy/cudaMemcpy2D probe reads further down branch on the
                        // result and stay as they are (no stream, different call).
                        core::copy_bytes(block_keys[layer_index].data, key.data, key.bytes(),
                                         core::TransferDirection::DeviceToDevice, stream);
                        core::copy_bytes(block_values[layer_index].data, value.data, value.bytes(),
                                         core::TransferDirection::DeviceToDevice, stream);
                    }
                }
                {
                    auto scope  = work.scope();
                    auto branch = workspace::dflash2_branch(work, target, config, width, batch);
                    prepare_dynamic_branch(state.execution, residual, layer.post_attention_norm,
                                           config.rms_norm_eps, *layer.mlp_conv, branch);
                    Tensor intermediate =
                        work.alloc(DType::BF16, {dimension(config.intermediate_size), width, batch});
                    Tensor intermediate_flat =
                        intermediate.view({dimension(config.intermediate_size), columns});
                    project_swiglu(branch.prepared.view({dimension(target.hidden_size), columns}),
                                   layer.mlp.gate_up, intermediate_flat, work, stream);
                    finish_dynamic_branch(state.execution, intermediate, layer.mlp.down,
                                          *layer.mlp_conv, branch.finish_delta, residual);
                }
            }
        };
        // Two passes: the first replays the block with committed context alone in view and leaves
        // its rows in the planes; the second admits them causally, so column j sees columns 0..j-1
        // as the values the pass before computed for them.
        for (std::int32_t pass = 0; pass < stack_runs; ++pass) { run_stack(pass); }
        if (std::getenv("NINFER_DFLASH2_BLOCK_PROBE") != nullptr && !block_keys.empty()) {
            probe_block_plane(block_keys.front(), positions, width);
        }
        Tensor hidden = work.alloc(DType::BF16, {dimension(target.hidden_size), mask_columns});
        ops::rmsnorm_pack_tail(residual, weights.final_norm, hidden, stream);
        // NINFER_DFLASH2_ROW_PROBE: what each masked row hands the head, per column. A head that is
        // only valid for the first row would show one column with an ordinary magnitude and the
        // rest collapsing, which is the same signature an input-side error would have.
        {
            static const bool row_probe = std::getenv("NINFER_DFLASH2_ROW_PROBE") != nullptr;
            if (row_probe) {
                static const bool told = [&] {
                    std::fprintf(stderr,
                                 "[row-probe] mask_token_id=%d selector_top_k=%d selector_rank=%d "
                                 "rows=%d\n",
                                 dimension(config.mask_token_id),
                                 dimension(config.dflash2->selector_top_k),
                                 dimension(config.dflash2->selector_rank), int(mask_columns));
                    std::fflush(stderr);
                    return true;
                }();
                (void)told;
                // Which ring each layer addresses: the append path compacts the layer index by
                // kind, this attention call does not, so a draft with mixed layer kinds would have
                // the two disagree. Print both for every layer once.
                static const bool told_layers = [&] {
                    std::fprintf(stderr, "[row-probe] layers=%zu ring_map=",
                                 size_t(dimension(config.num_hidden_layers)));
                    for (std::int32_t l = 0; l < dimension(config.num_hidden_layers); ++l) {
                        std::fprintf(stderr, "%d:%u-", l,
                                     config.compact_layer_index(static_cast<std::uint32_t>(l)));
                    }
                    std::fputc('\n', stderr);
                    std::fflush(stderr);
                    return true;
                }();
                (void)told_layers;
                verify_column_probe("draft-head-in", hidden, dimension(target.hidden_size),
                                    static_cast<std::int32_t>(hidden.nb[1]), mask_columns, 0, stream);
            }
        }
        // The head, and the selector walk that turns its top-k into one token per column. Each run
        // owns its own scratch so the block can be replayed after the walk without the two peaks
        // overlapping in the arena.
        const auto run_head = [&] {
            auto scope        = work.scope();
            Tensor candidates = frame.candidate_ids.slice(2, 0, batch);
            Tensor ids_flat =
                candidates.view({dimension(config.dflash2->selector_top_k), mask_columns});
            Tensor scores =
                work.alloc(DType::FP32, {dimension(config.dflash2->selector_top_k), mask_columns});
            if (state.execution.proposal_head == ProposalHead::Full) {
                const auto& full_head = state.execution.parameters.draft->output_head;
                const LinearParameters* tier0_head = nullptr;
                std::int32_t tier0_rows             = 0;
                if (state.dflash_tier0_active) {
                    const auto requested_rows =
                        static_cast<std::int32_t>(execution::mtp_tier0_vocab_rows());
                    if (requested_rows > 0 && requested_rows < full_head.weight.n) {
                        int built_rows = 0;
                        tier0_head = execution::tier0_vocab_prefix_head(
                            full_head, requested_rows, stream, &built_rows);
                        if (tier0_head != nullptr) { tier0_rows = built_rows; }
                    }
                }
                if (tier0_head != nullptr) {
                    Tensor logits = work.alloc(DType::BF16, {tier0_rows, mask_columns});
                    project(hidden, *tier0_head, logits, work, stream);
                    Tensor log_normalizer = work.alloc(DType::FP32, {mask_columns});
                    // The selector's edge is a constant shift away from the raw head score when
                    // the unary term is this column's log-softmax, so the softmax (or argmax) over
                    // the selected candidates is invariant to that shift. The candidate ids/order,
                    // however, come from the BF16 prefix projection and can differ from the full
                    // head's FP32 fused top-k; a smaller tier-0 therefore changes DFlash2's draft
                    // trajectory, which this backend already does not guarantee bit-identical to
                    // no-spec (see docs/maintainer/dflash.md).
                    ops::logits_topk(logits, tier0_rows,
                                     dimension(config.dflash2->selector_top_k), ids_flat, scores,
                                     log_normalizer, stream);
                } else {
                    ops::linear_topk(
                        hidden, full_head.weight,
                        dimension(state.execution.parameters.model.resources().public_token_count),
                        ids_flat, scores, work, stream);
                }
            } else {
                const auto& head = *state.execution.parameters.proposal;
                if (head.token_ids) {
                    ops::linear_topk(hidden, head.head.weight, *head.token_ids, ids_flat, scores,
                                     work, stream);
                } else {
                    ops::linear_topk(
                        hidden, head.head.weight,
                        dimension(state.execution.parameters.model.resources().public_token_count),
                        ids_flat, scores, work, stream);
                }
            }
            Tensor projected =
                work.alloc(DType::BF16, {dimension(config.dflash2->selector_rank), mask_columns});
            project(hidden, weights.selector->hidden_projection, projected, work, stream);
            Tensor drafts     = frame.draft_tokens.slice(1, 0, batch);
            Tensor proposal_q = frame.proposal_q.slice(2, 0, batch);
            ops::candidate_selector_path(
                candidates, scores.view({dimension(config.dflash2->selector_top_k), k, batch}),
                projected.view({dimension(config.dflash2->selector_rank), k, batch}), anchors,
                weights.selector->predecessor_codebook, weights.selector->successor_codebook,
                frontiers, frame.sampling, drafts, proposal_q, work, stream);
            // NINFER_DRAFT_CONF / --draft-conf: the first column whose pick is below the floor ends
            // the verified prefix, so the target never spends a column on a suffix the draft itself
            // does not believe. This score tensor is the head's own top sixteen - the one place a
            // per-column confidence exists here - and zero (the shipped default) runs nothing.
            if (state.execution.draft_conf > 0.0F) {
                Tensor extents = frame.proposal_extents.slice(0, 0, batch);
                ops::speculative_draft_conf_extent(
                    scores.view({dimension(config.dflash2->selector_top_k), k, batch}), extents,
                    static_cast<std::int32_t>(k), state.execution.draft_conf, stream);
            }
            // NINFER_DFLASH2_HEAD_AB=<path>: the same draft hidden row (column 0) through the target's
            // own LM head as well, so "the two heads disagree on one hidden" and "the draft hidden
            // ranks badly whatever head reads it" stop looking alike. One line per round:
            // step, q8 argmax, q5 argmax, top-16 intersection, q8 unary of its own top-1.
            if (const char* ab = std::getenv("NINFER_DFLASH2_HEAD_AB")) {
                static std::FILE* file = std::fopen(ab, "wb");
                if (file != nullptr) {
                    static std::atomic<std::uint64_t> head_steps{0};
                    const std::uint64_t step   = head_steps.fetch_add(1);
                    const auto vocab_rows      = dimension(
                        state.execution.parameters.model.resources().public_token_count);
                    Tensor column = hidden.slice(1, 0, 1);
                    Tensor ab_ids =
                        work.alloc(DType::I32, {dimension(config.dflash2->selector_top_k), 1});
                    Tensor ab_scores =
                        work.alloc(DType::FP32, {dimension(config.dflash2->selector_top_k), 1});
                    ops::linear_topk(column, state.execution.parameters.text.output_head.weight,
                                     vocab_rows, ab_ids, ab_scores, work, stream);
                    std::vector<std::int32_t> q5(16), q8(16);
                    std::vector<float> q5_scores(16);
                    core::copy_bytes(q8.data(), candidates.slice(1, 0, 1).data,
                                     q8.size() * sizeof(std::int32_t),
                                     core::TransferDirection::DeviceToHost, stream);
                    core::copy_bytes(q5.data(), ab_ids.data, q5.size() * sizeof(std::int32_t),
                                     core::TransferDirection::DeviceToHost, stream);
                    core::copy_bytes(q5_scores.data(), ab_scores.data,
                                     q5_scores.size() * sizeof(float),
                                     core::TransferDirection::DeviceToHost, stream);
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    int overlap = 0;
                    for (std::int32_t id : q8) {
                        overlap += std::find(q5.begin(), q5.end(), id) != q5.end() ? 1 : 0;
                    }
                    std::fprintf(file, "%llu,%d,%d,%d,%.6f\n",
                                 static_cast<unsigned long long>(step), q8.front(), q5.front(),
                                 overlap, double(q5_scores.front()));
                    std::fflush(file);
                }
            }
        };
        run_head();
        work.reset();
    }
}

// The pack-native DFlash2 proposal: the upstream drafter's context/block mathematics on the pack's
// own weights, driven from the engine's masked-block inputs. The head's top-16 and the accept
// distribution stay ours (the artifact's own Q5 target head and the one-hot proposal entry), which is
// the same split the reference uses: the pack owns the drafter, the target owns the head.
void propose_dflash2_pack_one(DFlashBatchContext& state, text_arch::DFlashDecodeState& frame,
                              int k, bool tree16_proposal_allowed, int tree16_row,
                              int tree16_batch) {
    const auto& target = state.execution.parameters.model.config().text;
    const auto& config = *state.execution.parameters.model.config().draft;
    constexpr int batch = 1;
    const cudaStream_t stream = state.execution.device.stream;
    auto& work                = state.execution.work;
    auto* drafter             = pack_drafter_instance(dflash_state(state), state.execution);
    const auto& geometry      = drafter->geometry();
    const std::int32_t hidden = dimension(target.hidden_size);
    const std::int32_t mask_columns = k * batch;
    // A requested window past the pack's trained seven mask rows runs the true sixteen-row block
    // (anchor + fifteen masks): the causal own-key mask makes rows 0..7 independent of rows 8..15,
    // so a window of at most seven drafts keeps the trained eight-row path (bit-identical), while
    // wider windows get real proposals from the extra rows. NINFER_DFLASH2_BLOCK16=1 forces the wide
    // block for A/B; the structural filler path survives only if a window ever exceeds the block.
    const bool force_block16 = [] {
        const char* value = std::getenv("NINFER_DFLASH2_BLOCK16");
        return value != nullptr && value[0] != '0';
    }();
    const bool wide_block = force_block16 || k > geometry.block - 1;
    const std::int32_t block_rows =
        wide_block ? ninfer::dflash2::PackDrafter::kBlockRowsMax : geometry.block;
    const std::int32_t real_columns = std::min<std::int32_t>(mask_columns, block_rows - 1);
    const std::int32_t top_k      = dimension(config.dflash2->selector_top_k);
    const std::int32_t mask_token = dimension(config.mask_token_id);
    const std::int32_t vocab_rows =
        dimension(state.execution.parameters.model.resources().public_token_count);
    Tensor anchors   = frame.anchors.slice(0, 0, batch);
    Tensor frontiers = frame.execution_frontiers.slice(0, 0, batch);
    const bool pack_probe = std::getenv("NINFER_DFLASH2_PACK_PROBE") != nullptr;
    if (pack_probe) {
        std::fprintf(stderr,
                     "[pack-probe] propose k=%d batch=%d top_k=%d mask_cols=%d real=%d block=%d\n",
                     k, batch, top_k, mask_columns, real_columns, block_rows);
        std::fflush(stderr);
    }
    work.reset();
    // The block's ids (anchor, then masks) and their target embeddings; the drafter consumes the
    // embedded rows exactly as the reference's block input.
    Tensor ids = work.alloc(DType::I32, {block_rows});
    drafter->block_ids(static_cast<const std::int32_t*>(anchors.data), mask_token,
                       static_cast<std::int32_t*>(ids.data), block_rows, stream);
    Tensor embedded = work.alloc(DType::BF16, {hidden, block_rows});
    ops::embedding(ids, state.execution.parameters.text.token_embedding, embedded, stream);
    std::string error;
    pack_subphase_timing().mark(PackSubphaseTiming::kBlockStart, stream);
    if (!drafter->block(static_cast<const std::int32_t*>(anchors.data),
                        static_cast<const std::int32_t*>(frontiers.data), mask_token,
                        embedded.data, block_rows, stream, error)) {
        throw std::runtime_error("DFlash2 pack block failed: " + error);
    }
    pack_subphase_timing().mark(PackSubphaseTiming::kBlockDone, stream);
    if (pack_probe) { std::fprintf(stderr, "[pack-probe] block ok\n"); std::fflush(stderr); }
    // The head and the selector walk: the drafter's final-normed mask rows in our layout, then the
    // artifact's Q5 head, on the block's real rectangle only. The default head is our A16
    // linear_topk; NINFER_DFLASH2_PACK_HEAD=linear instead runs the engine's plain Q5 Linear into
    // full logits and the vendored reference `df2_topk` (the reference's head/top-k shape), so the
    // two head paths can be A/B'd on one artifact.
    Tensor head_input = work.alloc(DType::BF16, {hidden, real_columns});
    drafter->normed_to_head_input(head_input.data, real_columns, stream);
    const char* head_mode = std::getenv("NINFER_DFLASH2_PACK_HEAD");
    const bool linear_head = head_mode != nullptr && std::strcmp(head_mode, "linear") == 0;
    if (linear_head && real_columns > 8) {
        throw std::invalid_argument(
            "NINFER_DFLASH2_PACK_HEAD=linear supports at most eight draft columns (the reference "
            "head A/B arm); unset it for wide 16-row windows");
    }
    // The controller's tier-0 vocabulary policy also covers the pack's Q5 target head. The prefix
    // is shared with MTP, and the reference top-k path already accepts the wide block's real rows.
    // Explicit NINFER_DFLASH2_PACK_HEAD=linear stays an uncached full-head A/B arm.
    const LinearParameters* tier0_head = nullptr;
    std::int32_t tier0_rows = 0;
    if (!linear_head && state.dflash_tier0_active) {
        const auto& full_head = state.execution.parameters.text.output_head;
        const auto requested_rows = static_cast<std::int32_t>(execution::mtp_tier0_vocab_rows());
        if (requested_rows > 0 && requested_rows < full_head.weight.n) {
            int built_rows = 0;
            tier0_head = execution::tier0_vocab_prefix_head(full_head, requested_rows, stream,
                                                            &built_rows);
            if (tier0_head != nullptr) { tier0_rows = built_rows; }
        }
    }
    Tensor candidate_real;
    Tensor score_real;
    // T16 task-78: optional excluded-tail log partition for the calibrated selector
    // (NINFER_DF2_TREE16_SINK=1, default off). Only the A16 linear_topk path produces it; the
    // reference/tier0 materialised-logits arm keeps the historical p_in_top=1.0 behavior.
    Tensor tree16_log_z_tail;
    const float* tree16_log_z_tail_ptr = nullptr;
    const bool tree16_tail_sink =
        tree16_proposal_allowed && ninfer::dflash2::tree16_tail_sink_env_enabled() &&
        real_columns >= 1 && real_columns <= ninfer::dflash2::PackDrafter::kTree16MaxRows;
    Tensor q_real = work.alloc(DType::FP32, {top_k, real_columns});
    Tensor drafts_all = frame.draft_tokens.slice(1, 0, batch).view({mask_columns});
    pack_subphase_timing().mark(PackSubphaseTiming::kHeadStart, stream);
    if (!linear_head && tier0_head == nullptr) {
        candidate_real = work.alloc(DType::I32, {top_k, real_columns});
        score_real     = work.alloc(DType::FP32, {top_k, real_columns});
        Tensor* tree16_log_z_tail_out = nullptr;
        if (tree16_tail_sink) {
            tree16_log_z_tail = work.alloc(DType::FP32, {real_columns});
            tree16_log_z_tail_ptr = static_cast<const float*>(tree16_log_z_tail.data);
            tree16_log_z_tail_out = &tree16_log_z_tail;
        }
        ops::linear_topk(head_input, state.execution.parameters.text.output_head.weight, vocab_rows,
                         candidate_real, score_real, work, stream, tree16_log_z_tail_out);
        pack_subphase_timing().mark(PackSubphaseTiming::kHeadDone, stream);
        dump_pack_head_if_requested(head_input.data, candidate_real.data, score_real.data, hidden,
                                    real_columns, top_k, stream);
        if (pack_probe) { std::fprintf(stderr, "[pack-probe] topk(a16) ok\n"); std::fflush(stderr); }
        if (!drafter->select(static_cast<const float*>(score_real.data),
                             static_cast<const std::int32_t*>(candidate_real.data), real_columns,
                             static_cast<const std::int32_t*>(anchors.data),
                             static_cast<std::int32_t*>(drafts_all.data),
                             static_cast<float*>(q_real.data), stream, error)) {
            throw std::runtime_error("DFlash2 pack selector failed: " + error);
        }
    } else {
        // The reference's head/top-k shape: full logits (the engine's Q5 Linear, whose output must
        // carry every head row), compacted to the reference's FP32 row-major [rows][public] domain,
        // then the vendored reference `df2_topk`. Its top-k outputs are [rows][16], the same linear
        // order our candidate/proposal tensors use.
        const bool use_tier0 = tier0_head != nullptr;
        const std::int32_t head_rows =
            use_tier0 ? tier0_rows : state.execution.parameters.text.output_head.weight.n;
        const std::int32_t public_rows = use_tier0 ? tier0_rows : vocab_rows;
        const LinearParameters& head =
            use_tier0 ? *tier0_head : state.execution.parameters.text.output_head;
        Tensor logits = work.alloc(DType::BF16, {head_rows, real_columns});
        project(head_input, head, logits, work, stream);
        Tensor logits32 = work.alloc(
            DType::FP32, {static_cast<std::int32_t>(real_columns) * public_rows});
        drafter->head_logits_compact(logits.data, real_columns, head_rows, public_rows,
                                     static_cast<float*>(logits32.data), stream);
        candidate_real = work.alloc(DType::I32, {top_k * real_columns});
        score_real     = work.alloc(DType::FP32, {top_k * real_columns});
        if (!drafter->topk_from_logits(static_cast<const float*>(logits32.data), real_columns,
                                       public_rows, static_cast<std::int32_t*>(candidate_real.data),
                                       static_cast<float*>(score_real.data), stream, error)) {
           throw std::runtime_error("DFlash2 pack reference head failed: " + error);
        }
        pack_subphase_timing().mark(PackSubphaseTiming::kHeadDone, stream);
        if (pack_probe) { std::fprintf(stderr, "[pack-probe] topk(ref) ok\n"); std::fflush(stderr); }
        if (!drafter->select(static_cast<const float*>(score_real.data),
                             static_cast<const std::int32_t*>(candidate_real.data), real_columns,
                             static_cast<const std::int32_t*>(anchors.data),
                             static_cast<std::int32_t*>(drafts_all.data),
                             static_cast<float*>(q_real.data), stream, error,
                             /*row_major_inputs=*/true)) {
            throw std::runtime_error("DFlash2 pack selector failed: " + error);
        }
    }
    pack_subphase_timing().mark(PackSubphaseTiming::kSelectDone, stream);
    // ---- Tree-16 T16-B: calibrated Tree-16 plan acquisition (round 10 default OFF, explicit truthy on) -
    // NINFER_DF2_TREE16_CAL (upstream alias STRATA_DF2_TREE16_CAL) runs the ported calibrated
    // selector on the same top-16 rows / candidate ids as the chain walk and publishes its plan on
    // the drafter (tree16_plan()). Round 10 default is OFF (unset/empty keeps the chain); an
    // explicit truthy value enables it; explicit falsy or repeatable mode disables it. The verify/accept tree path is selected
    // per round by tree16_round_readiness; when the gate is inactive the round stays on the chain
    // rectangle and is bit-identical to the chain path. The selector's row contract is k in
    // [1, 14]; wider windows stay on the chain path.
    // NINFER_DF2_TREE16_PROBE=1 prints one line per round from a host readback of the plan (it
    // synchronizes the stream; diagnostics only).
    if (tree16_proposal_allowed && real_columns >= 1 &&
        real_columns <= ninfer::dflash2::PackDrafter::kTree16MaxRows) {
        static const bool tree16_probe = [] {
            const char* value = std::getenv("NINFER_DF2_TREE16_PROBE");
            return value != nullptr && value[0] != '\0' && value[0] != '0';
        }();
        const bool tree16_row_major = linear_head || tier0_head != nullptr;
        const int tree16_selector_nodes =
            std::min(static_cast<int>(ninfer::dflash2::PackDrafter::kTree16MaxNodes),
                     static_cast<int>(real_columns) + 1);
        if (!drafter->select_tree16(
                static_cast<const float*>(score_real.data),
                static_cast<const std::int32_t*>(candidate_real.data), real_columns,
                static_cast<const std::int32_t*>(anchors.data), tree16_selector_nodes, stream, error,
                tree16_row_major, strata::spec::Df2Tree16CalParams{}, tree16_log_z_tail_ptr)) {
            // T16 task-67: a failed selector must not leave this lane's previous round frame
            // readable (`vf_columns_` from an earlier round); Finish would otherwise treat the
            // stale frame as current. Invalidate so the round stays on the chain verifier.
            drafter->invalidate_tree16_frame();
            static std::atomic<bool> tree16_warned{false};
            if (!tree16_warned.exchange(true)) {
                std::fprintf(stderr,
                             "[tree16] selector failed (%s); chain drafts remain the proposals\n",
                             error.c_str());
                std::fflush(stderr);
            }
        } else {
            // T16-C: materialise this lane's tree verify frame on device from the plan (ids,
            // base+depth cache positions, rope base+depth positions, ancestor visibility band and
            // live node count). `frontiers` is the row's execution frontier (device I32 [1]);
            // `frame.target_rope_positions` was sliced to this row in propose_dflash2_pack, so its
            // column 0 is the row's target RoPE base (frontier + rope_delta). Nothing consumes the
            // frame yet (masked attention/state/accept are the T16-C..E gaps), so this is still a
            // plan/frame-acquisition step on the default-off path and the verified proposals stay
            // the chain drafts above.
            const std::int32_t* rope_base =
                frame.target_rope_positions.data != nullptr
                    ? static_cast<const std::int32_t*>(frame.target_rope_positions.data)
                    : nullptr;
            // T16 task-81: EV width clipping (NINFER_DF2_TREE16_EV, default off). The selector
            // always builds the full cap plan; when EV is on, read its per-node reach and let the
            // host EV selector choose a width T in {2,3,4,6,8,12,16} (conservative max_width=8
            // default). A linear prefix at T follows Strata's rule and falls back to the chain
            // drafts (frame invalidated); otherwise the frame keeps the full verify width k+1 but
            // materialises only T live nodes (inert tail columns), and accept is bounded by T-1.
            int tree16_verify_nodes = tree16_selector_nodes;
            bool tree16_ev_chain = false;
            bool tree16_have_plan = false;
            ninfer::dflash2::Tree16HostPlan host_plan{};
            strata::spec::TreePlan16 plan{};
            if (strata::spec::df2_tree16_ev_enabled()) {
                if (drafter->read_tree16_plan(host_plan, stream, error)) {
                    tree16_have_plan = true;
                    plan = strata::spec::tree16_plan_from_selector_slots(
                        host_plan.rows, host_plan.nodes, host_plan.tok, host_plan.parent,
                        host_plan.depth, host_plan.anc_mask, host_plan.reach);
                    const int lane =
                        state.host_ingress.active_lanes[static_cast<std::size_t>(tree16_row)];
                    const std::int64_t frontier = state.host_ingress
                                                       .execution_frontiers[static_cast<std::size_t>(
                                                           tree16_row)];
                    auto& ev = tree16_ev_selector(lane);
                    ev.set_context(frontier);
                    const int ev_nodes = ev.choose_tree16_T(plan, tree16_selector_nodes, 0.0);
                    if (ev_nodes < 2 || plan.is_linear_prefix(ev_nodes)) {
                        tree16_ev_chain = true;
                        tree16_verify_nodes = ev_nodes;
                    } else {
                        tree16_verify_nodes = ev_nodes;
                    }
                } else {
                    static std::atomic<bool> tree16_ev_warned{false};
                    if (!tree16_ev_warned.exchange(true)) {
                        std::fprintf(
                            stderr,
                            "[tree16] EV width plan read failed (%s); full width remains\n",
                            error.c_str());
                        std::fflush(stderr);
                    }
                }
            }
            // T16 task-87: opt-in verify-rectangle trim (NINFER_DF2_TREE16_TRIM, default off). Only
            // when the CAL tree path + EV are active, the batch has one row, EV chose a non-linear
            // width T with 2 <= T < width and the linear-prefix chain fallback did not fire: build
            // the frame with max_columns = T and node_limit = T (frame.columns = T, valid_nodes = T)
            // so Finish can run the whole target verify at W = T columns. All other rounds build
            // the existing max_columns = width frame with node_limit = EV width (inert tail).
            const int tree16_rect_width = strata::spec::df2_tree16_trim_rect_width(
                strata::spec::df2_tree16_trim_enabled(), strata::spec::df2_tree16_cal_enabled(),
                strata::spec::df2_tree16_ev_enabled(), tree16_batch, static_cast<int>(k) + 1,
                tree16_have_plan ? tree16_verify_nodes : (static_cast<int>(k) + 1),
                tree16_ev_chain);
            if (tree16_ev_chain) {
                drafter->invalidate_tree16_frame();
            } else if (!drafter->build_tree16_verify_frame(
                           static_cast<const std::int32_t*>(frontiers.data), rope_base,
                           tree16_rect_width, stream, error, tree16_verify_nodes)) {
                static std::atomic<bool> tree16_frame_warned{false};
                if (!tree16_frame_warned.exchange(true)) {
                    std::fprintf(stderr,
                                 "[tree16] verify frame build failed (%s); chain verify remains\n",
                                 error.c_str());
                    std::fflush(stderr);
                }
            }
            if (tree16_probe) {
                if (!tree16_have_plan && drafter->read_tree16_plan(host_plan, stream, error)) {
                    tree16_have_plan = true;
                    plan = strata::spec::tree16_plan_from_selector_slots(
                            host_plan.rows, host_plan.nodes, host_plan.tok, host_plan.parent,
                            host_plan.depth, host_plan.anc_mask, host_plan.reach);
                }
                if (tree16_have_plan) {
                    std::int32_t spine[16] = {};
                    const int spine_n =
                        strata::spec::tree16_best_spine(plan, host_plan.rows, spine);
                    std::fprintf(
                        stderr,
                        "[tree16] rows=%d budget=%d T=%d anchor=%d spine=%d first=%d,%d,%d ev=%d chain=%d trim=%d\n",
                        host_plan.rows, host_plan.nodes, plan.T, plan.tok[0], spine_n,
                        spine_n > 0 ? spine[0] : -1, spine_n > 1 ? spine[1] : -1,
                        spine_n > 2 ? spine[2] : -1, tree16_verify_nodes,
                        tree16_ev_chain ? 1 : 0, tree16_rect_width);
                    std::fflush(stderr);
                }
            }
        }
    } else {
        // T16 task-67: the selector/frame did not run for this lane this round (round is not
        // tree-eligible, or the window is outside the selector's rows). Drop the lane's previous
        // frame so Finish's `frame.columns == width` check keeps the chain verifier instead of
        // verifying with a stale plan from an earlier round. Host-only; chain drafts are untouched.
        drafter->invalidate_tree16_frame();
    }
    // Land the real rectangle in the round's tensors (both are [candidate][column] with the same
    // candidate-fastest per-column order, so the real prefix is one contiguous copy) and fill the
    // columns the block has no rows for.
    Tensor candidates_all = frame.candidate_ids.slice(2, 0, batch).view({top_k, mask_columns});
    Tensor q_all          = frame.proposal_q.slice(2, 0, batch).view({top_k, mask_columns});
    core::copy_bytes(candidates_all.data, candidate_real.data,
                     static_cast<std::size_t>(top_k) * real_columns * sizeof(std::int32_t),
                     core::TransferDirection::DeviceToDevice, stream);
    core::copy_bytes(q_all.data, q_real.data,
                     static_cast<std::size_t>(top_k) * real_columns * sizeof(float),
                     core::TransferDirection::DeviceToDevice, stream);
    if (mask_columns > real_columns) {
        drafter->fill_columns(static_cast<std::int32_t*>(candidates_all.data),
                              static_cast<float*>(q_all.data),
                              static_cast<std::int32_t*>(drafts_all.data), real_columns,
                              mask_columns, stream);
    }
    if (pack_probe) {
        std::fprintf(stderr, "[pack-probe] head+select ok real=%d\n", real_columns);
        std::fflush(stderr);
    }
    if (state.execution.draft_conf > 0.0F) {
        Tensor extents = frame.proposal_extents.slice(0, 0, batch);
        ops::speculative_draft_conf_extent(score_real.view({top_k, real_columns, batch}), extents,
                                           real_columns, state.execution.draft_conf, stream);
    }
    work.reset();
}

// Generate pack-native proposals for every active row. The drafter's block/select kernels are
// single-sequence (one block rectangle); each row binds its own lane rings and writes its own
// [candidate][column] slice of the round tensors. The scratch workspace is reset between rows.
void propose_dflash2_pack(DFlashBatchContext& state, text_arch::DFlashDecodeState& frame, int batch,
                          int k, bool capturing) {
    if (batch <= 0 || batch > ninfer::dflash2::PackDrafter::kMaxSequences) {
        throw std::invalid_argument("pack-native DFlash2 batch is outside kMaxSequences");
    }
    // T16 task-67: the selector/frame kernels are only useful when this round can actually enter
    // the tree verifier. Evaluate the cheap host-visible conditions first (the same Finish
    // readiness re-checks): tree env on, not capture/warm, headroom granted, all rows greedy with
    // no grammar, full proposal extent, and (for indexed-attention packs) every row's frontier +
    // verify width inside the dense-equivalent QSA subset. Long-context rounds (frontier + width >
    // 4*selection_blocks) skip the per-lane selector, hidden-projection GEMM, unary reorder and
    // verify-frame build entirely; the chain proposal below is unchanged either way.
    bool tree16_proposal_allowed =
        !capturing && !warm_dry_run() && state.execution.tree16_scratch_headroom_bytes != 0;
    if (tree16_proposal_allowed) {
        const auto& tree_text = state.execution.parameters.model.config().text;
        Tree16ProposalRoundFacts facts;
        facts.env_on = true;
        facts.headroom_granted = true;
        facts.all_rows_greedy = true;
        facts.any_grammar_masked = false;
        facts.full_extent = true;
        facts.indexed_attention_present = tree_text.indexed_attention_layers != 0;
        facts.qsa_subset_ok = true;
        const std::int64_t verify_width = static_cast<std::int64_t>(k) + 1;
        for (int row = 0; row < batch; ++row) {
            const auto r = static_cast<std::size_t>(row);
            const auto& sampling = state.host_ingress.sampling[r];
            if (!(sampling.temperature <= 0.0f) || sampling.presence_penalty != 0.0f ||
                sampling.frequency_penalty != 0.0f) {
                facts.all_rows_greedy = false;
            }
            if (sampling.mask.words != nullptr) { facts.any_grammar_masked = true; }
            const std::int32_t extent = state.host_ingress.proposal_extents[r];
            if (extent < 0 || static_cast<std::int64_t>(extent) + 1 != verify_width) {
                facts.full_extent = false;
            }
            const int lane = state.host_ingress.active_lanes[r];
            if (lane < 0 || lane >= ninfer::dflash2::PackDrafter::kMaxSequences) {
                facts.full_extent = false;
            }
        }
        if (facts.indexed_attention_present) {
            const int selection_blocks = tree_text.indexer.has_value()
                ? static_cast<int>(tree_text.indexer->selection_blocks()) : 0;
            const std::int64_t limit = tree16_qsa_dense_subset_visible_limit(selection_blocks);
            facts.qsa_subset_ok = limit > 0;
            for (int row = 0; row < batch && facts.qsa_subset_ok; ++row) {
                const std::int64_t frontier =
                    state.host_ingress.execution_frontiers[static_cast<std::size_t>(row)];
                if (frontier < 0 || frontier + verify_width > limit) {
                    facts.qsa_subset_ok = false;
                }
            }
        }
        // T16 task-81 auto gate (Strata df2_tree16_cal_allowed semantics): explicit
        // NINFER_DF2_TREE16_CAL/STRATA alias always wins; with no explicit env, round 10/11 keep
        // the default OFF (`kTree16CalAutoDefaultOn == false`), so this is the single place that
        // will apply the auto gate (k>=8, draft_conf<=0, greedy/no-grammar) when lead flips the
        // default after GPU A/B.
        const bool tree16_cal_round = strata::spec::df2_tree16_cal_round_enabled(
            strata::spec::df2_tree16_cal_env_value(), state.execution.draft_conf > 0.0F, k,
            facts.all_rows_greedy && !facts.any_grammar_masked);
        facts.env_on = tree16_cal_round;
        tree16_proposal_allowed = tree16_proposal_selector_allowed(facts);
    }
    const cudaStream_t stream = state.execution.device.stream;
    auto* drafter             = pack_drafter_instance(dflash_state(state), state.execution);
    std::array<std::int32_t, ninfer::dflash2::PackDrafter::kMaxSequences> lanes{};
    CUDA_CHECK(cudaMemcpyAsync(lanes.data(), frame.active_lanes.data,
                               static_cast<std::size_t>(batch) * sizeof(std::int32_t),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    for (int row = 0; row < batch; ++row) {
        text_arch::DFlashDecodeState row_frame = frame;
        row_frame.anchors             = frame.anchors.slice(0, row, 1);
        row_frame.execution_frontiers = frame.execution_frontiers.slice(0, row, 1);
        row_frame.active_lanes        = frame.active_lanes.slice(0, row, 1);
        row_frame.proposal_extents    = frame.proposal_extents.slice(0, row, 1);
        row_frame.draft_tokens        = frame.draft_tokens.slice(1, row, 1);
        row_frame.candidate_ids       = frame.candidate_ids.slice(2, row, 1);
        row_frame.proposal_q          = frame.proposal_q.slice(2, row, 1);
        // T16-C: expose this row's target RoPE column 0 (frontier + rope_delta) to the tree verify
        // frame builder as a device I32 [1] base. Only read by propose_dflash2_pack_one in tree mode.
        if (frame.target_rope_positions.data != nullptr) {
            row_frame.target_rope_positions = frame.target_rope_positions.slice(1, row, 1);
        }
        std::string bind_error;
        if (!drafter->bind_sequence(lanes[static_cast<std::size_t>(row)], stream, bind_error)) {
            throw std::runtime_error("DFlash2 pack sequence bind failed: " + bind_error);
        }
        propose_dflash2_pack_one(state, row_frame, k, tree16_proposal_allowed, row, batch);
    }
}

void propose_batch_impl(DFlashBatchContext& state, text_arch::DFlashDecodeState& frame,
                        std::int32_t batch_size, std::uint32_t k, DFlashEnvelopes envelopes,
                        bool capturing) {
    const auto& draft_config = *state.execution.parameters.model.config().draft;
    if (draft_config.dflash2) {
        nvtx::ScopedRange proposal_range(nvtx::Name::DFlashProposal, nvtx::Category::DFlash,
                                         static_cast<std::uint64_t>(k + 1U) * batch_size);
        if (draft_config.pack_native) {
            propose_dflash2_pack(state, frame, batch_size, k, capturing);
        } else {
            propose_dflash2_batch(state, frame, batch_size, k, envelopes);
        }
    } else {
        const auto& target         = state.execution.parameters.model.config().text;
        const auto& config         = *state.execution.parameters.model.config().draft;
        const std::int32_t width   = static_cast<std::int32_t>(k) + 1;
        const std::int32_t columns = width * batch_size;
        nvtx::ScopedRange proposal_range(nvtx::Name::DFlashProposal, nvtx::Category::DFlash,
                                         static_cast<std::uint64_t>(columns));
        Tensor anchors            = frame.anchors.slice(0, 0, batch_size);
        Tensor frontiers          = frame.execution_frontiers.slice(0, 0, batch_size);
        Tensor valid_columns      = frame.target_valid_columns.slice(0, 0, batch_size);
        Tensor state_destinations = frame.state_destination_slots.slice(0, 0, batch_size);
        Tensor full_rows          = frame.dflash_kv_table_rows.slice(0, 0, batch_size);
        Tensor ids                = frame.proposal_ids.slice(1, 0, batch_size);
        Tensor positions          = frame.proposal_positions.slice(1, 0, batch_size);
        Tensor drafts             = frame.draft_tokens.slice(1, 0, batch_size);

        state.execution.work.reset();
        ops::prepare_masked_block(anchors, frontiers, valid_columns,
                                  dimension(config.mask_token_id), ids, positions,
                                  state.execution.device.stream);
        Tensor residual =
            state.execution.work.alloc(DType::BF16, {dimension(target.hidden_size), columns});
        ops::embedding(ids.view({columns}), state.execution.parameters.text.token_embedding,
                       residual, state.execution.device.stream);

        for (int layer = 0; layer < dimension(config.num_hidden_layers); ++layer) {
            nvtx::ScopedRange layer_range(nvtx::Name::DFlashLayer, nvtx::Category::DFlash,
                                          static_cast<std::uint64_t>(layer));
            const auto& weight =
                state.execution.parameters.draft->layers.at(static_cast<std::size_t>(layer));
            {
                nvtx::ScopedRange attention_range(nvtx::Name::DFlashAttention,
                                                  nvtx::Category::Attention,
                                                  static_cast<std::uint64_t>(layer));
                auto attention_scope = state.execution.work.scope();
                auto roots =
                    workspace::dflash_attention(state.execution.work, target, config, columns);
                ops::rmsnorm(residual, weight.input_norm, config.rms_norm_eps, false, roots.hidden,
                             state.execution.device.stream);
                Tensor query_raw = roots.query_raw.view(
                    {dimension(config.attention.head_dim),
                     dimension(config.attention.num_attention_heads), columns});
                Tensor key_raw =
                    roots.key_raw.view({dimension(config.attention.head_dim),
                                        dimension(config.attention.num_key_value_heads), columns});
                Tensor value =
                    roots.value.view({dimension(config.attention.head_dim),
                                      dimension(config.attention.num_key_value_heads), columns});
                Tensor query_flat =
                    query_raw.view({dimension(config.attention.query_width()), columns});
                Tensor key_flat = key_raw.view({dimension(config.attention.key_width()), columns});
                Tensor value_flat = value.view({dimension(config.attention.key_width()), columns});
                ops::attn_input_proj(roots.hidden, weight.query_key_value.weight, query_flat,
                                     key_flat, value_flat, state.execution.device.stream);
                Tensor query =
                    roots.query.view({dimension(config.attention.head_dim),
                                      dimension(config.attention.num_attention_heads), columns});
                Tensor key =
                    roots.key.view({dimension(config.attention.head_dim),
                                    dimension(config.attention.num_key_value_heads), columns});
                ops::rmsnorm(query_raw, weight.query_norm, config.rms_norm_eps, false, query,
                             state.execution.device.stream);
                ops::rmsnorm(key_raw, weight.key_norm, config.rms_norm_eps, false, key,
                             state.execution.device.stream);
                ops::rope(positions.view({columns}), dimension(config.attention.head_dim),
                          config.rope_theta, query, key, state.execution.device.execution_view());
                Tensor query_batch = query.view({dimension(config.attention.head_dim),
                                                 dimension(config.attention.num_attention_heads),
                                                 width, batch_size});
                Tensor key_batch =
                    key.view({dimension(config.attention.head_dim),
                              dimension(config.attention.num_key_value_heads), width, batch_size});
                Tensor value_batch     = value.view({dimension(config.attention.head_dim),
                                                     dimension(config.attention.num_key_value_heads),
                                                     width, batch_size});
                Tensor attention_batch = roots.attention.view(
                    {dimension(config.attention.head_dim),
                     dimension(config.attention.num_attention_heads), width, batch_size});
                if (config.layer_types[layer] == DraftAttentionKind::SlidingAttention) {
                    ops::sliding_window_attention(
                        query_batch, key_batch, value_batch, positions, valid_columns,
                        state_destinations,
                        {dimension(config.attention.head_dim),
                         dimension(config.attention.num_attention_heads),
                         dimension(config.attention.num_key_value_heads)},
                        dimension(config.sliding_window.value_or(0)),
                        static_cast<float>(1.0 / std::sqrt(double(config.attention.head_dim))),
                        dflash_state(state).local_layer(config.compact_layer_index(layer)),
                        envelopes.local, state.execution.work, attention_batch,
                        state.execution.device.stream);
                } else {
                    ops::context_softmax_attention(
                        query_batch, key_batch, value_batch, frontiers, valid_columns, full_rows,
                        {dimension(config.attention.head_dim),
                         dimension(config.attention.num_attention_heads),
                         dimension(config.attention.num_key_value_heads)},
                        static_cast<float>(1.0 / std::sqrt(double(config.attention.head_dim))),
                        dflash_state(state).full_batch_layer(config.compact_layer_index(layer)),
                        envelopes.full, state.execution.work, attention_batch,
                        state.execution.device.stream);
                }
                project_add(
                    roots.attention.view({dimension(config.attention.query_width()), columns}),
                    weight.output, residual, state.execution.work, state.execution.device.stream);
            }
            {
                nvtx::ScopedRange mlp_range(nvtx::Name::DFlashMlp, nvtx::Category::PostMixer,
                                            static_cast<std::uint64_t>(layer));
                auto mlp_scope = state.execution.work.scope();
                auto roots = workspace::dflash_mlp(state.execution.work, target, config, columns);
                ops::rmsnorm(residual, weight.post_attention_norm, config.rms_norm_eps, false,
                             roots.hidden, state.execution.device.stream);
                project_swiglu(roots.hidden, weight.mlp.gate_up, roots.intermediate,
                               state.execution.work, state.execution.device.stream);
                project_add(roots.intermediate, weight.mlp.down, residual, state.execution.work,
                            state.execution.device.stream);
            }
        }

        Tensor packed =
            state.execution.work.alloc(DType::BF16, {dimension(target.hidden_size),
                                                     static_cast<std::int32_t>(k) * batch_size});
        const std::size_t element_bytes = dtype_size(DType::BF16);
        const std::size_t row_bytes     = static_cast<std::size_t>(dimension(target.hidden_size)) *
                                      static_cast<std::size_t>(k) * element_bytes;
        const std::size_t source_pitch =
            static_cast<std::size_t>(dimension(target.hidden_size)) * width * element_bytes;
        const auto* source =
            static_cast<const std::byte*>(residual.data) +
            static_cast<std::size_t>(dimension(target.hidden_size)) * element_bytes;
        CUDA_CHECK(cudaMemcpy2DAsync(packed.data, row_bytes, source, source_pitch, row_bytes,
                                     static_cast<std::size_t>(batch_size), cudaMemcpyDeviceToDevice,
                                     state.execution.device.stream));
        Tensor proposal_hidden =
            state.execution.work.alloc(DType::BF16, {dimension(target.hidden_size),
                                                     static_cast<std::int32_t>(k) * batch_size});
        ops::rmsnorm(packed, state.execution.parameters.draft->final_norm, config.rms_norm_eps,
                     false, proposal_hidden, state.execution.device.stream);
        Tensor flat_drafts = drafts.view({static_cast<std::int32_t>(k) * batch_size});
        if (state.execution.proposal_head == ProposalHead::Full) {
            Tensor logits = state.execution.work.alloc(
                DType::BF16,
                {dimension(target.vocab_size), static_cast<std::int32_t>(k) * batch_size});
            project(proposal_hidden, state.execution.parameters.draft->output_head, logits,
                    state.execution.work, state.execution.device.stream);
            ops::argmax(logits, flat_drafts,
                        dimension(state.execution.parameters.model.resources().public_token_count),
                        state.execution.device.stream);
        } else {
            if (!state.execution.parameters.proposal.has_value()) {
                throw std::logic_error("optimized DFlash proposal head is unavailable");
            }
            const auto& proposal = *state.execution.parameters.proposal;
            Tensor logits        = state.execution.work.alloc(
                DType::BF16, {dimension(proposal.rows), static_cast<std::int32_t>(k) * batch_size});
            project(proposal_hidden, proposal.head, logits, state.execution.work,
                    state.execution.device.stream);
            ops::argmax(
                logits, flat_drafts,
                proposal.token_ids
                    ? dimension(proposal.rows)
                    : dimension(state.execution.parameters.model.resources().public_token_count),
                state.execution.device.stream);
            if (proposal.token_ids)
                ops::proposal_remap_token_ids(
                    flat_drafts, static_cast<const std::int32_t*>(proposal.token_ids->data),
                    dimension(proposal.rows), state.execution.device.stream);
        }
        state.execution.work.reset();
    }
}

auto dflash_decode_batch_body(DFlashBatchContext& state, std::int32_t batch_size, std::uint32_t k,
                              DFlashEnvelopes envelopes,
                              ops::CausalAttentionExecutionEnvelope target_envelope,
                              SpeculativePhase phase, bool capturing) {
    return [&state, batch_size, k, envelopes, target_envelope, phase, capturing] {
        if (batch_size <= 0 || batch_size > static_cast<std::int32_t>(kMaximumConcurrency) ||
            k == 0 || k > kDFlashDecodeMaximumDrafts) {
            throw std::logic_error("DFlash decode batch state is incomplete");
        }
        // NINFER_DFLASH_PHASE_TIMER=<path>: the round split into proposal / verify / accept, in GPU
        // milliseconds, one CSV line per round. The tree question is whether a verified row costs the
        // same when its state comes from a sibling fork as when it comes from the row before it, and
        // that cannot be read out of a round total that also carries the draft. Off by default, and
        // eager only: an event record inside a captured round is illegal, so a captured round runs
        // exactly as before.
        struct PhaseTimer {
            cudaEvent_t begin = nullptr, split = nullptr, end = nullptr;
            cudaEvent_t accept_begin = nullptr, accept_end = nullptr;
            std::FILE* file     = nullptr;
            std::uint64_t round = 0;
            bool active         = false;

            PhaseTimer() {
                const char* path = std::getenv("NINFER_DFLASH_PHASE_TIMER");
                if (path == nullptr) return;
                file = std::fopen(path, "wb");
                if (file == nullptr) return;
                if (cudaEventCreate(&begin) != cudaSuccess || cudaEventCreate(&split) != cudaSuccess ||
                    cudaEventCreate(&end) != cudaSuccess ||
                    cudaEventCreate(&accept_begin) != cudaSuccess ||
                    cudaEventCreate(&accept_end) != cudaSuccess) {
                    CUDA_CHECK(cudaGetLastError());
                    return;
                }
                active = true;
            }
        };
        static PhaseTimer timer;
        const bool timing = timer.active && !capturing;

        state.execution.work.reset();
        text_arch::DFlashDecodeState& frame = state.frame;
        const std::int32_t width          = static_cast<std::int32_t>(k) + 1;
        if (phase == SpeculativePhase::Forward) {
            core::copy_bytes(frame.ingress.data, &state.host_ingress,
                             sizeof(text_arch::DFlashDecodeIngress),
                             core::TransferDirection::HostToDevice,
                             state.execution.device.stream);
        }

        Tensor anchors            = frame.anchors.slice(0, 0, batch_size);
        Tensor frontiers          = frame.execution_frontiers.slice(0, 0, batch_size);
        Tensor context_starts     = frame.context_frontiers.slice(0, 0, batch_size);
        Tensor extents            = frame.proposal_extents.slice(0, 0, batch_size);
        Tensor valid_columns      = frame.target_valid_columns.slice(0, 0, batch_size);
        Tensor target_rope        = frame.target_rope_positions.slice(1, 0, batch_size);
        Tensor text_rows          = frame.text_kv_table_rows.slice(0, 0, batch_size);
        Tensor dflash_rows        = frame.dflash_kv_table_rows.slice(0, 0, batch_size);
        Tensor active_lanes       = frame.active_lanes.slice(0, 0, batch_size);
        Tensor state_sources      = frame.state_source_slots.slice(0, 0, batch_size);
        Tensor state_destinations = frame.state_destination_slots.slice(0, 0, batch_size);
        Tensor append_positions   = frame.append_positions.slice(1, 0, batch_size);
        Tensor append_counts      = frame.append_counts.slice(0, 0, batch_size);
        Tensor drafts             = frame.draft_tokens.slice(1, 0, batch_size);
        Tensor verify_ids         = frame.verify_ids.slice(1, 0, batch_size);
        Tensor target_positions   = frame.verify_positions.slice(1, 0, batch_size);
        Tensor target_tokens      = frame.target_argmax.slice(1, 0, batch_size);
        Tensor target_logits      = frame.target_logits.slice(2, 0, batch_size);
        Tensor target_hidden      = frame.target_hidden.slice(2, 0, batch_size);
        Tensor selected_hidden    = frame.target_continuation_hidden.slice(1, 0, batch_size);
        Tensor licensed_tokens    = frame.licensed_tokens.slice(1, 0, batch_size);
        Tensor licensed_counts    = frame.licensed_counts.slice(0, 0, batch_size);
        Tensor accepted           = frame.accepted_drafts.slice(0, 0, batch_size);
        // Per-column Loop dual-coda gate, flat b*width+t like verify_ids (the bound tensor is
        // [width, batch_capacity]; the leading batch_size rows are contiguous from its address).
        // Forward (the stock T1 draft pass) never verifies; only Finish binds it into the verify.
        Tensor loop_cd_flags      = frame.loop_cd_flags.slice(1, 0, batch_size);

        static bool told_lanes[kMaximumConcurrency + 1] = {};
        if (timing && phase == SpeculativePhase::Forward && !told_lanes[batch_size]) {
            told_lanes[batch_size] = true;
            // Deliverable of the probe: which state image and which KV table row each lane's whole
            // rectangle runs on. One pair per LANE, not per column - every column of the rectangle
            // shares its lane's source and destination, which is what makes the columns a chain
            // inside gated_delta_net_batch and not siblings of one parent.
            for (std::int32_t row = 0; row < batch_size; ++row) {
                std::fprintf(stderr,
                             "[phase-timer] lane=%d/%d width=%d k=%u state_source=%d state_dest=%d "
                             "text_kv_row=%d valid_columns=%d extent=%d anchor=%d\n",
                             row, batch_size, width, k, state.host_ingress.state_source_slots[row],
                             state.host_ingress.state_destination_slots[row],
                             state.host_ingress.text_kv_table_rows[row],
                             state.host_ingress.target_valid_columns[row],
                             state.host_ingress.proposal_extents[row],
                             state.host_ingress.anchors[row]);
            }
            std::fflush(stderr);
        }
        if (timing && phase == SpeculativePhase::Forward) {
            CUDA_CHECK(cudaEventRecord(timer.begin, state.execution.device.stream));
        }

        if (phase == SpeculativePhase::Forward) {
            if (timing) {
                const auto& timing_config = state.execution.parameters.model.config();
                if (timing_config.draft && timing_config.draft->pack_native) {
                    pack_subphase_timing().begin(state.execution.device.stream, static_cast<int>(k),
                                                 batch_size, static_cast<int>(width));
                }
            }
            state.execution.work.reset();
            // The append's tap-row width: the bound draft projection's K, or the pack's own tap
            // count x hidden when the artifact carries its drafter as the upstream DF2P pack.
            const std::int32_t feature_width = [&]() -> std::int32_t {
                const auto& config = state.execution.parameters.model.config();
                if (config.draft && config.draft->pack_native) {
                    return static_cast<std::int32_t>(config.draft->target_layer_ids.size()) *
                           static_cast<std::int32_t>(dimension(config.text.hidden_size));
                }
                return dimension(state.execution.parameters.draft->feature_projection.weight.k);
            }();
            Tensor compact_features =
                state.execution.work.alloc(DType::BF16, {feature_width, width, batch_size});
            ops::prepare_ragged_prefix(
                dflash_state(state).pending_features, active_lanes, context_starts, frontiers,
                compact_features, append_positions, append_counts, state.execution.device.stream);
            pack_subphase_timing().mark(PackSubphaseTiming::kPrep, state.execution.device.stream);
            append_context_impl(state, compact_features, append_positions, append_counts,
                                state_destinations, dflash_rows, envelopes.append);
            pack_subphase_timing().mark(PackSubphaseTiming::kContext, state.execution.device.stream);

            pack_subphase_timing().mark(PackSubphaseTiming::kProposeStart, state.execution.device.stream);
            propose_batch_impl(state, frame, batch_size, k, envelopes, capturing);
            pack_subphase_timing().mark(PackSubphaseTiming::kProposeEnd, state.execution.device.stream);
            const auto draft_count = static_cast<std::size_t>(k) * batch_size;
            if (state.host_drafts.size() < draft_count) {
                throw std::logic_error("DFlash host draft buffer is too small");
            }
            core::copy_bytes(state.host_drafts.data(), drafts.data, draft_count * sizeof(TokenId),
                             core::TransferDirection::DeviceToHost,
                             state.execution.device.stream);
            pack_subphase_timing().mark(PackSubphaseTiming::kD2H, state.execution.device.stream);
            if (capturing) {
                state.drafts_ready.record_external(state.execution.device.stream);
            } else {
                state.drafts_ready.record(state.execution.device.stream);
            }
            ops::speculative_prepare_verify_inputs(anchors, drafts, frontiers, extents, verify_ids,
                                                   target_positions, state.execution.device.stream);
            pack_subphase_timing().mark(PackSubphaseTiming::kEnd, state.execution.device.stream);
            if (timing) CUDA_CHECK(cudaEventRecord(timer.split, state.execution.device.stream));
            // P4.2d: Forward is the draft phase only. The target verify (which needs the PLE verify
            // window, staged by the engine from these host drafts) and the accept run in Finish, so
            // the engine can sit between the two graph launches and stage that window on the host.
            return;
        }


        TextContext card(state.execution.device, state.execution.parameters, state.execution.work,
                         {}, state.execution.linear_attention, state.execution.io,
                         state.execution.prefill_hidden, state.execution.prefill_chunk, 0, {},
                         &state.text_cache, nullptr, state.execution.ple);
        DFlashFeatureSink sink =
            batch_feature_sink_impl(state, active_lanes, valid_columns, width, batch_size);
        // P4.2d: Host mirrors of the verify rectangle's QSA metadata (see TargetVerifyFrameView).
        std::vector<std::int32_t> host_verify_positions(static_cast<std::size_t>(width) * batch_size);
        std::vector<std::int32_t> host_verify_valid(batch_size);
        std::vector<std::int32_t> host_verify_rows(batch_size);
        for (std::int32_t row = 0; row < batch_size; ++row) {
            const std::int32_t extent = std::max(
                0, std::min(state.host_ingress.proposal_extents[row],
                            static_cast<std::int32_t>(k)));
            for (std::int32_t column = 0; column < width; ++column) {
                host_verify_positions[static_cast<std::size_t>(row) * width + column] =
                    state.host_ingress.execution_frontiers[row] + std::min(column, extent);
            }
            host_verify_valid[row] = state.host_ingress.target_valid_columns[row];
            host_verify_rows[row]  = state.host_ingress.text_kv_table_rows[row];
        }
        // ---- Tree-16 dense-only verify staging (default off, eager only) -------------------------
        // `tree16_round_readiness` composes the policy gate (env on, greedy, no grammar, width,
        // dense-only, BF16 KV, no GDN, no PLE) with the VRAM state/budget gate. Every current pack
        // carries GDN (the 35B also QSA and PLE), so this normally stays inactive and the chain
        // rectangle below is untouched. When active, the PackDrafter per-lane frames replace the
        // chain rectangle and the lane's VRAM KV scratch is bound for attn_mix + post-accept commit.
        std::vector<Tree16VerifyRow> tree_forward_rows;
        std::vector<Tree16AcceptRow> tree_accept_rows;
        std::vector<std::int32_t> tree_live_host;
        std::vector<std::int32_t> tree_parents_host;
        std::vector<void*> tree_gdn_scratch;
        std::size_t tree_kv_layer_stride_bytes = 0;
        std::int32_t tree_gdn_state_copies = 0;
        bool tree_gdn_commit_round = false;
        // T16 task-87: target verify rectangle width for this round. width = k + 1 is the draft
        // capacity and stays the chain path's rectangle; an opt-in trim round (batch == 1, CAL+EV,
        // 2 <= T < width) overrides this with W = T once the tree gate + scratch are active.
        std::int32_t tree_verify_width = width;
        {
            const auto& tree_text = state.execution.parameters.model.config().text;
            const int tree_head_dim =
                tree_text.attention.has_value()
                    ? static_cast<int>(dimension(tree_text.attention->head_dim))
                    : 0;
            const int tree_kv_heads =
                tree_text.attention.has_value()
                    ? static_cast<int>(dimension(tree_text.attention->num_key_value_heads))
                    : 0;
            const int tree_layers = static_cast<int>(tree_text.num_hidden_layers);
            Tree16VerifyModelFacts facts;
            // T16 task-65: the DFlash2 eager warm before Finish capture is a dummy round
            // (`prepare_representative` sets anchor=0 / full extent) that only shapes scratch.
            // Running the tree verifier there commits dummy GDN/QSA/PLE state and can fail on the
            // un-routed warm ingress ("route copy: invalid argument" observed with a large expert
            // pool + host-leg graph). Suppress the tree gate for the whole warm dry run.
            facts.env_on = false;
            facts.all_rows_greedy = true;
            for (std::int32_t row = 0; row < batch_size; ++row) {
                const auto& sampling = state.host_ingress.sampling[static_cast<std::size_t>(row)];
                if (!(sampling.temperature <= 0.0f) || sampling.presence_penalty != 0.0f ||
                    sampling.frequency_penalty != 0.0f) {
                    facts.all_rows_greedy = false;
                }
                if (sampling.mask.words != nullptr) { facts.any_grammar_masked = true; }
            }
            // T16 task-81 auto gate (same helper as the proposal gate): explicit env wins;
            // unset env stays OFF until kTree16CalAutoDefaultOn flips, then requires k>=8,
            // draft_conf<=0 and greedy/no-grammar.
            facts.env_on =
                !capturing && !warm_dry_run() &&
                strata::spec::df2_tree16_cal_round_enabled(
                    strata::spec::df2_tree16_cal_env_value(), state.execution.draft_conf > 0.0F,
                    static_cast<int>(k), facts.all_rows_greedy && !facts.any_grammar_masked);
            facts.indexed_attention_present = tree_text.indexed_attention_layers != 0;
            facts.has_linear_attention_layers = tree_text.linear_attention_layers != 0;
            facts.has_ple = state.execution.ple != nullptr;
            // PLE per-node tree path is wired (task-51): PleProgramState::commit_verify_path and the
            // tree-aware window are available. GDN/QSA remain false until their kernels land.
            facts.ple_tree_supported = true;
            Tree16GdnGeometry tree_gdn_geometry{};
            if (tree_text.gdn.has_value()) {
                tree_gdn_geometry = tree16_gdn_geometry(*tree_text.gdn);
            }
            facts.gdn_tree_supported = tree_gdn_geometry.valid;
            facts.dense_kv_bf16_supported = true;
            facts.plan_fits = tree_head_dim > 0 && tree_kv_heads > 0 && tree_layers > 0;
            // T16 task-56 host precheck: enumerate the attention layers (both dense FullAttention
            // and IndexedAttention; GDN layers skipped) and require BF16 paged KV storage on every
            // one. Indexed layers additionally require the non-streamed QSA layout; streamed QSA
            // (host-tier blocks) and any non-BF16 storage stay on the chain verifier.
            // T16 task-64: split dense (FullAttention) and indexed (QSA) layer storage. Dense
            // layers require BF16 paged KV; indexed layers admit BF16 or rk4v4 as allowed by the
            // QSA tree device subset (`qsa_tree16_paged_storage_supported`: rk4v4 only once
            // qsa_tree16_rk4v4_device_ready). The paged cache is indexed by the compact attention
            // ordinal (GDN layers own no paged KV plane).
            const bool qsa_streamed =
                state.text_cache.has_qsa() &&
                qsa_streamed_enabled(controller_mode(), state.text_cache.max_context());
            bool dense_kv_bf16 = true;
            bool indexed_kv_ok = true;
            if (qsa_streamed) {
                // T16 task-66: streamed QSA tree is allowed only when the QSA streamed device
                // subset is ready, every attention layer is indexed (the 35B layout) and the
                // streamed storage is BF16 or rk4v4. No PagedKVCache::batch_layer_view() may be
                // requested here (streamed main planes are a dummy inventory; the view throws).
                bool all_indexed = tree_text.indexed_attention_layers != 0;
                if (!tree_text.layer_types.empty()) {
                    for (const MixerKind kind : tree_text.layer_types) {
                        if (kind == MixerKind::LinearAttention) { continue; }
                        if (kind != MixerKind::IndexedAttention) { all_indexed = false; }
                    }
                } else {
                    all_indexed = false;
                }
                const bool streamed_storage_ok =
                    ninfer::ops::detail::qsa::qsa_tree16_paged_storage_supported(
                        state.text_cache.storage());
                indexed_kv_ok = tree16_streamed_qsa_tree_supported(
                    tree16_streamed_qsa_device_ready, all_indexed, streamed_storage_ok);
                dense_kv_bf16 = indexed_kv_ok; // all-indexed layout: no dense layers to check
            } else if (tree_text.layer_types.empty()) {
                dense_kv_bf16 = state.text_cache.storage() == KvCacheStorage::BFloat16;
                indexed_kv_ok = ninfer::ops::detail::qsa::qsa_tree16_paged_storage_supported(
                    state.text_cache.storage());
            } else {
                std::uint32_t compact_attention = 0;
                for (std::size_t layer = 0; layer < tree_text.layer_types.size(); ++layer) {
                    const MixerKind kind = tree_text.layer_types[layer];
                    if (kind == MixerKind::LinearAttention) { continue; }
                    const std::uint32_t ordinal = compact_attention++;
                    const KvCacheStorage layer_storage =
                        state.text_cache.batch_layer_view(ordinal).storage;
                    if (kind == MixerKind::IndexedAttention) {
                        if (!ninfer::ops::detail::qsa::qsa_tree16_paged_storage_supported(
                                layer_storage)) {
                            indexed_kv_ok = false;
                        }
                    } else if (layer_storage != KvCacheStorage::BFloat16) {
                        dense_kv_bf16 = false;
                    }
                }
            }
            facts.dense_kv_bf16_supported = tree16_attention_kv_supported(dense_kv_bf16, false);
            facts.indexed_tree_supported =
                ninfer::ops::detail::qsa::qsa_tree16_device_ready &&
                (!qsa_streamed || indexed_kv_ok) &&
                tree16_attention_kv_supported(indexed_kv_ok && dense_kv_bf16, false);
            // State plan: KV columns for every attention layer (K BF16 + V FP16 per token/layer),
            // the GDN per-node region (layer-local copies), and no PLE region (PLE history lives in
            // the existing PleTextStage pool). The budget half of readiness uses the startup
            // TierBudgetPlan grant published on the ExecutionCore (task-48); 0 = not granted ->
            // tree16_state_gate returns BudgetBlocked and the round stays on the chain verifier.
            Tree16StateGeometry tree_geometry;
            tree_geometry.kv_block_bytes = static_cast<std::uint64_t>(tree_head_dim) *
                                           static_cast<std::uint64_t>(tree_kv_heads) * 4u;
            tree_geometry.kv_block_tokens = 1;
            // Only non-linear (FullAttention + IndexedAttention) layers have KV columns; the KV
            // scratch is indexed by the compact attention ordinal (attn_mix's fidx).
            int tree_attention_layers = 0;
            if (!tree_text.layer_types.empty()) {
                for (const MixerKind kind : tree_text.layer_types) {
                    if (kind != MixerKind::LinearAttention) { ++tree_attention_layers; }
                }
            } else {
                tree_attention_layers = tree_layers;
            }
            tree_geometry.kv_layers_budgeted = tree_attention_layers;
            tree_geometry.gdn_layer_state_bytes =
                tree_gdn_geometry.valid ? tree_gdn_geometry.layer_state_bytes : 0;
            tree_geometry.gdn_layers_budgeted = tree_gdn_geometry.valid ? 1 : 0;
            tree_geometry.ple_history_bytes = 0;
            tree_geometry.ple_layers_budgeted = 0;
            tree_geometry.lanes = ninfer::dflash2::PackDrafter::kMaxSequences;
            tree_geometry.columns = width;
            const Tree16StatePlan tree_plan = plan_tree16_state(tree_geometry);
            const std::uint64_t tree_headroom = state.execution.tree16_scratch_headroom_bytes;
            auto* tree_drafter = pack_drafter_instance(dflash_state(state), state.execution);
            facts.plan_fits = facts.plan_fits && tree_plan.valid;
            std::array<ninfer::dflash2::Tree16VerifyFrameView,
                       ninfer::dflash2::PackDrafter::kMaxSequences>
                tree_frames{};
            std::array<std::int32_t, ninfer::dflash2::PackDrafter::kMaxSequences> tree_live_pre{};
            // T16 task-67: the per-row valid_nodes D2H + stream synchronize below only runs when
            // the cheap host-visible conditions already allow a tree round. Eager Finish rounds
            // (every batch above the Finish graph limit, and --no-cuda-graph runs) otherwise paid
            // one synchronize per row every round even for long-context rounds that can never use
            // the dense-equivalent tree subset. This mirrors the Forward selector gate.
            if (facts.env_on) {
                bool tree16_host_possible =
                    facts.all_rows_greedy && !facts.any_grammar_masked && facts.plan_fits &&
                    facts.gdn_tree_supported && facts.ple_tree_supported &&
                    facts.dense_kv_bf16_supported && facts.indexed_tree_supported &&
                    tree_headroom != 0;
                const std::int64_t verify_width = static_cast<std::int64_t>(width);
                for (std::int32_t row = 0; row < batch_size && tree16_host_possible; ++row) {
                    const auto r = static_cast<std::size_t>(row);
                    const std::int32_t extent = state.host_ingress.proposal_extents[r];
                    if (extent < 0 || static_cast<std::int64_t>(extent) + 1 != verify_width) {
                        tree16_host_possible = false;
                    }
                    const int lane = state.host_ingress.active_lanes[r];
                    if (lane < 0 || lane >= ninfer::dflash2::PackDrafter::kMaxSequences) {
                        tree16_host_possible = false;
                    }
                }
                if (tree16_host_possible && facts.indexed_attention_present) {
                    const int selection_blocks = tree_text.indexer.has_value()
                        ? static_cast<int>(tree_text.indexer->selection_blocks()) : 0;
                    const std::int64_t limit =
                        tree16_qsa_dense_subset_visible_limit(selection_blocks);
                    tree16_host_possible = limit > 0;
                    for (std::int32_t row = 0; row < batch_size && tree16_host_possible; ++row) {
                        const std::int64_t frontier =
                            state.host_ingress.execution_frontiers[static_cast<std::size_t>(row)];
                        if (frontier < 0 || frontier + verify_width > limit) {
                            tree16_host_possible = false;
                        }
                    }
                }
                facts.env_on = tree16_host_possible;
            }
            if (facts.plan_fits) {
                // T16 task-87: a trimmed frame (columns W < width) is accepted only on an opt-in
                // trim round (trim env + EV + CAL, single row). Every other mismatch and every
                // non-trim / batch > 1 round keeps the existing frame.columns == width contract.
                const bool tree16_trim_round =
                    strata::spec::df2_tree16_trim_enabled() &&
                    strata::spec::df2_tree16_ev_enabled() &&
                    strata::spec::df2_tree16_cal_enabled();
                for (std::int32_t row = 0; row < batch_size; ++row) {
                    // The tree verifier always evaluates the full `width` node rectangle and
                    // df2_tree16_accept_greedy may license up to `width` tokens (root + width-1
                    // accepted drafts), while the chain path clamps drafts to `extent`. A round
                    // whose proposal extent is below the full draft window (warmup max_tokens=4,
                    // tail of a request near its token budget, or a frontier close to capacity)
                    // must therefore stay on the chain verifier: accepting more than `extent`
                    // would exceed both the request budget and decode's row-metadata contract.
                    if (static_cast<std::uint32_t>(state.host_ingress
                                                       .proposal_extents[static_cast<std::size_t>(row)]) +
                            1U != static_cast<std::uint32_t>(width)) {
                        facts.plan_fits = false;
                        break;
                    }
                    const int lane = state.host_ingress.active_lanes[static_cast<std::size_t>(row)];
                    if (lane < 0 || lane >= ninfer::dflash2::PackDrafter::kMaxSequences) {
                        facts.plan_fits = false;
                        break;
                    }
                    tree_frames[static_cast<std::size_t>(row)] =
                        tree_drafter->tree16_verify_frame(lane);
                    if (!tree16_frame_columns_allowed(
                            tree_frames[static_cast<std::size_t>(row)].columns, width,
                            tree16_trim_round, batch_size) ||
                        tree_frames[static_cast<std::size_t>(row)].ids == nullptr ||
                        tree_frames[static_cast<std::size_t>(row)].parent == nullptr) {
                        facts.plan_fits = false;
                        break;
                    }
                }
                // T16 task-78: enqueue every row's valid_nodes readback and synchronize once.
                // The values feed the QSA subset check below and (reused, without a second
                // device read) the tree verify setup's tree_live_host clamp. Only tree-eligible
                // rounds (facts.env_on) pay this readback; chain rounds keep the old zero array.
                if (facts.plan_fits && facts.env_on) {
                    const cudaStream_t stream = state.execution.device.stream;
                    for (std::int32_t row = 0; row < batch_size; ++row) {
                        CUDA_CHECK(cudaMemcpyAsync(
                            &tree_live_pre[static_cast<std::size_t>(row)],
                            tree_frames[static_cast<std::size_t>(row)].valid_nodes,
                            sizeof(std::int32_t), cudaMemcpyDeviceToHost, stream));
                    }
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                }
            }
            if (facts.indexed_attention_present) {
                // T16 task-55/56 QSA dense-equivalent subset: only when every row's visible prefix
                // (frontier + live T) fits the QSA selection cap (selection_blocks * 4 tokens) does
                // the indexer select all blocks, making the tree-masked dense-equivalent attention
                // mathematically equal to the chain sparse attention. Longer prefixes stay chain.
                const int selection_blocks =
                    tree_text.indexer.has_value()
                        ? static_cast<int>(tree_text.indexer->selection_blocks())
                        : 0;
                const bool subset_ok =
                    facts.plan_fits &&
                    tree16_qsa_dense_subset_supported(
                        state.host_ingress.execution_frontiers.data(), tree_live_pre.data(),
                        batch_size, selection_blocks);
                facts.indexed_tree_supported = facts.indexed_tree_supported && subset_ok;
            }
            const Tree16RoundReadiness tree_ready =
                tree16_round_readiness(facts, tree_plan, tree_headroom);
            if (tree_ready.active) {
                const std::uint64_t tree_half_bytes =
                    static_cast<std::uint64_t>(width) * static_cast<std::uint64_t>(tree_head_dim) *
                    static_cast<std::uint64_t>(tree_kv_heads) * 2u;
                tree_kv_layer_stride_bytes = static_cast<std::size_t>(2u * tree_half_bytes);
                std::string tree_err;
                const bool scratch_ok = tree_drafter->ensure_tree16_scratch(
                    ninfer::dflash2::PackDrafter::kMaxSequences, width, tree_layers,
                    tree_plan.total_scratch_bytes, tree_plan.kv_offset_bytes,
                    static_cast<std::uint64_t>(tree_kv_layer_stride_bytes),
                    state.execution.device.stream, tree_err);
                if (!scratch_ok) {
                    static std::atomic<bool> tree_scratch_warned{false};
                    if (!tree_scratch_warned.exchange(true)) {
                        std::fprintf(stderr,
                                     "[tree16] scratch allocation failed (%s); chain verify remains\n",
                                     tree_err.c_str());
                        std::fflush(stderr);
                    }
                } else {
                    const auto tree_scratch = tree_drafter->tree16_scratch();
                    const cudaStream_t stream = state.execution.device.stream;
                    // T16 task-87: the verify rectangle width W for the active tree round. Only a
                    // single-row trimmed frame can differ from width (frame.columns = T = W); every
                    // other active tree round stages the full width columns (EV inert tail or no EV).
                    tree_verify_width = (batch_size == 1 && !tree_frames.empty())
                                            ? tree_frames[0].columns
                                            : width;
                    tree_forward_rows.resize(static_cast<std::size_t>(batch_size));
                    tree_accept_rows.resize(static_cast<std::size_t>(batch_size));
                    tree_live_host.resize(static_cast<std::size_t>(batch_size));
                    tree_parents_host.resize(static_cast<std::size_t>(batch_size) *
                                             static_cast<std::size_t>(tree_verify_width));
                    tree_gdn_scratch.resize(static_cast<std::size_t>(batch_size));
                    tree_gdn_state_copies = tree_gdn_geometry.valid ? tree_plan.state_copies : 0;
                    // T16 task-78: batch the per-row parent-plan readback into one synchronize.
                    // valid_nodes was already read (and synchronized) into tree_live_pre by the
                    // pre-gate above, so the setup reuses it instead of a second device read.
                    for (std::int32_t row = 0; row < batch_size; ++row) {
                        const ninfer::dflash2::Tree16VerifyFrameView& view =
                            tree_frames[static_cast<std::size_t>(row)];
                        CUDA_CHECK(cudaMemcpyAsync(
                            tree_parents_host.data() +
                                static_cast<std::size_t>(row) * tree_verify_width,
                            view.parent,
                            static_cast<std::size_t>(tree_verify_width) * sizeof(std::int32_t),
                            cudaMemcpyDeviceToHost, stream));
                    }
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    for (std::int32_t row = 0; row < batch_size; ++row) {
                        const int lane =
                            state.host_ingress.active_lanes[static_cast<std::size_t>(row)];
                        const ninfer::dflash2::Tree16VerifyFrameView& view =
                            tree_frames[static_cast<std::size_t>(row)];
                        std::int32_t live = tree_live_pre[static_cast<std::size_t>(row)];
                        if (live < 1 || live > tree_verify_width) { live = tree_verify_width; }
                        tree_live_host[static_cast<std::size_t>(row)] = live;
                        // T16 task-86: only when EV is on and this lane's tree verify really runs
                        // (readiness active + scratch granted), record the staged live width T so
                        // decode.cpp can feed the round's measured time + accepted count to
                        // Tree16EvSelector::observe(). Host-only; chain rounds record nothing.
                        tree16_ev_note_tree_round(lane, live);
                        // The tree frame replaces the chain rectangle for this row.
                        CUDA_CHECK(cudaMemcpyAsync(
                            static_cast<std::int32_t*>(verify_ids.data) +
                                static_cast<std::size_t>(row) * width,
                            view.ids,
                            static_cast<std::size_t>(tree_verify_width) * sizeof(std::int32_t),
                            cudaMemcpyDeviceToDevice, stream));
                        CUDA_CHECK(cudaMemcpyAsync(
                            static_cast<std::int32_t*>(target_positions.data) +
                                static_cast<std::size_t>(row) * width,
                            view.cache_positions,
                            static_cast<std::size_t>(tree_verify_width) * sizeof(std::int32_t),
                            cudaMemcpyDeviceToDevice, stream));
                        CUDA_CHECK(cudaMemcpyAsync(
                            static_cast<std::int32_t*>(target_rope.data) +
                                static_cast<std::size_t>(row) * width,
                            view.rope_positions,
                            static_cast<std::size_t>(tree_verify_width) * sizeof(std::int32_t),
                            cudaMemcpyDeviceToDevice, stream));
                        CUDA_CHECK(cudaMemcpyAsync(
                            static_cast<std::int32_t*>(valid_columns.data) + row,
                            &tree_live_host[static_cast<std::size_t>(row)], sizeof(std::int32_t),
                            cudaMemcpyHostToDevice, stream));
                        auto* row_base = static_cast<std::uint8_t*>(tree_scratch.base) +
                                         static_cast<std::size_t>(lane) * tree_scratch.lane_bytes;
                        auto* kv_k = row_base + tree_plan.kv_offset_bytes;
                        auto* kv_v = kv_k + tree_half_bytes;
                        tree_gdn_scratch[static_cast<std::size_t>(row)] =
                            row_base + tree_plan.gdn_offset_bytes;
                        tree_forward_rows[static_cast<std::size_t>(row)] = {
                            view.ids,       view.cache_positions, view.rope_positions,
                            view.visible,   view.valid_nodes,     kv_k,
                            kv_v,           tree_verify_width,    live};
                        tree_accept_rows[static_cast<std::size_t>(row)] = {view.ids, view.parent};
                    }
                }
            }
        }
        {
            nvtx::ScopedRange target_range(nvtx::Name::DecodeDFlashTarget, nvtx::Category::DFlash,
                                           static_cast<std::uint64_t>(width) * batch_size);
            // T16 task-87: trimmed verify-rectangle views (batch == 1, active tree round, W = T).
            // For every non-trim round these aliases are the full-width tensors unchanged. For a
            // trim round the leading W columns of the single row are contiguous views (size-1 dims
            // keep the capacity stride, which Tensor::is_contiguous ignores), so target verify,
            // acceptance and all tree commits run with W columns while the round buffers and host
            // egress keep their width = k + 1 layout.
            const std::int32_t tree_columns = tree_verify_width;
            const bool tree_trim_active = !tree_forward_rows.empty() && tree_columns < width;
            Tensor verify_ids_rect =
                tree_trim_active ? verify_ids.slice(0, 0, tree_columns) : verify_ids;
            Tensor target_positions_rect =
                tree_trim_active ? target_positions.slice(0, 0, tree_columns) : target_positions;
            Tensor target_rope_rect =
                tree_trim_active ? target_rope.slice(0, 0, tree_columns) : target_rope;
            Tensor target_hidden_rect =
                tree_trim_active ? target_hidden.slice(1, 0, tree_columns) : target_hidden;
            Tensor target_logits_rect =
                tree_trim_active ? target_logits.slice(1, 0, tree_columns) : target_logits;
            Tensor target_tokens_rect =
                tree_trim_active ? target_tokens.slice(0, 0, tree_columns) : target_tokens;
            Tensor licensed_tokens_rect =
                tree_trim_active ? licensed_tokens.slice(0, 0, tree_columns) : licensed_tokens;
            // Host valid-columns mirror: trim rounds advertise W for row 0 (device valid_columns is
            // H2D'd with live = W above, which the eager PLE/QSA paths read). The mirror is only
            // consumed by the captured QSA host-metadata branch (trim rounds are eager), but keep it
            // consistent with the trimmed rectangle.
            std::vector<std::int32_t> host_verify_valid_rect;
            std::span<const std::int32_t> host_valid_span(host_verify_valid);
            if (tree_trim_active) {
                host_verify_valid_rect = host_verify_valid;
                if (!host_verify_valid_rect.empty()) {
                    host_verify_valid_rect[0] = tree_columns;
                }
                host_valid_span = std::span<const std::int32_t>(host_verify_valid_rect);
            }
            TargetVerifyFrameView verify{
                .ids                     = verify_ids_rect,
                .cache_positions         = target_positions_rect,
                .rope_positions          = target_rope_rect,
                .valid_columns           = valid_columns,
                .kv_table_rows           = text_rows,
                .state_source_slots      = state_sources,
                .state_destination_slots = state_destinations,
                .target_hidden           = target_hidden_rect,
                .target_logits           = target_logits_rect,
                .target_tokens           = target_tokens_rect,
                .drafts                  = drafts,
                .current_extents         = extents,
                .candidate_ids           = frame.candidate_ids.data
                                               ? frame.candidate_ids.slice(2, 0, batch_size)
                                               : Tensor{},
                .proposal_q =
                    frame.proposal_q.data ? frame.proposal_q.slice(2, 0, batch_size) : Tensor{},
                .frontiers       = frontiers,
                .anchors         = anchors,
                .licensed_tokens = licensed_tokens_rect,
                .licensed_counts = licensed_counts,
                .accepted_drafts = accepted,
                .selected_hidden = selected_hidden,
                .ple_slots = std::span<const std::int32_t>(state.host_ingress.ple_slots.data(),
                                                          static_cast<std::size_t>(batch_size)),
                .replay_records  = state.execution.replay_records,
                .sampling        = frame.sampling,
                // The verify rectangle argmaxes under these bitmaps, so a constrained request's
                // bonus column cannot commit a token its grammar forbids. Every row is bound; an
                // unconstrained one carries all ones (see MtpDecodeIngress::verify_masks).
                .row_masks      = std::span<const ops::SamplingMask>(
                    state.host_ingress.verify_masks.data(), static_cast<std::size_t>(batch_size)),
            .mask_positions = static_cast<std::int32_t>(k) + 1,
            .feature_sink    = &sink,
            .host_cache_positions = host_verify_positions,
            .host_valid_columns   = host_valid_span,
            .host_table_rows      = host_verify_rows,
            .loop_cd_flags        = &loop_cd_flags,
            .tree_rows            = std::span<const Tree16AcceptRow>(tree_accept_rows),
            .tree_forward         = std::span<const Tree16VerifyRow>(tree_forward_rows),
            .tree_kv_layer_stride_bytes = tree_kv_layer_stride_bytes,
            .tree_parents_host    = tree_parents_host.empty() ? nullptr : tree_parents_host.data(),
            .tree_live_nodes_host = tree_live_host.empty() ? nullptr : tree_live_host.data(),
            .tree_state_source_slots_host = state.host_ingress.state_source_slots.data(),
            .tree_state_destination_slots_host = state.host_ingress.state_destination_slots.data(),
            .tree_gdn_scratch = tree_gdn_scratch.empty() ? nullptr : tree_gdn_scratch.data(),
            .tree_gdn_state_copies = tree_gdn_state_copies,
        };
            if (std::getenv("NINFER_DFLASH_TRACE") != nullptr) {
                std::fprintf(stderr, "[dfl] verify phase finish batch=%d k=%d lanes=%d,%d\n",
                             batch_size, k, state.host_ingress.ple_slots[0],
                             state.host_ingress.ple_slots[1]);
                std::fflush(stderr);
            }
            target_verify_forward(state.execution, card, verify, target_envelope);
            if (timing) CUDA_CHECK(cudaEventRecord(timer.end, state.execution.device.stream));
            if (std::getenv("NINFER_DFLASH_TRACE") != nullptr) {
                std::fprintf(stderr, "[dfl] verify forward done\n");
                std::fflush(stderr);
            }
            if (std::getenv("NINFER_DFLASH_TRACE") != nullptr) {
                std::fprintf(stderr, "[dfl] accept phase\n");
                std::fflush(stderr);
            }
            if (timing) CUDA_CHECK(cudaEventRecord(timer.accept_begin, state.execution.device.stream));
        target_accept(state.execution, state.continuation_hidden_store, verify,
                      state.continuation_hidden_slot_stride_bytes);
            if (!tree_forward_rows.empty()) {
                // T16: accepted-path KV commit from the lane's VRAM scratch into the persistent BF16
                // paged KV. Recompute the greedy path (idempotent with target_accept) and copy only
                // the path columns to the contiguous positions base..base+a per row/layer.
                const cudaStream_t stream = state.execution.device.stream;
                const auto& tree_text = state.execution.parameters.model.config().text;
                const int tree_head_dim =
                    static_cast<int>(dimension(tree_text.attention->head_dim));
                const int tree_kv_heads =
                    static_cast<int>(dimension(tree_text.attention->num_key_value_heads));
                const int tree_layers = static_cast<int>(tree_text.num_hidden_layers);
                // T16 task-66: streamed QSA accept uses the stream helper (K/V into stream host
                // authority + device-slot write-through, stream leaf/coarse index + tail) instead
                // of the paged KV/index-tail commits; `batch_layer_view` throws in streamed mode.
                const QsaStreamRuntime* tree_qsa_stream_const =
                    state.text_cache.qsa_stream_runtime();
                QsaStreamRuntime* tree_qsa_stream =
                    const_cast<QsaStreamRuntime*>(tree_qsa_stream_const);
                const bool tree_streamed =
                    tree_qsa_stream != nullptr && tree_qsa_stream->enabled();
                std::vector<void*> tree_qsa_k_rows;
                std::vector<void*> tree_qsa_v_rows;
                if (std::getenv("NINFER_DF2_TREE16_PROBE") != nullptr) {
                    std::fprintf(stderr,
                                 "[tree16] layer counts linear=%u indexed=%u full=%u total=%d "
                                 "tree_gdn_commit_round=%d\n",
                                 tree_text.linear_attention_layers,
                                 tree_text.indexed_attention_layers,
                                 tree_text.full_attention_layers, tree_layers,
                                 tree_gdn_commit_round ? 1 : 0);
                    std::fflush(stderr);
                }
                // T16 task-87: the accepted-path recompute, commits and QSA/GDN strides all use
                // the round's verify rectangle width tree_columns (W = T on a trim round, width
                // otherwise); the host egress tokens stay in their width-strided row layout (for
                // the single trimmed row the row-0 offset is 0, so the W tokens land at [0, W)).
                Tensor tree_path =
                    state.execution.work.alloc(DType::I32, {tree_columns, batch_size});
                Tensor tree_emitted =
                    state.execution.work.alloc(DType::I32, {tree_columns, batch_size});
                const auto* tree_targets =
                    static_cast<const std::int32_t*>(target_tokens_rect.data);
                for (std::int32_t row = 0; row < batch_size; ++row) {
                    strata::kernels::df2_tree16_accept_greedy(
                        tree_accept_rows[static_cast<std::size_t>(row)].ids,
                        tree_accept_rows[static_cast<std::size_t>(row)].parent,
                        tree_targets + static_cast<std::size_t>(row) * tree_columns, tree_columns,
                        tree_columns,
                        static_cast<std::int32_t*>(tree_path.data) +
                            static_cast<std::size_t>(row) * tree_columns,
                        static_cast<std::int32_t*>(tree_emitted.data) +
                            static_cast<std::size_t>(row) * tree_columns,
                        static_cast<std::int32_t*>(accepted.data) + row,
                        static_cast<std::int32_t*>(licensed_counts.data) + row,
                        static_cast<std::int32_t*>(licensed_tokens_rect.data) +
                            static_cast<std::size_t>(row) * tree_columns,
                        stream);
                }
                if (std::getenv("NINFER_DF2_TREE16_PROBE") != nullptr) {
                    std::array<std::int32_t, ninfer::dflash2::PackDrafter::kMaxSequences>
                        probe_counts{};
                    std::array<std::int32_t,
                               ninfer::dflash2::PackDrafter::kMaxSequences * 16>
                        probe_paths{};
                    std::array<std::int32_t,
                               ninfer::dflash2::PackDrafter::kMaxSequences * 16>
                        probe_emitted{};
                    CUDA_CHECK(cudaMemcpyAsync(probe_counts.data(), licensed_counts.data,
                                               static_cast<std::size_t>(batch_size) *
                                                   sizeof(std::int32_t),
                                               cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaMemcpyAsync(
                        probe_paths.data(), tree_path.data,
                        static_cast<std::size_t>(tree_columns) *
                            static_cast<std::size_t>(batch_size) * sizeof(std::int32_t),
                        cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaMemcpyAsync(
                        probe_emitted.data(), tree_emitted.data,
                        static_cast<std::size_t>(tree_columns) *
                            static_cast<std::size_t>(batch_size) * sizeof(std::int32_t),
                        cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    for (std::int32_t row = 0; row < batch_size; ++row) {
                        std::fprintf(stderr, "[tree16] accept row=%d count=%d path=", row,
                                     probe_counts[static_cast<std::size_t>(row)]);
                        for (std::int32_t k = 0;
                             k < probe_counts[static_cast<std::size_t>(row)] &&
                             k < tree_columns;
                             ++k) {
                            std::fprintf(stderr, "%s%d",
                                         k == 0 ? "" : ",",
                                         probe_paths[static_cast<std::size_t>(row) * tree_columns +
                                                     k]);
                        }
                        std::fprintf(stderr, " tokens=");
                        for (std::int32_t k = 0;
                             k < probe_counts[static_cast<std::size_t>(row)] &&
                             k < tree_columns;
                             ++k) {
                            std::fprintf(stderr, "%s%d",
                                         k == 0 ? "" : ",",
                                         probe_emitted[static_cast<std::size_t>(row) * tree_columns +
                                                       k]);
                        }
                        std::fprintf(stderr, "\n");
                    }
                    std::fflush(stderr);
                }
                if (!tree_streamed) {
                    // T16 task-64: indexed layers with non-BF16 (rk4v4) paged KV are committed once
                    // per layer for the whole batch through the QSA tree helper (staged cells copied
                    // verbatim into persistent rk4v4 pages at the accepted path positions); the raw
                    // BF16 copy kernel below does not apply to them.
                    int qsa_compact = 0;
                    for (int layer = 0; layer < tree_layers; ++layer) {
                        const bool has_types =
                            layer < static_cast<int>(tree_text.layer_types.size());
                        if (has_types &&
                            tree_text.layer_types[static_cast<std::size_t>(layer)] ==
                                MixerKind::LinearAttention) {
                            continue;
                        }
                        const int compact = qsa_compact++;
                        if (!has_types ||
                            tree_text.layer_types[static_cast<std::size_t>(layer)] !=
                                MixerKind::IndexedAttention) {
                            continue;
                        }
                        const auto cache = state.text_cache.batch_layer_view(
                            static_cast<std::uint32_t>(compact));
                        if (cache.storage == KvCacheStorage::BFloat16) { continue; }
                        if constexpr (ninfer::ops::detail::qsa::qsa_tree16_rk4v4_device_ready) {
                            ninfer::ops::detail::qsa::QsaTree16CommitKvArgs args;
                            args.layer = compact;
                            args.path = static_cast<const std::int32_t*>(tree_path.data);
                            args.licensed_counts =
                                static_cast<const std::int32_t*>(licensed_counts.data);
                            args.table_rows = static_cast<const std::int32_t*>(text_rows.data);
                            args.cache = cache;
                            if (!ninfer::ops::detail::qsa::qsa_tree16_commit_kv(args, stream)) {
                                throw std::logic_error(
                                    "tree target accept: QSA rk4v4 KV commit failed");
                            }
                        } else {
                            throw std::logic_error(
                                "tree target accept: rk4v4 QSA tree commit is not enabled");
                        }
                    }
                }
                for (std::int32_t row = 0; row < batch_size; ++row) {
                    const Tree16VerifyRow& tr = tree_forward_rows[static_cast<std::size_t>(row)];
                    const auto* table_row =
                        static_cast<const std::int32_t*>(text_rows.data) + row;
                    int compact_attention = 0;
                    for (int layer = 0; layer < tree_layers; ++layer) {
                        if (layer < static_cast<int>(tree_text.layer_types.size()) &&
                            tree_text.layer_types[static_cast<std::size_t>(layer)] ==
                                MixerKind::LinearAttention) {
                            continue;
                        }
                        const int compact = compact_attention++;
                        const bool indexed_layer =
                            layer < static_cast<int>(tree_text.layer_types.size()) &&
                            tree_text.layer_types[static_cast<std::size_t>(layer)] ==
                                MixerKind::IndexedAttention;
                        if (tree_streamed && indexed_layer) {
                            // Streamed indexed layers are committed once per layer by
                            // qsa_stream_tree_commit below (no paged KV planes exist here).
                            continue;
                        }
                        const auto cache = state.text_cache.batch_layer_view(
                            static_cast<std::uint32_t>(compact));
                        if (indexed_layer && cache.storage != KvCacheStorage::BFloat16) {
                            // Non-BF16 (rk4v4) indexed layers were already committed once per layer
                            // for the whole batch by the hoisted QSA loop above.
                            continue;
                        }
                        auto* k_scratch = static_cast<std::uint8_t*>(tr.kv_k) +
                                          static_cast<std::size_t>(compact) *
                                              tree_kv_layer_stride_bytes;
                        auto* v_scratch = static_cast<std::uint8_t*>(tr.kv_v) +
                                          static_cast<std::size_t>(compact) *
                                              tree_kv_layer_stride_bytes;
                        strata::kernels::df2_tree16_commit_kv_bf16(
                            k_scratch, v_scratch, cache.k_pages.data, cache.v_pages.data,
                            static_cast<const std::int32_t*>(cache.block_tables.data), table_row,
                            static_cast<const std::int32_t*>(tree_path.data) +
                                static_cast<std::size_t>(row) * tree_columns,
                            static_cast<const std::int32_t*>(licensed_counts.data) + row,
                            tr.cache_positions, tree_head_dim, tree_kv_heads, tree_columns, 1,
                            cache.block_tables.ne[0], stream);
                    }
                }
                if (tree_text.linear_attention_layers != 0) {
                    // T16 GDN per-node accept commit (task-50): fold the accepted path's records
                    // through every GDN layer from each row's source slot into its destination
                    // StateImage slot. Eager-only: the licensed counts are read back to the host.
                    if (state.execution.replay_records == nullptr) {
                        throw std::logic_error("tree target accept has no ReplaySSM record planes");
                    }
                    std::array<std::int32_t, ninfer::dflash2::PackDrafter::kMaxSequences>
                        host_counts{};
                    CUDA_CHECK(cudaMemcpyAsync(
                        host_counts.data(), licensed_counts.data,
                        static_cast<std::size_t>(batch_size) * sizeof(std::int32_t),
                        cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    std::array<Tree16GdnCommitRow, ninfer::dflash2::PackDrafter::kMaxSequences>
                        commit_rows{};
                    for (std::int32_t row = 0; row < batch_size; ++row) {
                        commit_rows[static_cast<std::size_t>(row)] = {
                            state.host_ingress.state_source_slots[static_cast<std::size_t>(row)],
                            state.host_ingress
                                .state_destination_slots[static_cast<std::size_t>(row)],
                            static_cast<const std::int32_t*>(tree_path.data) +
                                static_cast<std::size_t>(row) * tree_columns,
                            host_counts[static_cast<std::size_t>(row)]};
                    }
                    tree16_gdn_commit_path(state.execution.linear_attention,
                                           *state.execution.replay_records, commit_rows.data(),
                                           batch_size, stream);
                    tree_gdn_commit_round = true;
                }
                // T16 task-55/56 QSA accept: index-leaf + raw-tail commit along the accepted path,
                // once per indexed layer (global compact attention ordinal == qsa_mix's fidx). KV
                // for indexed layers is already committed by the loop above. `if constexpr` keeps
                // the call out of the binary while qsa_tree16_device_ready is false.
                if constexpr (ninfer::ops::detail::qsa::qsa_tree16_device_ready) {
                    if (!tree_streamed && tree_text.indexed_attention_layers != 0) {
                        int qsa_compact = 0;
                        for (int layer = 0; layer < tree_layers; ++layer) {
                            const bool has_types =
                                layer < static_cast<int>(tree_text.layer_types.size());
                            if (has_types &&
                                tree_text.layer_types[static_cast<std::size_t>(layer)] ==
                                    MixerKind::LinearAttention) {
                                continue;
                            }
                            const int compact = qsa_compact++;
                            if (has_types &&
                                tree_text.layer_types[static_cast<std::size_t>(layer)] !=
                                    MixerKind::IndexedAttention) {
                                continue;
                            }
                            const auto cache = state.text_cache.batch_layer_view(
                                static_cast<std::uint32_t>(compact));
                            const auto slot = state.text_cache.qsa_tail_layer(
                                static_cast<std::uint32_t>(compact));
                            ninfer::ops::detail::qsa::QsaTree16CommitIndexTailArgs args;
                            args.layer = compact;
                            args.path = static_cast<const std::int32_t*>(tree_path.data);
                            args.licensed_counts =
                                static_cast<const std::int32_t*>(licensed_counts.data);
                            args.table_rows = static_cast<const std::int32_t*>(text_rows.data);
                            args.index = {state.text_cache.qsa_index_layer(
                                              static_cast<std::uint32_t>(compact)),
                                          cache.block_tables};
                            args.before = {slot.raw_keys, slot.first_rope, state_sources};
                            args.after = {slot.raw_keys, slot.first_rope, state_destinations};
                            if (!ninfer::ops::detail::qsa::qsa_tree16_commit_index_tail(args,
                                                                                        stream)) {
                                throw std::logic_error(
                                    "tree target accept: QSA index/tail commit failed");
                            }
                        }
                    }
                }
                if (tree_streamed && tree_text.indexed_attention_layers != 0) {
                    // T16 task-66: streamed QSA accept commit, once per indexed layer (full batch).
                    // Commits the accepted path's K/V into the stream host authority (+ device-slot
                    // write-through), stream leaf/coarse index planes and the persistent tail.
                    int stream_compact = 0;
                    for (int layer = 0; layer < tree_layers; ++layer) {
                        const bool has_types =
                            layer < static_cast<int>(tree_text.layer_types.size());
                        if (has_types &&
                            tree_text.layer_types[static_cast<std::size_t>(layer)] ==
                                MixerKind::LinearAttention) {
                            continue;
                        }
                        const int compact = stream_compact++;
                        if (has_types &&
                            tree_text.layer_types[static_cast<std::size_t>(layer)] !=
                                MixerKind::IndexedAttention) {
                            continue;
                        }
                        const auto slot = state.text_cache.qsa_tail_layer(
                            static_cast<std::uint32_t>(compact));
                        QsaStreamTreeCommitArgs args;
                        args.path = static_cast<const std::int32_t*>(tree_path.data);
                        args.licensed_counts =
                            static_cast<const std::int32_t*>(licensed_counts.data);
                        args.table_rows = static_cast<const std::int32_t*>(text_rows.data);
                        args.columns = tree_columns;
                        if (state.text_cache.storage() == KvCacheStorage::BFloat16) {
                            tree_qsa_k_rows.resize(static_cast<std::size_t>(batch_size));
                            tree_qsa_v_rows.resize(static_cast<std::size_t>(batch_size));
                            for (std::int32_t row = 0; row < batch_size; ++row) {
                                const Tree16VerifyRow& tr =
                                    tree_forward_rows[static_cast<std::size_t>(row)];
                                tree_qsa_k_rows[static_cast<std::size_t>(row)] =
                                    static_cast<std::uint8_t*>(tr.kv_k) +
                                    static_cast<std::size_t>(compact) *
                                        tree_kv_layer_stride_bytes;
                                tree_qsa_v_rows[static_cast<std::size_t>(row)] =
                                    static_cast<std::uint8_t*>(tr.kv_v) +
                                    static_cast<std::size_t>(compact) *
                                        tree_kv_layer_stride_bytes;
                            }
                            args.kv_k_rows = tree_qsa_k_rows.data();
                            args.kv_v_rows = tree_qsa_v_rows.data();
                            args.kv_layer_stride_bytes = tree_kv_layer_stride_bytes;
                        }
                        args.before = {slot.raw_keys, slot.first_rope, state_sources};
                        args.after = {slot.raw_keys, slot.first_rope, state_destinations};
                        if (!qsa_stream_tree_commit(*tree_qsa_stream, compact, args, stream)) {
                            throw std::logic_error(
                                "tree target accept: QSA streamed KV/index/tail commit failed");
                        }
                    }
                }
            }
            if (timing) {
                CUDA_CHECK(cudaEventRecord(timer.accept_end, state.execution.device.stream));
                CUDA_CHECK(cudaEventSynchronize(timer.accept_end));
                float draft_ms = 0.0F, verify_ms = 0.0F, accept_ms = 0.0F;
                // begin/split/end belong to this round's forward pass, which is upstream of this
                // accept on the same stream, so all three are already complete here.
                CUDA_CHECK(cudaEventElapsedTime(&draft_ms, timer.begin, timer.split));
                CUDA_CHECK(cudaEventElapsedTime(&verify_ms, timer.split, timer.end));
                CUDA_CHECK(cudaEventElapsedTime(&accept_ms, timer.accept_begin, timer.accept_end));
                std::fprintf(timer.file, "%llu,%u,%d,%d,%.3f,%.3f,%.3f\n",
                             static_cast<unsigned long long>(timer.round), k, batch_size,
                             static_cast<std::int32_t>(width), double(draft_ms), double(verify_ms),
                             double(accept_ms));
                std::fflush(timer.file);
                pack_subphase_timing().finish();
                ++timer.round;
            }
            if (std::getenv("NINFER_DFLASH_TRACE") != nullptr) {
                std::fprintf(stderr, "[dfl] accept done\n");
                std::fflush(stderr);
            }
        }
        // NINFER_DFLASH2_DUMP=<path>: one line per (round, draft column) with what the draft
        // proposed at that column and what the target's own logits at the same position say, so
        // "the draft is wrong", "the selector is wrong" and "column j is worse than column 0" can be
        // told apart without guessing. Column i of the verify rectangle predicts the token draft i
        // has to guess, so the comparison at column i is exactly the acceptance test for that
        // column. Only a pass that is not being captured may read these back (the copies need the
        // stream to drain), so the switch is eager-only: a captured round runs exactly as before.
        if (!capturing && frame.candidate_ids.data != nullptr) {
            if (const char* dump = std::getenv("NINFER_DFLASH2_DUMP")) {
                constexpr std::int32_t kCandidates = 16;
                constexpr std::int32_t kTop        = 16;
                cudaStream_t s                     = state.execution.device.stream;
                static std::FILE* file = std::fopen(dump, "wb");
                if (file != nullptr) {
                    static std::atomic<std::uint64_t> steps{0};
                    const std::uint64_t step = steps.fetch_add(1);
                    // NINFER_DFLASH2_EDGE_DUMP=<path>: the selector's own scores, which no other dump
                    // carries - ids alone cannot price a branch, because "the right token was rank 3 in
                    // this column" says nothing about how many tokens a tree would have to verify to
                    // keep it. The k=7 window takes the lattice route, so all sixteen predecessor rows
                    // exist and a tree can be priced offline instead of guessed. One line per (column,
                    // predecessor rank): step, column, rank, target argmax, 16 ids, 16 scores. Empty
                    // when the probe is off or the round ran a short direct-route window.
                    const char* edge_path       = std::getenv("NINFER_DFLASH2_EDGE_DUMP");
                    static std::FILE* edge_file = edge_path != nullptr ? std::fopen(edge_path, "wb")
                                                                       : nullptr;
                    std::int32_t probe_columns  = 0;
                    std::int32_t probe_batch    = 0;
                    const float* probe_scores =
                        edge_file != nullptr
                            ? ops::candidate_selector_edge_probe(probe_columns, probe_batch)
                            : nullptr;
                    const auto vocab         = dimension(
                        state.execution.parameters.model.config().text.vocab_size);
                    const std::size_t words = static_cast<std::size_t>(vocab);
                    std::int32_t anchor     = 0;
                    core::copy_bytes(&anchor, frame.anchors.data, sizeof(anchor),
                                     core::TransferDirection::DeviceToHost, s);
                    // The target publishes BF16 logits; widen them here instead of reading the bit
                    // patterns as floats.
                    std::vector<std::uint16_t> raw(words);
                    std::vector<float> logits(words);
                    std::vector<std::int32_t> order(words);
                    std::vector<std::int32_t> candidates(static_cast<std::size_t>(kCandidates));
                    for (std::int32_t column = 0; column <= static_cast<std::int32_t>(k); ++column) {
                        // The last rectangle column has no proposal of its own (candidate_ids holds
                        // one per draft), but its target distribution is still the only way to see
                        // what a short extent does to a column the anchor does not border.
                        const bool has_candidates = column < static_cast<std::int32_t>(k);
                        const Tensor candidate_column = has_candidates
                                                            ? frame.candidate_ids.slice(1, column, 1)
                                                                  .slice(2, 0, 1)
                                                                  .view({kCandidates})
                                                            : Tensor{};
                        const Tensor target_column = frame.target_logits.slice(1, column, 1)
                                                         .slice(2, 0, 1)
                                                         .view({vocab});
                        std::int32_t selected = 0;
                        if (has_candidates) {
                            core::copy_bytes(candidates.data(), candidate_column.data,
                                             candidates.size() * sizeof(std::int32_t),
                                             core::TransferDirection::DeviceToHost, s);
                        } else {
                            std::fill(candidates.begin(), candidates.end(), -1);
                        }
                        // The selector's own pick for this column (not just the first candidate):
                        // selector_hit is pick == target argmax, topk_recall is argmax inside the
                        // column's sixteen candidates. They separate "the edge score ranks the right
                        // token badly" from "the right token was never a candidate".
                        core::copy_bytes(raw.data(), target_column.data,
                                         raw.size() * sizeof(std::uint16_t),
                                         core::TransferDirection::DeviceToHost, s);
                        if (column == 0) {
                            const Tensor draft_step =
                                frame.draft_tokens.slice(1, 0, 1).slice(0, 0, 1);
                            core::copy_bytes(&selected, draft_step.data, sizeof(selected),
                                             core::TransferDirection::DeviceToHost, s);
                        }
                        CUDA_CHECK(cudaStreamSynchronize(s));
                        for (std::size_t i = 0; i < words; ++i) {
                            const std::uint32_t bits = static_cast<std::uint32_t>(raw[i]) << 16U;
                            std::memcpy(&logits[i], &bits, sizeof(float));
                        }
                        std::iota(order.begin(), order.end(), 0);
                        std::nth_element(order.begin(), order.begin() + kTop, order.end(),
                                         [&](std::int32_t lhs, std::int32_t rhs) {
                                             return logits[static_cast<std::size_t>(lhs)] >
                                                    logits[static_cast<std::size_t>(rhs)];
                                         });
                        // `order` stays full length: shrinking it to kTop made every column after the
                        // first sort tokens 0..15 only, so argmax, top-16 and overlap described a
                        // sixteen-token vocabulary from column 1 on. The top-k copy is what is read.
                        std::vector<std::int32_t> top(order.begin(), order.begin() + kTop);
                        std::sort(top.begin(), top.end(),
                                  [&](std::int32_t lhs, std::int32_t rhs) {
                                      return logits[static_cast<std::size_t>(lhs)] >
                                             logits[static_cast<std::size_t>(rhs)];
                                  });
                        const std::int32_t argmax = top.front();
                        int overlap               = -1;
                        int hit                   = -1;
                        if (has_candidates) {
                            overlap = 0;
                            for (std::int32_t id : candidates) {
                                overlap += std::find(top.begin(), top.end(), id) != top.end()
                                               ? 1
                                               : 0;
                            }
                            hit = std::find(top.begin(), top.end(), candidates.front()) != top.end()
                                      ? 1
                                      : 0;
                        }
                        // What the target was actually fed in this column: the proposal it should
                        // carry, or something else (mask id, zero, the anchor again).
                        std::int32_t fed = 0;
                        core::copy_bytes(&fed, frame.verify_ids.slice(0, column, 1).slice(1, 0, 1).data,
                                         sizeof(fed), core::TransferDirection::DeviceToHost, s);
                        CUDA_CHECK(cudaStreamSynchronize(s));
                        std::fprintf(file, "%llu,%d,%d,%d,%d,%d,%d,%d,%d",
                                     static_cast<unsigned long long>(step), column, anchor,
                                     candidates.front(), selected, argmax, hit, overlap, fed);
                        for (std::int32_t id : candidates) { std::fprintf(file, ",%d", id); }
                        for (std::int32_t id : top) { std::fprintf(file, ",%d", id); }
                        // Where this column thinks it is, and what the target actually wrote there:
                        // the first four words of the column's hidden plus its norm, and how peaked
                        // the column's logits are. A column whose prediction is merely wrong still
                        // has a peaked distribution; a column whose write never landed reads flat.
                        std::int32_t cache_position = 0;
                        std::int32_t rope_position  = 0;
                        core::copy_bytes(
                            &cache_position,
                            frame.verify_positions.slice(0, column, 1).slice(1, 0, 1).data,
                            sizeof(cache_position), core::TransferDirection::DeviceToHost, s);
                        core::copy_bytes(
                            &rope_position,
                            frame.target_rope_positions.slice(0, column, 1).slice(1, 0, 1).data,
                            sizeof(rope_position), core::TransferDirection::DeviceToHost, s);
                        constexpr std::int32_t kHeadWords = 4;
                        std::vector<std::uint16_t> head(static_cast<std::size_t>(kHeadWords));
                        const auto* hidden_base = static_cast<const char*>(frame.target_hidden.data) +
                                                  static_cast<std::size_t>(column) *
                                                      frame.target_hidden.nb[1];
                        core::copy_bytes(head.data(), hidden_base,
                                         head.size() * sizeof(std::uint16_t),
                                         core::TransferDirection::DeviceToHost, s);
                        const auto head_value = [](std::uint16_t bits16) {
                            const std::uint32_t bits = static_cast<std::uint32_t>(bits16) << 16U;
                            float value              = 0.0F;
                            std::memcpy(&value, &bits, sizeof(float));
                            return value;
                        };
                        CUDA_CHECK(cudaStreamSynchronize(s));
                        double logit_mean = 0.0;
                        double logit_var  = 0.0;
                        for (const float value : logits) { logit_mean += double(value); }
                        logit_mean /= double(words);
                        for (const float value : logits) {
                            const double d = double(value) - logit_mean;
                            logit_var += d * d;
                        }
                        logit_var /= double(words);
                        const float top1 = logits[static_cast<std::size_t>(argmax)];
                        const float top2 = logits[static_cast<std::size_t>(top[1])];
                        std::fprintf(file, ",%d,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f",
                                     cache_position, rope_position, head_value(head[0]),
                                     head_value(head[1]), head_value(head[2]), head_value(head[3]),
                                     std::sqrt(logit_var), double(top1 - top2), double(top1));
                        std::int32_t pick = -1;
                        if (has_candidates) {
                            core::copy_bytes(&pick, frame.draft_tokens.slice(0, column, 1)
                                                       .slice(1, 0, 1)
                                                       .data,
                                             sizeof(pick), core::TransferDirection::DeviceToHost, s);
                        }
                        CUDA_CHECK(cudaStreamSynchronize(s));
                        const int selector_hit = has_candidates && pick == argmax ? 1 : 0;
                        const int topk_recall  = has_candidates &&
                                                        std::find(candidates.begin(), candidates.end(),
                                                                  argmax) != candidates.end()
                                                    ? 1
                                                    : 0;
                        // Where the draft's own top candidate lands in the target's FULL distribution,
                        // and its logit distance from the target's argmax. Rank 2-3 means the two heads
                        // are close and the argmax flips; a deep rank means the distributions disagree.
                        int unary_rank   = 0;
                        double logit_gap = 0.0;
                        if (has_candidates) {
                            const float unary_top = logits[static_cast<std::size_t>(candidates.front())];
                            for (const float value : logits) { unary_rank += value > unary_top ? 1 : 0; }
                            ++unary_rank;
                            logit_gap = double(logits[static_cast<std::size_t>(argmax)]) -
                                        double(unary_top);
                        }
                        std::fprintf(file, ",%d,%d,%d,%.6f", selector_hit, topk_recall, unary_rank,
                                     logit_gap);
                        if (probe_scores != nullptr && has_candidates && probe_batch == 1 &&
                            probe_columns == static_cast<std::int32_t>(k)) {
                            std::vector<float> edge(
                                static_cast<std::size_t>(kCandidates) * kCandidates);
                            core::copy_bytes(
                                edge.data(),
                                probe_scores + static_cast<std::size_t>(column) * kCandidates *
                                                   kCandidates,
                                edge.size() * sizeof(float), core::TransferDirection::DeviceToHost,
                                s);
                            CUDA_CHECK(cudaStreamSynchronize(s));
                            for (std::int32_t rank = 0; rank < kCandidates; ++rank) {
                                std::fprintf(edge_file, "%llu,%d,%d,%d",
                                             static_cast<unsigned long long>(step), column, rank,
                                             argmax);
                                for (std::int32_t id : candidates) {
                                    std::fprintf(edge_file, ",%d", id);
                                }
                                for (std::int32_t c = 0; c < kCandidates; ++c) {
                                    std::fprintf(
                                        edge_file, ",%.6f",
                                        double(edge[static_cast<std::size_t>(rank) * kCandidates +
                                                    c]));
                                }
                                std::fputc('\n', edge_file);
                            }
                            std::fflush(edge_file);
                        }
                        std::fputc('\n', file);
                    }
                    std::fflush(file);
                }
            }
        }
        // tree_gdn_committed is host-only: copy just the device egress prefix so the D2H transfer
        // cannot race with the host flag written below (the field is the trailing member).
        core::copy_bytes(&state.host_egress, frame.egress.data,
                         offsetof(text_arch::DFlashDecodeEgress, tree_gdn_committed),
                         core::TransferDirection::DeviceToHost, state.execution.device.stream);
        for (std::int32_t row = 0; row < kMaximumConcurrency; ++row) {
            state.host_egress.tree_gdn_committed[row] =
                tree_gdn_commit_round && row < batch_size ? 1 : 0;
        }
        if (std::getenv("NINFER_DF2_TREE16_PROBE") != nullptr) {
            std::fprintf(stderr, "[tree16] host egress flag rows=%d flag=%d\n", batch_size,
                         state.host_egress.tree_gdn_committed[0]);
            std::fflush(stderr);
        }
    };
}

} // namespace

// T16 task-86: exported host-only handoff for the EV selector's online feedback. Called by
// decode.cpp: tree16_ev_round_begin() at the start of each DFlash round, and
// tree16_ev_observe_round(lane, accepted, round_ms) per active row after the existing round wait.
void tree16_ev_round_begin() noexcept { tree16_ev_feedback().begin_round(); }

void tree16_ev_note_tree_round(int lane, int live_nodes) noexcept {
    if (!strata::spec::df2_tree16_ev_enabled()) { return; }
    tree16_ev_feedback().note_tree_round(lane, live_nodes);
}

void tree16_ev_observe_round(int lane, int accepted, double round_ms) noexcept {
    if (!strata::spec::df2_tree16_ev_enabled()) { return; }
    auto& feedback = tree16_ev_feedback();
    const int T = feedback.pending_live(lane);
    const bool observe_on = strata::spec::df2_tree16_ev_observe_enabled();
    const bool observed =
        feedback.observe_round(lane, tree16_ev_selector(lane), accepted, round_ms, observe_on);
    static const bool probe = [] {
        const char* value = std::getenv("NINFER_DF2_TREE16_PROBE");
        return value != nullptr && value[0] != '\0' && value[0] != '0';
    }();
    if (!probe) { return; }
    if (observed) {
        const auto& selector = tree16_ev_selector(lane);
        // Round 15 (task-90): append the selector's current ms[T] and ms-sample count so the
        // warm-up sample (raw ms printed, msT unchanged, n still 0) can be told from an update.
        std::fprintf(stderr,
                     "[tree16] observe lane=%d T=%d ms=%.2f accepted=%d cal=%.3f msT=%.2f n=%d\n",
                     lane, T, round_ms, accepted, selector.tree_cal(), selector.est_ms(T),
                     selector.obs[selector.cur_b_][T]);
        std::fflush(stderr);
    } else if (T >= 2 && !observe_on) {
        // NINFER_DF2_TREE16_EV_OBSERVE off: the pending tree round was consumed without touching
        // the selector (static cost table / deterministic T).
        std::fprintf(stderr, "[tree16] observe lane=%d T=%d ms=%.2f accepted=%d skipped=1\n",
                     lane, T, round_ms, accepted);
        std::fflush(stderr);
    }
}

DFlashFeatureSink dflash_feature_sink(PrefillContext& state,
                                      DFlashFeatureSink::PrefillConsumer consume_prefill) {
    return prefill_feature_sink_impl(state, std::move(consume_prefill));
}

void dflash_append_context(DFlashAppendContext& state, const Tensor& features,
                           const Tensor& positions, const Tensor& commit_counts,
                           const Tensor& lanes, const Tensor& table_rows,
                           ops::KVCacheAppendPrefixExecutionEnvelope envelope) {
    append_context_impl(state, features, positions, commit_counts, lanes, table_rows, envelope);
}

void dflash_append_context(PrefillContext& state, const Tensor& features, const Tensor& positions,
                           const Tensor& commit_counts, const Tensor& lanes,
                           const Tensor& table_rows,
                           ops::KVCacheAppendPrefixExecutionEnvelope envelope) {
    append_context_impl(state, features, positions, commit_counts, lanes, table_rows, envelope);
}

void dflash_append_prefill_batch(DFlashAppendContext& state, const Tensor& features,
                                 const Tensor& positions, const Tensor& counts) {
    const auto& config = *state.execution.parameters.model.config().draft;
    if (!config.pack_native) {
        throw std::logic_error("merged DFlash prefill consume requires the pack-native drafter");
    }
    const std::int32_t batch = features.ne[2];
    if (features.dtype != DType::BF16 || features.ne[1] <= 0 || batch <= 0 ||
        batch > static_cast<std::int32_t>(kMaximumConcurrency) ||
        positions.dtype != DType::I32 || positions.ne[0] != features.ne[1] ||
        positions.ne[1] != batch || counts.dtype != DType::I32 || counts.ne[0] != batch) {
        throw std::invalid_argument("merged DFlash prefill consume inputs are invalid");
    }
    // Pack-native append only validates these metadata tensors; it takes the feature rows, positions
    // and per-row counts directly.
    Tensor scratch_i32 = state.execution.work.alloc(DType::I32, {batch * 2});
    Tensor lanes      = scratch_i32.slice(0, 0, batch);
    Tensor table_rows = scratch_i32.slice(0, batch, batch);
    append_context_impl(state, features, positions, counts, lanes, table_rows,
                        ops::KVCacheAppendPrefixExecutionEnvelope{
                            0U, static_cast<std::uint32_t>(features.ne[1])});
}

void capture_dflash_decode_batch(DFlashBatchContext& state, std::int32_t batch_size,
                                 std::uint32_t k, DFlashEnvelopes envelopes,
                                 ops::CausalAttentionExecutionEnvelope target_envelope,
                                 DecodeGraphDefinition& definition, SpeculativePhase phase) {
    auto body =
        dflash_decode_batch_body(state, batch_size, k, envelopes, target_envelope, phase, true);
    capture_graph(state, definition, body);
}

void dflash_decode_batch(DFlashBatchContext& state, std::int32_t batch_size, std::uint32_t k,
                         DFlashEnvelopes envelopes,
                         ops::CausalAttentionExecutionEnvelope target_envelope,
                         DecodeGraphExecutable* executable, SpeculativePhase phase) {
    auto body =
        dflash_decode_batch_body(state, batch_size, k, envelopes, target_envelope, phase, false);
    run_prepared(state, executable, body);
}

} // namespace ninfer::models::text_arch::execution
