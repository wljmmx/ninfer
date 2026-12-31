#include "models/common/text_arch/execution/ple_layer.h"

#include "ninfer/ops/ple.h"
#include "core/transfer.h"
#include "models/common/text_arch/ple/tree.h"
#include "ops/dflash2/strata/kernels/dflash2.hpp"
#include "ops/dflash2/tree16_ple.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>

namespace ninfer::models::text_arch {
namespace {

void require(bool condition, const char* message) {
    if (!condition) throw std::invalid_argument(std::string("PLE layer: ") + message);
}

// Shape/type check for one BF16 operand the Op contract names exactly.
void bf16_tensor(const Tensor& t, std::initializer_list<std::int32_t> shape, const char* label) {
    const Tensor expected = Tensor::metadata(DType::BF16, shape);
    require(t.data != nullptr && t.dtype == DType::BF16 && t.is_contiguous(), label);
    for (int d = 0; d < 4; ++d) require(t.ne[d] == expected.ne[d], label);
}

void i32_batch(const Tensor& t, const char* label) {
    require(t.data != nullptr && t.dtype == DType::I32 && t.is_contiguous() && t.ne[1] == 1 &&
                t.ne[2] == 1 && t.ne[3] == 1 && t.ne[0] > 0,
            label);
}

// Bytes the step-shaped scratch needs for one (tokens, batch) step.
std::size_t step_bytes(std::uint32_t tokens, std::uint32_t batch) {
    const std::size_t columns = std::size_t(tokens) * batch;
    return (std::size_t(ple_shape().projection_rows) + 2 * std::size_t(ple_shape().channels)) * columns *
           sizeof(std::uint16_t);
}

// Diagnosis (NINFER_PLE_DUMP=<dir>): write the PLE stage's operands and results as raw planes so a
// recomputation from the artifact can be compared column by column. A plane is [rows, cols] at the
// engine's own pitch - the feature axis is the contiguous one, exactly like the GDN probe.
void ple_dump_plane(const char* tag, const Tensor& value, std::int32_t rows, std::int32_t cols,
                    cudaStream_t stream) {
    const char* dir = std::getenv("NINFER_PLE_DUMP");
    if (dir == nullptr || *dir == '\0' || value.data == nullptr || rows <= 0 || cols <= 0) {
        return;
    }
    if (value.dtype != DType::BF16) { return; }
    const std::size_t bytes = std::size_t(rows) * std::size_t(cols) * sizeof(std::uint16_t);
    std::vector<std::uint8_t> host(bytes);
    if (!core::try_copy_bytes(host.data(), value.data, bytes,
                              core::TransferDirection::DeviceToHost, stream)) {
        return;
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess) { return; }
    char path[1024];
    std::snprintf(path, sizeof path, "%s/ple-%s-%dx%d-bf16.bin", dir, tag, rows, cols);
    if (FILE* file = std::fopen(path, "wb")) {
        std::fwrite(host.data(), 1, host.size(), file);
        std::fclose(file);
    }
    std::fprintf(stderr, "[ple-dump] %s\n", path);
    std::fflush(stderr);
}

void ple_dump_i32(const char* tag, const std::int32_t* values, std::size_t count) {
    const char* dir = std::getenv("NINFER_PLE_DUMP");
    if (dir == nullptr || *dir == '\0' || values == nullptr || count == 0) { return; }
    char path[1024];
    std::snprintf(path, sizeof path, "%s/ple-%s-%llu-i32.bin", dir, tag,
                  static_cast<unsigned long long>(count));
    if (FILE* file = std::fopen(path, "wb")) {
        std::fwrite(values, sizeof(std::int32_t), count, file);
        std::fclose(file);
    }
    std::fprintf(stderr, "[ple-dump] %s\n", path);
    std::fflush(stderr);
}

} // namespace

PleLayerRuntime::PleLayerRuntime(const PleLayerWeights& weights, std::uint32_t max_tokens,
                                 std::uint32_t max_batch, std::uint32_t slots)
    : weights_(weights),
      max_tokens_(max_tokens),
      max_batch_(max_batch),
      slots_(slots),
      tokens_(0),
      batch_(0) {
    require(max_tokens >= 1 && max_batch >= 1 && max_batch <= 8 && slots >= 1,
            "capacities must be positive (batch at most 8)");
    // The Op contract is fixed-2560/4; a config that says otherwise is refused here rather than
    // multiplying by a matrix the Ops will reject three calls later.
    require(weights_.projection.n == std::int32_t(ple_shape().projection_rows) &&
                weights_.projection.k == std::int32_t(ple_shape().width),
            "the projection must be the artifact's [H*C+H, H] parent");
    bf16_tensor(weights_.norm_key, {std::int32_t(ple_shape().width), std::int32_t(kPleStreams)},
                "norm_key must be BF16 [2560,4]");
    bf16_tensor(weights_.norm_query, {std::int32_t(ple_shape().width), std::int32_t(kPleStreams)},
                "norm_query must be BF16 [2560,4]");
    bf16_tensor(weights_.norm_conv, {std::int32_t(ple_shape().width), std::int32_t(kPleStreams)},
                "norm_conv must be BF16 [2560,4]");
    bf16_tensor(weights_.convolution, {std::int32_t(ple_shape().channels), std::int32_t(kPleKernelTaps)},
                "convolution must be BF16 [10240,4]");
    require(std::isfinite(weights_.rms_epsilon) && weights_.rms_epsilon > 0,
            "the gate epsilon must be positive and finite");

    // The history pool outlives every step, so it owns its own arena and is never reallocated.
    const std::size_t state = std::size_t(ple_shape().channels) * kPleHistory * slots_ *
                                  sizeof(std::uint16_t) +
                              std::size_t(max_batch_) * sizeof(std::int32_t);
    state_    = std::make_unique<DeviceArena>(state);
    history_  = state_->alloc(DType::BF16, {std::int32_t(ple_shape().channels),
                                            std::int32_t(kPleHistory), std::int32_t(slots_)});
    offsets_  = state_->alloc(DType::I32, {std::int32_t(max_batch_)});
    // A pool nobody seeded is a defined all-+0 history, not whatever the allocator returned.
    CUDA_CHECK(cudaMemset(history_.data, 0, history_.bytes()));
    CUDA_CHECK(cudaMemset(offsets_.data, 0, offsets_.bytes()));

    // The Linear's transient arena, sized for the widest step this owner admits. A BF16 route
    // needs none, but the arena is still created so the call site has one form.
    workspace_bytes_ = ops::linear_workspace_capacity_bytes(
        weights_.projection.qtype, weights_.projection.n, weights_.projection.k, weights_.policy, 1,
        std::int32_t(std::size_t(max_tokens_) * max_batch_));
    workspace_ = std::make_unique<DeviceArena>(std::max<std::size_t>(workspace_bytes_, 256));
}

PleLayerRuntime::~PleLayerRuntime() = default;

void PleLayerRuntime::prepare_step(std::uint32_t tokens, std::uint32_t batch) {
    ensure_step(tokens, batch);
}

void PleLayerRuntime::ensure_step(std::uint32_t tokens, std::uint32_t batch) {
    require(tokens <= max_tokens_, "token count exceeds the constructor's capacity");
    require(batch <= max_batch_, "batch exceeds the constructor's capacity");
    if (step_ != nullptr && tokens == tokens_ && batch == batch_) return;
    // The gate and convolution insist on a contiguous [H,C,T,B] block, so the step scratch is
    // allocated at the step's own shape rather than as a slice of the capacity shape. A decode
    // shape (tokens == 1) and a speculative verify rectangle (draft_window+1 <= 16 columns) can be
    // named by a captured whole-token graph, so their arenas are cached by (tokens, batch) for the
    // rest of the run: a shape that was only warmed eagerly and then re-allocated inside a capture
    // invalidates the capture (cudaMalloc is not a capture operation). A wide prefill shape is
    // still released when the next one arrives.
    StepScratch* next = nullptr;
    if (tokens <= 16) {
        for (auto& scratch : step_cache_) {
            if (scratch->tokens == tokens && scratch->batch == batch) {
                next = scratch.get();
                break;
            }
        }
        if (next == nullptr) {
            step_cache_.push_back(std::make_unique<StepScratch>());
            next = step_cache_.back().get();
        }
    } else {
        if (prefill_step_ == nullptr || prefill_step_->tokens != tokens ||
            prefill_step_->batch != batch) {
            prefill_step_ = std::make_unique<StepScratch>();
        }
        next = prefill_step_.get();
    }
    if (next->arena == nullptr) {
        next->tokens = tokens;
        next->batch = batch;
        next->arena = std::make_unique<DeviceArena>(step_bytes(tokens, batch));
        const std::int32_t columns = std::int32_t(std::size_t(tokens) * batch);
        next->projection =
            next->arena->alloc(DType::BF16,
                               {std::int32_t(ple_shape().projection_rows), columns});
        next->gated = next->arena->alloc(
            DType::BF16, {std::int32_t(ple_shape().width), std::int32_t(kPleStreams),
                          std::int32_t(tokens), std::int32_t(batch)});
        next->records = next->arena->alloc(
            DType::BF16,
            {std::int32_t(ple_shape().channels), std::int32_t(tokens), std::int32_t(batch)});
    }
    step_       = next;
    projection_ = next->projection;
    gated_      = next->gated;
    records_    = next->records;
    tokens_     = tokens;
    batch_      = batch;
}

void PleLayerRuntime::require_inputs(const Tensor& embedding, const Tensor& residual,
                                     const Tensor& normalized, const Tensor& valid_columns,
                                     const Tensor& slots, std::uint32_t tokens,
                                     std::uint32_t batch) const {
    i32_batch(valid_columns, "valid_columns must be a contiguous I32 [B]");
    i32_batch(slots, "slots must be a contiguous I32 [B]");
    require(std::uint32_t(valid_columns.ne[0]) == batch, "valid_columns must name one row per batch");
    require(std::uint32_t(slots.ne[0]) == batch, "slots must name one row per batch");
    require(residual.data != nullptr && residual.dtype == DType::BF16 && residual.is_contiguous() &&
                residual.numel() == std::int64_t(ple_shape().channels) * tokens * batch,
            "residual must be contiguous BF16 [H,C,T,B]");
    require(embedding.data != nullptr && embedding.dtype == DType::BF16 &&
                embedding.is_contiguous() &&
                embedding.numel() == std::int64_t(ple_shape().width) * tokens * batch,
            "embedding must be contiguous BF16 [H,T,B]");
    require(normalized.data != nullptr && normalized.dtype == DType::BF16 &&
                normalized.is_contiguous() && normalized.numel() == residual.numel(),
            "normalized must be contiguous BF16 [H,C,T,B]");
}

void PleLayerRuntime::apply(const Tensor& embedding, Tensor& residual, Tensor& normalized,
                            const Tensor& next_norm_weight, float next_epsilon,
                            const Tensor& valid_columns, const Tensor& slots,
                            CudaExecutionView execution) {
    apply_impl(embedding, residual, normalized, next_norm_weight, next_epsilon, valid_columns,
               slots, nullptr, execution);
}

void PleLayerRuntime::apply_tree(const Tensor& embedding, Tensor& residual, Tensor& normalized,
                                 const Tensor& next_norm_weight, float next_epsilon,
                                 const Tensor& valid_columns, const Tensor& slots,
                                 const Tensor& tree_parents, CudaExecutionView execution) {
    apply_impl(embedding, residual, normalized, next_norm_weight, next_epsilon, valid_columns,
               slots, &tree_parents, execution);
}

void PleLayerRuntime::apply_impl(const Tensor& embedding, Tensor& residual, Tensor& normalized,
                                 const Tensor& next_norm_weight, float next_epsilon,
                                 const Tensor& valid_columns, const Tensor& slots,
                                 const Tensor* tree_parents, CudaExecutionView execution) {
    bf16_tensor(next_norm_weight, {std::int32_t(ple_shape().width), std::int32_t(kPleStreams)},
                "next_norm_weight must be BF16 [2560,4]");
    require(std::isfinite(next_epsilon) && next_epsilon > 0,
            "the next block's epsilon must be positive and finite");
    i32_batch(valid_columns, "valid_columns must be a contiguous I32 [B]");
    const std::int64_t batch = valid_columns.ne[0];
    require(batch >= 1 && batch <= std::int64_t(max_batch_),
            "batch exceeds the constructor's capacity");
    require(residual.data != nullptr && residual.dtype == DType::BF16 && residual.is_contiguous(),
            "residual must be contiguous BF16 [H,C,T,B]");
    const std::int64_t cells = std::int64_t(ple_shape().channels) * batch;
    require(residual.numel() % cells == 0, "residual is not a whole number of [H,C,T] columns");
    const std::int64_t tokens = residual.numel() / cells;
    require(tokens >= 1 && tokens <= std::int64_t(max_tokens_),
            "token count exceeds the constructor's capacity");
    require_inputs(embedding, residual, normalized, valid_columns, slots, std::uint32_t(tokens),
                   std::uint32_t(batch));
    if (tree_parents != nullptr) {
        require(tree_parents->data != nullptr && tree_parents->dtype == DType::I32 &&
                    tree_parents->is_contiguous() &&
                    tree_parents->numel() == std::int64_t(tokens) * batch,
                "tree_parents must be a contiguous I32 [batch * tokens]");
    }
    ensure_step(std::uint32_t(tokens), std::uint32_t(batch));

    const std::int32_t width   = std::int32_t(ple_shape().width);
    const std::int32_t streams = std::int32_t(kPleStreams);
    const std::int32_t columns = std::int32_t(std::size_t(tokens) * batch);

    Tensor residual4   = residual.view({width, streams, std::int32_t(tokens), std::int32_t(batch)});
    Tensor normalized4 = normalized.view({width, streams, std::int32_t(tokens),
                                          std::int32_t(batch)});
    Tensor input       = embedding.view({width, columns});
    Tensor projected   = projection_.view({std::int32_t(ple_shape().projection_rows), columns});
    ops::linear(input, weights_.projection, projected, weights_.policy, *workspace_,
                execution.stream);
    ple_dump_plane("residual-in", residual4, std::int32_t(ple_shape().channels), columns,
                   execution.stream);
    ple_dump_plane("embedding", input.view({width, columns}), width, columns, execution.stream);
    ple_dump_plane("projected", projected, std::int32_t(ple_shape().projection_rows), columns,
                   execution.stream);

    // `projection` is [key rows (H per stream); value rows], so the two Op views are the two
    // slices of one contiguous parent that the Op contract documents as an example. Their column
    // stride is the parent's row count, not H*C: both blocks of a column sit side by side.
    Tensor key(projection_.data, projection_.device, DType::BF16,
               {width, streams, std::int32_t(tokens), std::int32_t(batch)});
    key.nb[2] = std::int64_t(ple_shape().projection_rows) * 2;
    key.nb[3] = std::int64_t(ple_shape().projection_rows) * 2 * tokens;
    Tensor value(static_cast<std::uint16_t*>(projection_.data) + std::size_t(ple_shape().channels),
                 projection_.device, DType::BF16,
                 {width, std::int32_t(tokens), std::int32_t(batch)});
    value.nb[1] = std::int64_t(ple_shape().projection_rows) * 2;
    value.nb[2] = std::int64_t(ple_shape().projection_rows) * 2 * tokens;

    Tensor record_offsets(offsets_.data, offsets_.device, DType::I32, {std::int32_t(batch)});

    const ops::PleBatchView batch_view{valid_columns};
    const ops::PleGateParameters gate_parameters{weights_.norm_key, weights_.norm_query,
                                                 weights_.norm_conv, weights_.rms_epsilon};
    ops::ple_gate({key, value}, residual4, gate_parameters, batch_view,
                  {records_, record_offsets}, gated_, execution);
    ple_dump_plane("gated", gated_, std::int32_t(ple_shape().channels), columns, execution.stream);
    if (tree_parents != nullptr) {
        // Tree-16 verify: every node's four taps resolve through its ancestor chain
        // (df2_tree16_ple_conv_add_norm), never through the preceding rectangle columns.
        strata::kernels::df2_tree16_ple_conv_add_norm(
            residual4.data, gated_.data, weights_.convolution.data, history_.data, records_.data,
            next_norm_weight.data, static_cast<const std::int32_t*>(tree_parents->data),
            static_cast<const std::int32_t*>(valid_columns.data),
            static_cast<const std::int32_t*>(slots.data), residual4.data, normalized4.data,
            width, std::int32_t(ple_shape().channels), std::int32_t(tokens), std::int32_t(batch),
            std::int32_t(slots_), next_epsilon, execution.stream);
    } else {
        ops::ple_conv_add_norm(residual4, gated_, weights_.convolution, batch_view,
                               {history_, slots}, {records_, record_offsets}, next_norm_weight,
                               next_epsilon, residual4, normalized4, execution);
    }
    ple_dump_plane("residual-out", residual4, std::int32_t(ple_shape().channels), columns,
                   execution.stream);
    ple_dump_plane("normalized", normalized4, std::int32_t(ple_shape().channels), columns,
                   execution.stream);
}

void PleLayerRuntime::commit(const Tensor& accepted_columns, const Tensor& valid_columns,
                             const Tensor& slots, CudaExecutionView execution) {
    i32_batch(accepted_columns, "accepted_columns must be a contiguous I32 [B]");
    i32_batch(valid_columns, "valid_columns must be a contiguous I32 [B]");
    i32_batch(slots, "slots must be a contiguous I32 [B]");
    require(accepted_columns.ne[0] == valid_columns.ne[0] && slots.ne[0] == valid_columns.ne[0],
            "commit needs one row per batch entry");
    require(step_ == nullptr || std::uint32_t(valid_columns.ne[0]) == batch_,
            "commit must follow the apply of the same batch");
    ops::ple_state_extract({history_, slots}, {records_, valid_columns}, accepted_columns,
                           {history_, slots}, execution);
}

void PleLayerRuntime::commit_path(const Tensor& path, const Tensor& counts, const Tensor& slots,
                                  CudaExecutionView execution) {
    require(step_ != nullptr, "commit_path needs the apply of the same tree window");
    require(path.data != nullptr && path.dtype == DType::I32 && path.is_contiguous() &&
                path.numel() == std::int64_t(tokens_) * batch_,
            "path must be a contiguous I32 [columns, batch]");
    i32_batch(counts, "counts must be a contiguous I32 [B]");
    i32_batch(slots, "slots must be a contiguous I32 [B]");
    require(counts.ne[0] == batch_ && slots.ne[0] == batch_,
            "commit_path needs one count and one slot per row");
    strata::kernels::df2_tree16_ple_commit_path(
        history_.data, records_.data, static_cast<const std::int32_t*>(path.data),
        static_cast<const std::int32_t*>(counts.data),
        static_cast<const std::int32_t*>(slots.data), history_.data,
        std::int32_t(ple_shape().channels), tokens_, batch_, execution.stream);
}

::ninfer::models::ple::PleSlotSnapshot PleTextStage::export_slot(std::int32_t slot, CudaExecutionView execution) {
    require(slot >= 0 && std::uint32_t(slot) < slots_, "the slot is outside the history pool");
    if (ticket_.has_value()) throw std::logic_error("PLE export_slot needs a closed window");
    ::ninfer::models::ple::PleSlotSnapshot out;
    out.tail    = tail_[std::size_t(slot)];
    out.started = started_[std::size_t(slot)];
    out.valid   = true;
    for (std::uint32_t layer = 0; layer < layers_.size(); ++layer) {
        if (!has_layer(layer)) { continue; }
        const Tensor& hist = history(layer);
        const std::size_t bytes = static_cast<std::size_t>(hist.nb[2]);
        const std::size_t at    = out.history.size();
        out.history.resize(at + bytes);
        const auto* src = static_cast<const std::uint8_t*>(hist.data) +
                          std::size_t(slot) * bytes;
        CUDA_CHECK(cudaMemcpyAsync(out.history.data() + at, src, bytes, cudaMemcpyDeviceToHost,
                                   execution.stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(execution.stream));
    return out;
}

void PleTextStage::import_slot(std::int32_t slot, const ::ninfer::models::ple::PleSlotSnapshot& snapshot,
                               CudaExecutionView execution) {
    require(slot >= 0 && std::uint32_t(slot) < slots_, "the slot is outside the history pool");
    if (!snapshot.valid) throw std::invalid_argument("PLE import_slot needs a valid snapshot");
    if (ticket_.has_value()) throw std::logic_error("PLE import_slot needs a closed window");
    std::size_t expected = 0;
    for (std::uint32_t layer = 0; layer < layers_.size(); ++layer) {
        if (has_layer(layer)) expected += static_cast<std::size_t>(history(layer).nb[2]);
    }
    if (snapshot.history.size() != expected) {
        throw std::invalid_argument("PLE import_slot geometry does not match this stage");
    }
    std::size_t at = 0;
    for (std::uint32_t layer = 0; layer < layers_.size(); ++layer) {
        if (!has_layer(layer)) { continue; }
        Tensor& hist = history(layer);
        const std::size_t bytes = static_cast<std::size_t>(hist.nb[2]);
        auto* dst = static_cast<std::uint8_t*>(hist.data) + std::size_t(slot) * bytes;
        CUDA_CHECK(cudaMemcpyAsync(dst, snapshot.history.data() + at, bytes, cudaMemcpyHostToDevice,
                                   execution.stream));
        at += bytes;
    }
    tail_[std::size_t(slot)]    = snapshot.tail;
    started_[std::size_t(slot)] = snapshot.started;
    CUDA_CHECK(cudaStreamSynchronize(execution.stream));
}

void PleLayerRuntime::reset_slot(std::int32_t slot, CudaExecutionView execution) {
    require(slot >= 0 && std::uint32_t(slot) < slots_, "the slot is outside the history pool");
    // The pool is [D,9,S], so one slot's nine columns are one contiguous run of nb[2] bytes. Zeroing
    // it is the "a fresh sequence starts from an all-+0 history" rule, applied when the identity is
    // reused rather than when the pool is built.
    auto* base = static_cast<std::uint8_t*>(history_.data) + std::size_t(slot) * history_.nb[2];
    CUDA_CHECK(cudaMemsetAsync(base, 0, std::size_t(history_.nb[2]), execution.stream));
}


std::size_t PleLayerRuntime::device_bytes() const noexcept {
    std::size_t bytes =
        (state_ ? state_->capacity() : 0) + (workspace_ ? workspace_->capacity() : 0);
    for (const auto& scratch : step_cache_) {
        if (scratch->arena) { bytes += scratch->arena->capacity(); }
    }
    if (prefill_step_ && prefill_step_->arena) { bytes += prefill_step_->arena->capacity(); }
    return bytes;
}


namespace {

const char* qtype_name(QType type) noexcept {
    switch (type) {
    case QType::BF16:
        return "bf16";
    case QType::FP32:
        return "fp32";
    case QType::INT32:
        return "int32";
    case QType::Q4_G64_FP16:
        return "q4_g64_fp16";
    case QType::Q5_G64_FP16:
        return "q5_g64_fp16";
    case QType::Q6_G64_FP16:
        return "q6_g64_fp16";
    case QType::Q8_G32_FP16:
        return "q8_g32_fp16";
    case QType::NF4_G16_E4M3FN:
        return "nf4_g16_e4m3fn";
    case QType::NVFP4:
        return "nvfp4";
    case QType::FP8_E4M3FN_ROW_BF16:
        return "fp8_e4m3fn_row_bf16";
    case QType::FP8_E4M3FN_BLOCK128X128_BF16:
        return "fp8_e4m3fn_block128x128_bf16";
    case QType::FP8_E4M3FN_BLOCK64X64_BF16:
        return "fp8_e4m3fn_block64x64_bf16";
    // GGML encodings carried verbatim from the GGUF source. Named here as well, so a table that
    // declares one this reader cannot serve is refused with its real encoding instead of
    // "unknown/unknown", which says nothing about what to convert.
    case QType::GGML_F16:
        return "ggml_f16";
    case QType::GGML_Q4_K:
        return "ggml_q4_k";
    case QType::GGML_Q5_K:
        return "ggml_q5_k";
    case QType::GGML_Q6_K:
        return "ggml_q6_k";
    case QType::GGML_IQ4_NL:
        return "ggml_iq4_nl";
    case QType::GGML_IQ4_XS:
        return "ggml_iq4_xs";
    case QType::GGML_IQ3_S:
        return "ggml_iq3_s";
    case QType::GGML_IQ3_XXS:
        return "ggml_iq3_xxs";
    case QType::GGML_IQ2_XXS:
        return "ggml_iq2_xxs";
    case QType::GGML_IQ2_XS:
        return "ggml_iq2_xs";
    case QType::GGML_IQ2_S:
        return "ggml_iq2_s";
    case QType::GGML_Q2_0:
        return "ggml_q2_0";
    }
    return "unknown";
}

const char* layout_name(QuantLayout layout) noexcept {
    switch (layout) {
    case QuantLayout::Contiguous:
        return "contiguous_le_v1";
    case QuantLayout::RowScale:
        return "row_scale_v1";
    case QuantLayout::BlockScaleK16M128x4:
        return "block_scale_k16_m128x4_v1";
    case QuantLayout::RowSplit:
        return "row_split_k128_v1";
    case QuantLayout::RowPagedG16_4K:
        return "row_paged_g16_4k_v1";
    case QuantLayout::BatchedBlockScaleK16M128x4:
        return "batched_block_scale_k16_m128x4_v1";
    case QuantLayout::BlockScaleM128K128:
        return "block_scale_m128_k128_v1";
    case QuantLayout::BlockScaleM64K64:
        return "block_scale_m64_k64_v1";
    case QuantLayout::GgmlBlock:
        return "ggml_block_v1";
    }
    return "unknown";
}

// Bounded Host wait for one window. The table lives on disk, so a PLE step cannot avoid it; the
// bound is what keeps a stalled read from becoming a hang.
constexpr auto kWindowDeadline = std::chrono::seconds(120);

} // namespace

PleTextStage::PleTextStage(const ple::TableSource& table, std::int32_t eos,
                           const DeviceContext& context,
                           std::vector<std::optional<PleLayerWeights>> layers,
                           std::uint32_t max_tokens, std::uint32_t max_batch, std::uint32_t slots,
                           PlePrepareOptions options)
    : eos_(eos), max_tokens_(max_tokens), max_batch_(max_batch), slots_(slots),
      max_positions_(options.max_positions),
      tail_(slots, std::array<std::int32_t, 2>{eos, eos}), started_(slots, false) {
    if (eos < 0) throw std::invalid_argument("PLE stage: the hash's EOS token id is unknown");
    if (!max_tokens || !max_batch || max_batch > 8 || !slots)
        throw std::invalid_argument("PLE stage: invalid step capacity");
    // The window capacity is the number of prepared positions, i.e. the largest T*B one window may
    // ask for - not max(T)*max(B). A pass that only ever runs one wide row (prefill) therefore costs
    // one row's worth of staging, and a batch pass is bounded by the same number of positions.
    if (!options.max_positions || options.max_positions < max_tokens || options.windows < 2)
        throw std::invalid_argument(
            "PLE stage: the window capacity must cover the widest step with two windows");
    layers_.reserve(layers.size());
    for (auto& layer : layers) {
        if (!layer) {
            layers_.push_back(nullptr);
            continue;
        }
        layers_.push_back(std::make_unique<PleLayerRuntime>(*layer, max_tokens, max_batch, slots));
    }
    device_                    = Device::cuda(context.device);
    // The tree-aware hash rows (PleTextStage::begin with a PleTreeWindow) are a Host computation;
    // keep the table's hash controls here rather than reaching into the preparation service.
    hash_controls_             = table.controls();
    gpu_                       = std::make_unique<PleGpuPreparation>(table, eos, context, options);
    const std::size_t metadata = std::size_t(max_batch) * sizeof(std::int32_t);
    live_mask_                 = DeviceBuffer(metadata);
    slot_index_                = DeviceBuffer(metadata);
    accept_mask_               = DeviceBuffer(metadata);
}

PleTextStage::~PleTextStage() = default;

void PleTextStage::prepare_step(std::uint32_t tokens, std::uint32_t batch) {
    require(tokens >= 1 && tokens <= max_tokens_,
            "the step width is outside the stage's capacity");
    require(batch >= 1 && batch <= max_batch_, "the step batch is outside the stage's capacity");
    require(std::uint64_t(tokens) * batch <= max_positions_,
            "the step shape asks for more positions than the stage owns");
    for (auto& layer : layers_) {
        if (layer) { layer->prepare_step(tokens, batch); }
    }
}

Tensor PleTextStage::live_columns() const {
    return Tensor(live_mask_.p, device_, DType::I32, {batch_});
}

Tensor PleTextStage::slot_rows() const {
    return Tensor(slot_index_.p, device_, DType::I32, {batch_});
}

Tensor PleTextStage::accepted_columns() const {
    return Tensor(accept_mask_.p, device_, DType::I32, {batch_});
}

Tensor PleTextStage::tree_parent_rows() const {
    return Tensor(tree_parent_.p, device_, DType::I32, {tokens_ * batch_});
}

const Tensor& PleTextStage::gated(std::uint32_t layer) const {
    if (!has_layer(layer)) throw std::invalid_argument("PLE stage: this block has no PLE layer");
    return layers_[layer]->gated();
}

const Tensor& PleTextStage::records(std::uint32_t layer) const {
    if (!has_layer(layer)) throw std::invalid_argument("PLE stage: this block has no PLE layer");
    return layers_[layer]->records();
}

const Tensor& PleTextStage::history(std::uint32_t layer) const {
    if (!has_layer(layer)) throw std::invalid_argument("PLE stage: this block has no PLE layer");
    return layers_[layer]->history();
}

Tensor& PleTextStage::history(std::uint32_t layer) {
    if (!has_layer(layer)) throw std::invalid_argument("PLE stage: this block has no PLE layer");
    return layers_[layer]->history();
}

void PleTextStage::require_window(const PleStepWindow& window) const {
    require(window.tokens >= 1 && std::uint32_t(window.tokens) <= max_tokens_,
            "the window is wider than the stage's capacity");
    require(!window.slots.empty() && window.slots.size() <= max_batch_ &&
                window.valid_columns.size() == window.slots.size() &&
                window.ids.size() == std::size_t(window.tokens) * window.slots.size(),
            "the window's ids, slots and valid columns disagree");
    require(std::uint64_t(window.tokens) * window.slots.size() <= max_positions_,
            "the window asks for more prepared positions than the stage owns");
    for (const auto slot : window.slots)
        require(slot >= 0 && std::uint32_t(slot) < slots_, "a slot is outside the history pool");
    for (const auto valid : window.valid_columns)
        require(valid <= std::uint32_t(window.tokens), "a live-column count exceeds the window");
}

void PleTextStage::begin(const PleStepWindow& window, CudaExecutionView execution) {
    begin(window, execution, /*defer_ready=*/false);
}

void PleTextStage::begin(const PleStepWindow& window, CudaExecutionView execution,
                         bool defer_ready) {
    require(!ticket_.has_value(), "a PLE window is already open");
    require_window(window);
    tree_active_ = false;
    window_tree_parents_.clear();
    static const bool timing = std::getenv("NINFER_PLE_TIMING") != nullptr;
    const auto super_begin = timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    retire();
    const auto after_retire =
        timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    // Where a window's Host time goes, in the order it is spent: the hash and enqueue `prepare`
    // does, the seal, the wait for the worker to publish, and the upload the consumer starts from.
    // The worker's own split (hash / read wait / decode) travels with the reader's stats.
    window_begin_           = std::chrono::steady_clock::now();
    const auto mark         = [&] {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                        window_begin_)
            .count();
    };
    const auto batch = std::uint32_t(window.slots.size());
    // A window whose rows all reject their columns has nothing to hash; the reader would refuse
    // it, so it is refused here with the reason instead of three calls later.
    const bool any_live = std::any_of(window.valid_columns.begin(), window.valid_columns.end(),
                                      [](std::uint32_t valid) { return valid != 0; });
    if (!any_live) { throw std::invalid_argument("PLE stage: every row of the window is empty"); }

    std::vector<PleInputRow> rows(batch);
    // The window's ids and live columns are kept on the Host: the hash tail advances by the accepted
    // prefix of them at commit time, and a verify rectangle's ids include candidates nobody accepted.
    window_ids_.assign(window.ids.begin(), window.ids.end());
    window_live_.assign(window.valid_columns.begin(), window.valid_columns.end());
    window_slots_.assign(window.slots.begin(), window.slots.end());
    ple_dump_i32("ids", window_ids_.data(), window_ids_.size());
    // Tree-16 verify (task-51): the columns are tree nodes. Their n-gram hash rows are computed
    // here on the Host from each node's ancestor path (the two tokens preceding it on the path,
    // or the slot's persistent tail at the anchor) and handed to the preparation worker, which
    // reads the same table rows a chain window would for that token context. Chain windows keep
    // the worker's own ple_hash over `ids` (hashes empty) bit for bit unchanged.
    const bool tree = window.tree != nullptr;
    std::vector<std::uint32_t> tree_hashes;
    if (tree) {
        require(window.tree->columns == window.tokens &&
                    window.tree->parents.size() ==
                        std::size_t(window.tokens) * std::size_t(batch),
                "the tree window's parent array must be [batch * tokens] int32");
        std::vector<std::array<std::int32_t, 2>> base_tails(batch);
        for (std::uint32_t b = 0; b < batch; ++b) {
            const auto slot = std::uint32_t(window.slots[b]);
            base_tails[b] =
                started_[slot] ? tail_[slot] : std::array<std::int32_t, 2>{eos_, eos_};
        }
        window_tree_parents_.assign(window.tree->parents.begin(), window.tree->parents.end());
        tree_hashes.resize(std::size_t(window.tokens) * std::size_t(batch) * kPleHeads);
        ple_tree16_hash_rows(window.ids, window_tree_parents_, window.valid_columns, base_tails,
                             eos_, hash_controls_, tree_hashes);
    }
    for (std::uint32_t b = 0; b < batch; ++b) {
        const auto slot  = std::uint32_t(window.slots[b]);
        const auto& tail = started_[slot] ? tail_[slot] : std::array<std::int32_t, 2>{eos_, eos_};
        rows[b]          = PleInputRow{PleSequenceIdentity{.sequence = slot,
                                                           .epoch    = started_[slot] ? 1U : 0U,
                                                           .frontier = std::uint64_t(window.tokens),
                                                           .raw_tail = {tail[0], tail[1]}},
                                       window.ids.subspan(std::size_t(b) * window.tokens,
                                                          std::size_t(window.valid_columns[b])),
                                        {}};
        if (tree) {
            rows[b].hashes = std::span<const std::uint32_t>(
                tree_hashes.data() + std::size_t(b) * std::size_t(window.tokens) * kPleHeads,
                std::size_t(window.valid_columns[b]) * kPleHeads);
        }
    }
    auto ticket = gpu_->host().prepare(std::uint32_t(window.tokens), rows);
    if (!ticket) {
        // The retired window's worker reclamation is asynchronous; one step of slack is the
        // documented capacity, so a second refusal is a real capacity error.
        for (int attempt = 0; attempt < 2000 && !ticket; ++attempt) {
            std::this_thread::sleep_for(std::chrono::microseconds(500));
            retire();
            ticket = gpu_->host().prepare(std::uint32_t(window.tokens), rows);
        }
        if (!ticket) throw std::runtime_error("PLE stage: no free preparation window");
    }
    ticket_ = ticket;
    tokens_ = window.tokens;
    batch_  = static_cast<std::int32_t>(batch);
    tree_active_ = tree;
    gpu_->host().seal(*ticket_, window.valid_columns);
    prepared_ms_ = mark();
    ready_       = false;
    if (timing) {
        // The opening's own split, so a ple_open that is not the gather can be told apart from one
        // that is: retire (the previous window's reclamation), ids (the Host copy), prepare (queue
        // the rows), seal.
        const auto ms = [](auto a, auto b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        std::fprintf(stderr, "[ple-open] retire=%.3f ms ids+rows=%.3f ms prepare+seal=%.3f ms\n",
                     ms(super_begin, after_retire), ms(after_retire, window_begin_), prepared_ms_);
        std::fflush(stderr);
    }
    // Ledger 122: the opening of a chunk window is a 40k-page gather, and nothing in the layer stack
    // needs it before the first PLE block runs. `defer_ready` lets the caller open the window and
    // walk away: the preparation worker, its prefetcher and the upload then run under the layers
    // that precede the block, and the first `apply` waits for what is left.
    if (!defer_ready) ensure_ready(execution);
    // The hash tail of the next window of each slot is the end of the prefix this window commits,
    // which is why `advance_tail` (not `begin`) moves it: the window's later columns are candidates
    // a verifier may reject.
}

void PleTextStage::ensure_ready(CudaExecutionView execution) {
    if (ready_) { return; }
    require(ticket_.has_value(), "a PLE window must be open before it can be awaited");
    const auto asked    = std::chrono::steady_clock::now();
    const auto asked_ms = std::chrono::duration<double, std::milli>(asked - window_begin_).count();
    const auto mark     = [&] {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                        window_begin_)
            .count();
    };
    const auto deadline = std::chrono::steady_clock::now() + kWindowDeadline;
    for (;;) {
        // Woken by the worker the moment it publishes; the 1 ms slice only bounds a stuck worker.
        const auto state = gpu_->host().wait(*ticket_, 1000);
        if (state.status == PlePrepareStatus::Failed) {
            const auto error = state.error;
            ticket_.reset();
            tree_active_ = false;
            if (error) { std::rethrow_exception(error); }
            throw std::runtime_error("PLE stage: the window failed without a reason");
        }
        if (state.status == PlePrepareStatus::HostReady) break;
        if (state.status == PlePrepareStatus::Cancelled) {
            tree_active_ = false;
            throw std::runtime_error("PLE stage: the window was cancelled");
        }
        if (std::chrono::steady_clock::now() >= deadline) {
            gpu_->host().cancel(*ticket_);
            ticket_.reset();
            tree_active_ = false;
            throw std::runtime_error("PLE stage: the window did not reach the Host in time");
        }
    }
    ready_ = true;
    const double ready_ms = mark();
    // The metadata is [batch] ints and identical from one decode step to the next (same slots, one
    // live column, same commit prefix), yet each DeviceBuffer::copy_from_host completes before it
    // returns: three blocking uploads per token that move nothing new. The last uploaded values are
    // remembered so a repeated window costs zero uploads; a prefill chunk or a batch change still
    // uploads on the step where it differs.
    const auto same = [](const auto& a, const auto& b) {
        return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin());
    };
    if (!masks_uploaded_ || !same(uploaded_live_, window_live_)) {
        live_mask_.copy_from_host(window_live_.data(), window_live_.size() * 4);
        uploaded_live_ = window_live_;
    }
    if (!masks_uploaded_ || !same(uploaded_accept_, window_live_)) {
        accept_mask_.copy_from_host(window_live_.data(), window_live_.size() * 4);
        uploaded_accept_ = window_live_;
    }
    if (!masks_uploaded_ || !same(uploaded_slots_, window_slots_)) {
        slot_index_.copy_from_host(window_slots_.data(), window_slots_.size() * 4);
        uploaded_slots_ = window_slots_;
    }
    masks_uploaded_ = true;
    if (tree_active_) {
        // Tree-16 verify: the parent array feeds df2_tree16_ple_conv_add_norm. A repeated window
        // (same tree frame, same batch) skips the upload exactly like the three metadata masks.
        const std::size_t bytes = window_tree_parents_.size() * sizeof(std::int32_t);
        if (tree_parent_.bytes < bytes) { tree_parent_ = DeviceBuffer(bytes); }
        if (!masks_uploaded_tree_ || !same(uploaded_tree_parents_, window_tree_parents_)) {
            tree_parent_.copy_from_host(window_tree_parents_.data(), bytes);
            uploaded_tree_parents_ = window_tree_parents_;
            masks_uploaded_tree_   = true;
        }
    }

    gpu_->upload(*ticket_, execution);
    embedding_ = gpu_->embedding(*ticket_, execution);
    if (capture_embedding_on_) {
        // Strata's fixed `emb_dev`: a captured body must read one address for every token, so the
        // borrowed slot's E is copied into a stage-owned buffer here, on the Host side of the graph
        // boundary, before any capture or replay can name it. The buffer is sized by the first
        // window that asks for it (the graph family warms it with its largest batch) and every
        // later window copies into its prefix, so the address a capture named never moves.
        if (capture_embedding_buffer_.bytes < embedding_.bytes()) {
            require(capture_embedding_.data == nullptr,
                    "the capture embedding buffer is smaller than the window after a capture named "
                    "it");
            capture_embedding_buffer_ = DeviceBuffer(embedding_.bytes());
            capture_embedding_ = Tensor(capture_embedding_buffer_.p, embedding_.dtype,
                                        {embedding_.ne[0], embedding_.ne[1], embedding_.ne[2]});
        }
        core::copy_bytes(capture_embedding_buffer_.p, embedding_.data, embedding_.bytes(),
                         core::TransferDirection::DeviceToDevice, execution.stream);
        embedding_ = Tensor(capture_embedding_buffer_.p, embedding_.dtype,
                            {embedding_.ne[0], embedding_.ne[1], embedding_.ne[2]});
    }
    static const bool timing = std::getenv("NINFER_PLE_TIMING") != nullptr;
    if (timing) {
        const auto stats = gpu_->host().stats();
        const auto count = [](std::uint64_t now, std::uint64_t before) {
            return static_cast<unsigned long long>(now - before);
        };
        std::fprintf(stderr,
                     "[ple-t] window tokens=%d batch=%u: prepare=%.3f ms seal+wait=%.3f ms "
                     "upload=%.3f ms deferred=%.3f ms | rows=%llu pages=%llu bytes=%llu hits=%llu "
                     "shared=%llu/%llu | hash=%.3f ms wait=%.3f ms decode=%.3f ms | mapped=%llu "
                     "planned=%llu jobs=%llu fault=%.3f ms cold=%d | inflight=%llu\n",
                     tokens_, batch_, prepared_ms_, ready_ms - prepared_ms_, mark() - ready_ms,
                     asked_ms - prepared_ms_, count(stats.rows, stats_seen_.rows),
                     count(stats.pages, stats_seen_.pages),
                     count(stats.read_bytes, stats_seen_.read_bytes),
                     count(stats.cache_hits, stats_seen_.cache_hits),
                     count(stats.shared_rows, stats_seen_.shared_rows),
                     count(stats.shared_pages, stats_seen_.shared_pages),
                     double(count(stats.hash_ns, stats_seen_.hash_ns)) / 1e6,
                     double(count(stats.wait_ns, stats_seen_.wait_ns)) / 1e6,
                     double(count(stats.decode_ns, stats_seen_.decode_ns)) / 1e6,
                     count(stats.prefetched_pages, stats_seen_.prefetched_pages),
                     count(stats.prefetch_planned, stats_seen_.prefetch_planned),
                     count(stats.prefetch_jobs, stats_seen_.prefetch_jobs),
                     double(count(stats.prefetch_fault_ns, stats_seen_.prefetch_fault_ns)) / 1e6,
                     stats.prefetch_cold ? 1 : 0,
                     static_cast<unsigned long long>(stats.peak_inflight));
        std::fflush(stderr);
        stats_seen_ = stats;
    }
    // One line per window, once: what the n-gram stage gathered and for how many rows. It is the
    // evidence that a pass really drove PLE (an id, its slot and its live columns), and it is the
    // only Host read the stage adds beyond the ids the hash needs. Printed here (not in `begin`)
    // because a deferred window's row count is only known once its worker has published.
    static std::atomic<bool> announced{false};
    if (!announced.exchange(true)) {
        std::fprintf(stderr,
                     "[ple] window: tokens=%d batch=%u first id=%d slot=%d live=%u, table rows=%llu\n",
                     tokens_, batch_, window_ids_.empty() ? 0 : window_ids_[0],
                     window_slots_.empty() ? 0 : window_slots_[0],
                     window_live_.empty() ? 0U : window_live_[0],
                     static_cast<unsigned long long>(gpu_->host().stats().rows));
        std::fflush(stderr);
    }
    // The hash tail of the next window of each slot is the end of the prefix this window commits,
    // which is why `advance_tail` (not `begin`) moves it: the window's later columns are candidates
    // a verifier may reject.
}

void PleTextStage::await_ready(CudaExecutionView execution) { ensure_ready(execution); }

void PleTextStage::set_capture_embedding(bool on) noexcept { capture_embedding_on_ = on; }

bool PleTextStage::capture_embedding() const noexcept { return capture_embedding_on_; }

void PleTextStage::advance_tail(std::span<const std::uint32_t> accepted) {
    if (!ticket_.has_value()) { throw std::logic_error("advance_tail has no open window"); }
    if (tree_active_) {
        throw std::logic_error("advance_tail cannot commit a tree verify window; use commit_path");
    }
    const auto batch = std::uint32_t(batch_);
    if (accepted.empty()) { accepted = window_live(); }
    require(accepted.size() == batch, "advance_tail needs one accepted count per row");
    for (std::uint32_t b = 0; b < batch; ++b) {
        const auto slot = std::uint32_t(window_slots_[b]);
        const auto live = window_live_[b];
        const auto count = std::min(accepted[b], live);
        if (count == 0) { continue; }
        const auto* ids = window_ids_.data() + std::size_t(b) * tokens_;
        auto& tail      = tail_[slot];
        // The hash rolls `tail = {tail[1], ids[t]}` per token, so the tail after a committed prefix
        // is the prefix's last two ids - or the previous window's newest id plus the prefix's first.
        tail = count >= 2 ? std::array<std::int32_t, 2>{ids[count - 2], ids[count - 1]}
                          : std::array<std::int32_t, 2>{tail[1], ids[0]};
        started_[slot] = true;
    }
}

void PleTextStage::apply(std::uint32_t layer, Tensor& residual, Tensor& normalized,
                         const Tensor& next_norm, float epsilon, CudaExecutionView execution) {
    require(ticket_.has_value(), "apply has no open window");
    // Ledger 122: the first consumer of a deferred window is where its preparation has to be done.
    // With PLE on block 1 this is one block's worth of compute after the window was opened.
    ensure_ready(execution);
    require(has_layer(layer), "this block has no PLE layer");
    require(residual.ne[2] == tokens_ && residual.ne[3] == batch_,
            "the residual does not carry the open window's shape");
    if (tree_active_) {
        layers_[layer]->apply_tree(embedding_, residual, normalized, next_norm, epsilon,
                                   live_columns(), slot_rows(), tree_parent_rows(), execution);
    } else {
        layers_[layer]->apply(embedding_, residual, normalized, next_norm, epsilon, live_columns(),
                              slot_rows(), execution);
    }
}

void PleTextStage::commit(std::uint32_t layer, CudaExecutionView execution) {
    commit(layer, accepted_columns(), execution);
}

void PleTextStage::commit(std::uint32_t layer, const Tensor& accepted,
                          CudaExecutionView execution) {
    require(ticket_.has_value(), "commit has no open window");
    require(has_layer(layer), "this block has no PLE layer");
    require(!tree_active_, "a tree verify window commits with commit_path, not commit");
    layers_[layer]->commit(accepted, live_columns(), slot_rows(), execution);
}

void PleTextStage::commit_path(const Tensor& path, const Tensor& counts,
                               CudaExecutionView execution) {
    require(ticket_.has_value(), "commit_path has no open window");
    require(tree_active_, "commit_path needs an open tree verify window");
    require(path.data != nullptr && path.dtype == DType::I32 && path.is_contiguous() &&
                path.numel() == std::int64_t(tokens_) * batch_,
            "path must be a contiguous I32 [columns, batch]");
    i32_batch(counts, "counts must be a contiguous I32 [B]");
    require(counts.ne[0] == batch_, "commit_path needs one count per row");
    const std::size_t columns = static_cast<std::size_t>(tokens_);
    const std::size_t batch   = static_cast<std::size_t>(batch_);
    // The accepted path is a Host value for the hash tail and for validating the counts before any
    // persistent history word is rewritten. The round is eager (a captured tree round stays on
    // the chain verifier), so one readback behind the accept stream is acceptable here.
    std::vector<std::int32_t> host_path(columns * batch);
    std::vector<std::int32_t> host_counts(batch);
    core::copy_bytes(host_path.data(), path.data, host_path.size() * sizeof(std::int32_t),
                     core::TransferDirection::DeviceToHost, execution.stream);
    core::copy_bytes(host_counts.data(), counts.data, host_counts.size() * sizeof(std::int32_t),
                     core::TransferDirection::DeviceToHost, execution.stream);
    CUDA_CHECK(cudaStreamSynchronize(execution.stream));
    for (std::size_t b = 0; b < batch; ++b) {
        const std::int32_t count = host_counts[b];
        require(count >= 0 && std::uint32_t(count) <= window_live_[b],
                "commit_path count exceeds the row's live tree nodes");
        for (std::int32_t k = 0; k < count; ++k) {
            const std::int32_t column = host_path[b * columns + static_cast<std::size_t>(k)];
            require(column >= 0 && column < tokens_ &&
                        std::uint32_t(column) < window_live_[b],
                    "commit_path names a column outside the row's live tree nodes");
        }
    }
    for (std::uint32_t layer = 0; layer < layers_.size(); ++layer) {
        if (has_layer(layer)) {
            layers_[layer]->commit_path(path, counts, slot_rows(), execution);
        }
    }
    // Host hash tail follows the accepted path: the last two committed token ids (the anchor
    // column 0 plus the accepted draft columns), or the previous tail's newest id plus the single
    // committed id for a one-token acceptance - the same rule as advance_tail for the chain.
    for (std::size_t b = 0; b < batch; ++b) {
        const std::uint32_t count = static_cast<std::uint32_t>(host_counts[b]);
        if (count == 0) { continue; }
        const std::uint32_t slot = std::uint32_t(window_slots_[b]);
        const std::span<const std::int32_t> path_row(host_path.data() + b * columns, columns);
        tail_[slot] = ple_tree16_commit_tail(window_ids_, tokens_, static_cast<int>(b), path_row,
                                             count, tail_[slot]);
        started_[slot] = true;
    }
    end(execution);
    tree_active_ = false;
}

void PleTextStage::reset_slot(std::int32_t slot, CudaExecutionView execution) {
    require(!ticket_.has_value(), "a slot cannot be reset under an open window");
    require(slot >= 0 && std::uint32_t(slot) < slots_, "the slot is outside the history pool");
    for (auto& layer : layers_)
        if (layer) layer->reset_slot(slot, execution);
    // A fresh sequence hashes with EOS history, exactly as a pool nobody has written yet does.
    tail_[std::size_t(slot)]    = {eos_, eos_};
    started_[std::size_t(slot)] = false;
}

void PleTextStage::end(CudaExecutionView execution) {
    if (!ticket_) {
        tree_active_ = false;
        return;
    }
    // A window nobody applied still owns its upload: a deferred window that never reached a PLE
    // block (a pass that ended early) has to be prepared here before it can be recorded as consumed.
    ensure_ready(execution);
    gpu_->record_consumed(*ticket_, execution);
    retired_ = ticket_;
    ticket_.reset();
    ready_ = false;
    tree_active_ = false;
}

void PleTextStage::retire() {
    if (!retired_) return;
    if (gpu_->try_release(*retired_)) retired_.reset();
}

std::size_t PleTextStage::device_bytes() const noexcept {
    std::size_t bytes =
        live_mask_.bytes + slot_index_.bytes + accept_mask_.bytes + tree_parent_.bytes;
    for (const auto& layer : layers_) bytes += layer ? layer->device_bytes() : 0;
    if (gpu_) {
        const auto memory = gpu_->memory();
        bytes += memory.device_bytes;
    }
    return bytes;
}


} // namespace ninfer::models::text_arch
