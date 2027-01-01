// This family's indexed mixer: the same Q/K/V/gate projection the dense mixer runs plus the two
#include "ops/softmax_attention/qsa/kv_stream.h"
#include "ops/softmax_attention/qsa/kv_stream_chunk_plan.h"
#include "ops/softmax_attention/qsa/kv_stream_demand_plan.h"
#include "ops/softmax_attention/qsa/kv_stream_host_tier.h"
#include "ops/softmax_attention/qsa/qsa_tier_policy.h"
#include "ops/softmax_attention/qsa/qsa_tier_stats.h"
#include "ops/softmax_attention/qsa/qsa_tree16.h"
#include "ops/softmax_attention/qsa/qsa_tree16_ops.h"
#include "ops/dflash2/strata/kernels/dflash2.hpp"
#include "models/common/text_arch/state/qsa_stream_runtime.h"
#include "core/controller_mode.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <memory>
// indexer matrices, then prepare (the only writer of both caches), the indexer's block selection over
// four-token KV blocks, and the sparse GQA read that consumes it. Its diagnostics live here too -
// the two QSA gates compare bytes from two runs of the same prefix, so the only usable evidence is a
// file dump plus a stream hash. A Qwen3.5 artifact has no indexed layer and never enters this file.
#include "models/common/text_arch/execution/text.h"

#include "models/common/text_arch/execution/attention.h"
#include "core/arena.h"
#include "core/transfer.h"
#include "models/common/text_arch/execution/diagnostics.h"
#include "models/common/text_arch/execution/tree16_state.h"
#include "models/common/text_arch/execution/verify_probe.h"
#include "models/common/text_arch/execution/workspace.h"
#include "models/common/text_arch/execution/layer_capture.h"
#include "ops/loop/loop_adapter.hpp"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/linear_add.h"
#include "ninfer/ops/qsa.h"
#include "ninfer/ops/rmsnorm.h"
#include "ninfer/ops/sigmoid_mul.h"
#include "ninfer/ops/softmax_attention.h"
#include "ninfer/ops/w4a8.h"

#include <cuda_runtime.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::models::text_arch::execution {
namespace {

void project(const Tensor& x, const LinearParameters& parameters, Tensor& out,
             WorkspaceArena& workspace, cudaStream_t stream) {
    ops::linear(x, parameters.weight, out, parameters.policy, workspace, stream);
}

// `columns` is the pass's column extent, or zero for a plane that keeps one file per layer.
// NINFER_QSA_SYNC: settle after each QSA Op so the first faulty submission names itself instead of
// surfacing at whatever kernel syncs next.
bool qsa_sync_probe() {
    static const bool enabled = std::getenv("NINFER_QSA_SYNC") != nullptr;
    return enabled;
}

void qsa_mark(cudaStream_t stream, const char* step, int layer) {
    if (!qsa_sync_probe()) { return; }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::fprintf(stderr, "[qsa] step ok layer=%d %s\n", layer, step);
    std::fflush(stderr);
}

// NINFER_QSA_OP_TIMING: attribute one indexed layer's mixer time to its four Ops. The host clock
// brackets each Op's call (its planning/launch work); one event per Op on the stream gives that
// Op's own GPU span after a single closing sync. Diagnostic only: the sync is inside the arm.
struct QsaOpTimer {
    std::array<cudaEvent_t, 5> events{};
    std::array<std::chrono::steady_clock::time_point, 5> host{};
    bool active = false;

    void begin(cudaStream_t stream) {
        static const bool on = std::getenv("NINFER_QSA_OP_TIMING") != nullptr;
        if (!on) { return; }
        active = true;
        for (auto& event : events) {
            if (event == nullptr) { (void)cudaEventCreate(&event); }
        }
        host[0] = std::chrono::steady_clock::now();
        (void)cudaEventRecord(events[0], stream);
    }
    void mark(int step, cudaStream_t stream) {
        if (!active) { return; }
        host[step] = std::chrono::steady_clock::now();
        (void)cudaEventRecord(events[step], stream);
    }
    void end(cudaStream_t stream, int layer) {
        if (!active) { return; }
        active = false;
        (void)cudaEventSynchronize(events[4]);
        const auto host_ms = [&](int a, int b) {
            return std::chrono::duration<double, std::milli>(host[b] - host[a]).count();
        };
        const auto gpu_ms = [&](int a, int b) {
            float ms = 0.0F;
            return cudaEventElapsedTime(&ms, events[a], events[b]) == cudaSuccess ? ms : 0.0F;
        };
        std::fprintf(stderr,
                     "[qsa-t] layer=%d host: prep=%.2f idx=%.2f gqa=%.2f tail=%.2f | gpu: prep=%.2f "
                     "idx=%.2f gqa=%.2f tail=%.2f total=%.2f ms\n",
                     layer, host_ms(0, 1), host_ms(1, 2), host_ms(2, 3), host_ms(3, 4),
                     gpu_ms(0, 1), gpu_ms(1, 2), gpu_ms(2, 3), gpu_ms(3, 4), gpu_ms(0, 4));
        std::fflush(stderr);
    }
};

QsaOpTimer& qsa_op_timer() {
    static thread_local QsaOpTimer timer;
    return timer;
}

// T16 task-73: per-round host cache for the tree-aware verify metadata. The verify path runs once
// per indexed layer for the same frame; every layer used to re-read the per-row base position /
// live node count / table rows from the device (D2H + cudaStreamSynchronize) and re-upload the
// host-built scratch block table, stage positions, base positions and record offsets. Those
// values are identical for all layers of a round, so read/upload them on the first layer and
// reuse them while the compact layer ordinal strictly increases (Tree16RoundMetaCache in
// tree16_state.h; a new round starts at fidx 0, which always reloads).
struct QsaTree16VerifyMeta {
    const void* binding = nullptr;
    int batch = 0;
    int width = 0;
    bool streamed = false;
    bool rk4v4 = false;
    const std::int32_t* kv_table_rows = nullptr;
    const void* cache_positions[8] = {};
    const void* valid_nodes[8] = {};
    std::int32_t base_host[8] = {};
    std::int32_t live_host[8] = {};
    std::int32_t table_rows_host[8] = {};
    // Scratch identity of the uploaded host-built tables (updated with the metadata).
    const std::int32_t* block_tables = nullptr;
    const std::int32_t* stage_positions = nullptr;
    const std::int32_t* base_positions = nullptr;
    const std::int32_t* offsets_zero = nullptr;
    int logical_pages = 0;
    int table_rows_cap = 0;
};

Tree16RoundMetaCache<QsaTree16VerifyMeta>& qsa_tree16_verify_meta_cache() {
    static thread_local Tree16RoundMetaCache<QsaTree16VerifyMeta> cache;
    return cache;
}

// NINFER_QSA_TREE_TIMING=1 (diagnostic, default off): per-layer host-side attribution of the
// tree-aware verify path ([qsa-tree-t]) and of the streamed accept commit helper
// ([qsa-tree-commit-t], qsa_stream_runtime.cpp). The `meta` column includes the round cache miss
// D2H + cudaStreamSynchronize; `meta_reused` says whether the layer skipped it.
bool qsa_tree16_timing_enabled() {
    static const bool on = [] {
        const char* value = std::getenv("NINFER_QSA_TREE_TIMING");
        return value != nullptr && *value != '\0' && std::strtol(value, nullptr, 10) != 0;
    }();
    return on;
}

// NINFER_QSA_TIER_EVENTS=1 (diagnostic, default off): one line per demand resolver attempt with
// the lane's table row, the attempt's hit/miss counts and the overflow flag. Slots are shared by
// every table row in a layer, so a cross-lane eviction shows up as a large miss count on a lane's
// next pass even though its own working set is unchanged.
void qsa_tier_event(const text_arch::QsaStreamLayerRuntime* layer, int fidx, int row, int len,
                    int group_len, int overflow) {
    static const bool on = [] {
        const char* v = std::getenv("NINFER_QSA_TIER_EVENTS");
        return v != nullptr && *v != '\0' && std::strtol(v, nullptr, 10) != 0;
    }();
    if (!on || layer == nullptr || layer->state == nullptr) return;
    const std::int32_t* ctl = layer->state->host_ctl();
    std::fprintf(stderr,
                 "[qsa-tier-ev] layer=%d row=%d len=%d group=%d hits=%d misses=%d overflow=%d\n",
                 fidx, row, len, group_len, static_cast<int>(ctl[4]), static_cast<int>(ctl[2]),
                 overflow);
    std::fflush(stderr);
}

// NINFER_QSA_META: read the pass's device metadata back once per layer call. This is the one place
// the wiring reads device state, and it exists only to attribute a fault to a bad selector.
void qsa_meta_probe(const char* stage, int layer, const Tensor& positions, const Tensor& columns,
                    const Tensor& base, const Tensor& offsets, const Tensor& source,
                    const Tensor& destination, std::int32_t batch, cudaStream_t stream) {
    if (std::getenv("NINFER_QSA_META") == nullptr) { return; }
    std::array<std::int32_t, 8> meta{};
    const auto read = [&](const Tensor& t, std::size_t slot) {
        if (t.data == nullptr || batch <= 0) { return; }
        core::copy_bytes(&meta[slot], t.data, sizeof(std::int32_t),
                         core::TransferDirection::DeviceToHost, stream);
    };
    read(positions, 0);
    read(columns, 1);
    read(base, 2);
    read(offsets, 3);
    read(source, 4);
    read(destination, 5);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::fprintf(stderr,
                 "[qsa] meta %s layer=%d pos=%d cols=%d base=%d off=%d src=%d dst=%d\n", stage,
                 layer, meta[0], meta[1], meta[2], meta[3], meta[4], meta[5]);
    std::fflush(stderr);
}



// NINFER_QSA_DENSE_READ: keep the read side dense (S2's own stage) - prepare still owns the cache,
// and the attention reads it back through the read-only cached Op instead of the indexer. Only a
// single-row traversal has a read-only dense form, so the batch paths stay on the sparse arm.
bool qsa_dense_read() {
    static const bool dense = std::getenv("NINFER_QSA_DENSE_READ") != nullptr;
    return dense;
}
} // namespace

namespace {
struct KvStreamProbeLayer {
    std::unique_ptr<ninfer::ops::detail::qsa::KvStreamHostPool> host;
    std::unique_ptr<ninfer::ops::detail::qsa::KvStreamDeviceState> state;
    std::int32_t stamp = 0;
    KvStreamProbeLayer()
        : host(std::make_unique<ninfer::ops::detail::qsa::KvStreamHostPool>(4096, 2176)),
          state(std::make_unique<ninfer::ops::detail::qsa::KvStreamDeviceState>(4096, 2048, 2176)) {}
};
void qsa_kv_stream_probe(int fidx, const ops::QsaBlockSelection& selected, std::int32_t n_q,
                         cudaStream_t stream) {
    static std::array<std::unique_ptr<KvStreamProbeLayer>, 16> layers;
    static std::once_flag init;
    std::call_once(init, [] { for (auto& l : layers) l = std::make_unique<KvStreamProbeLayer>(); });
    if (fidx < 0 || fidx >= 16 || n_q <= 0) { return; }
    auto& l = *layers[static_cast<std::uint32_t>(fidx)];
    l.stamp += 1;
    ninfer::ops::detail::qsa::kv_stream_resolve_step(
        *l.state, *l.host, static_cast<const std::int32_t*>(selected.block_ids.data),
        static_cast<const std::int32_t*>(selected.block_counts.data), n_q, 512, l.stamp, stream);
}
} // namespace

ops::QsaTailStateView TextContext::qsa_tail_view(int index, const Tensor& slots) const {
    if (batch_text_kv_ == nullptr || !batch_text_kv_->has_qsa()) {
        throw std::logic_error("QSA tail state needs an indexed text cache");
    }
    const text_arch::QsaStateSlot layer =
        batch_text_kv_->qsa_tail_layer(static_cast<std::uint32_t>(index));
    return {layer.raw_keys, layer.first_rope, slots};
}

void TextContext::qsa_mix(const BlockParameters& w, Tensor& x, int fidx, Phase ph, const Tensor* normalized,
                          bool state_only) {
    const auto& p = std::get<AttentionParameters>(w.mixer);
    if (!p.indexer) { throw std::logic_error("indexed mixer has no indexer weights"); }
    if (batch_text_kv_ == nullptr || !batch_text_kv_->has_qsa()) {
        throw std::logic_error("indexed mixer has no QSA cache planes");
    }
    if (active_qsa_columns_ == nullptr || active_qsa_base_positions_ == nullptr ||
        active_qsa_offsets_ == nullptr) {
        throw std::logic_error("QSA pass metadata is not bound");
    }
    const auto& indexer = *p.indexer;
    cudaStream_t s      = ctx_.stream;
    const int T         = x.ne[1];
    // gated_workspace per-target LoRA hooks (v3 loop adapter): Q/K/V land on the projection
    // outputs before their norms/rotations, O on the attention output before the output projection
    // product. The Q projection is fused as [query; gate] in the adapter row order and the two
    // halves are separate buffers here, so each half is added through the row-range form.
    const bool loop_hook = loop_hook_active_ && loop_hook_compact_ == fidx;
    const int loop_N  = static_cast<int>(dimension(config_.hidden_size));
    const int loop_QW = static_cast<int>(dimension(config_.attention->query_width()));
    const int loop_KW = static_cast<int>(dimension(config_.attention->key_width()));
    // The same row/width/slot model every other mixer uses: a merged pass is one rectangle of
    // `width x batch` columns, a decode is that rectangle at width one, a single-lane chunk is
    // width T by one row.
    const std::int32_t batch = active_sequence_batch_ != 0 ? active_sequence_batch_ : 1;
    const std::int32_t width = active_sequence_batch_ != 0 ? active_sequence_width_ : T;
    if (width <= 0 || width * batch != T) {
        throw std::logic_error("QSA sequence batch binding does not match aggregate columns");
    }
    if (ph == Phase::Verify && tree16_attention_ != nullptr && active_sequence_batch_ != 0) {
        // task-52/55 (Tree-16 QSA tree-aware verify): a tree verify binding from
        // TextContext::set_tree16_attention() (target_verification.cpp) is set for this pass.
        // Validate the binding shape here; the tree-aware path itself is entered after the
        // projection/workspace setup below (the dense-equivalent BF16 non-streamed paged subset;
        // other storages/streamed/longer prefixes throw a guarded std::logic_error there so the
        // gate must keep them on the chain verifier).
        const Tree16AttentionBinding& tb = *tree16_attention_;
        if (tb.rows == nullptr || tb.batch != active_sequence_batch_ ||
            tb.columns != active_sequence_width_ ||
            static_cast<std::int64_t>(tb.columns) * tb.batch != T || tb.columns <= 0 ||
            tb.columns > ops::detail::qsa::kQsaTree16MaxColumns) {
            throw std::logic_error("qsa_mix: tree verify binding does not match the verify rectangle");
        }
    }
    // The prefill/decode host metadata mirrors are not bound for a verify rectangle
    // (target_verify_batch binds only the device tensors). The tier-event diagnostics must not
    // dereference an empty host span on that pass.
    const int tier_event_row = batch == 1 && active_qsa_table_rows_host_.size() >= 1
                                   ? active_qsa_table_rows_host_[0]
                                   : -1;

    const auto head_dim  = dimension(config_.attention->head_dim);
    const auto query_hd  = dimension(config_.attention->num_attention_heads);
    const auto kv_heads  = dimension(config_.attention->num_key_value_heads);
    const auto query_w   = dimension(config_.attention->query_width());
    const auto key_w     = dimension(config_.attention->key_width());
    if (!config_.indexer) { throw std::logic_error("indexed mixer has no indexer config"); }
    const auto index_hd  = dimension(config_.indexer->head_dim);
    const DeviceExecutionView execution = ctx_.execution_view();

    // Positions, RoPE coordinates and the live-column count come from the pass, never from a host
    // read of device state: this is what keeps a captured traversal replayable at another length.
    const Tensor& cache_positions =
        active_cache_positions_ != nullptr ? *active_cache_positions_ : io_.pos;
    const Tensor& rope_source =
        active_rope_positions_ != nullptr ? *active_rope_positions_ : io_.rope_pos;
    // The Op family names a pass as a [tokens, rows] rectangle, so a bound batch is that rectangle
    // rather than the row vector a single-lane pass passes through.
    Tensor positions = active_sequence_batch_ != 0 ? cache_positions.view({width, batch})
                                                   : cache_positions.view({T, 1});
    Tensor rope;
    if (active_sequence_batch_ != 0) {
        rope = width == 1 ? rope_source.view({1, 1, batch})
                          : rope_source.view({width, 1, batch});
    } else {
        rope = rope_source.ne[1] == 3 ? rope_source.view({T, 3, 1})
                                      : rope_source.view({T, 1, 1});
    }
    const Tensor& valid_columns = *active_qsa_columns_;
    const Tensor& kv_table_rows =
        active_kv_table_rows_ != nullptr ? *active_kv_table_rows_ : io_.text_kv_table_row;
    const Tensor& source_slots =
        active_linear_state_source_slots_ != nullptr ? *active_linear_state_source_slots_
                                                     : *active_qsa_source_slots_;
    const Tensor& destination_slots =
        active_linear_state_destination_slots_ != nullptr ? *active_linear_state_destination_slots_
                                                          : *active_qsa_destination_slots_;
    if (valid_columns.ne[0] != batch || source_slots.ne[0] != batch ||
        destination_slots.ne[0] != batch || kv_table_rows.ne[0] < batch) {
        throw std::logic_error("QSA pass metadata does not match the bound batch");
    }

    const auto projection = workspace::text_attention_projection(work_, config_, T);
    auto qsa              = workspace::qsa_roots(work_, config_, T);
    Tensor h              = normalized != nullptr ? *normalized : projection.hidden;
    if (normalized == nullptr) ops::rmsnorm(x, w.input_norm, config_.rms_norm_eps, true, h, s);

    Tensor q_flat    = projection.query.view({query_w, T});
    Tensor gate_flat = projection.gate.view({query_w, T});
    Tensor k_flat    = projection.key.view({key_w, T});
    Tensor v_flat    = projection.value.view({key_w, T});
    attention_projection(h, p, q_flat, gate_flat, k_flat, v_flat, work_, s);
    if (loop_hook) {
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
    // The artifact keeps the indexer's two matrices in their own parents, so each is one Linear
    // segment instead of a merged parent no Op overload could take.
    project(h, indexer.query, qsa.index_query, work_, s);
    project(h, indexer.key, qsa.index_key, work_, s);
    nan_probe_tensor("qsa-proj-q", q_flat, 100 + std::size_t(fidx), s);

    ops::QsaProjectionView projected{
        q_flat.view({head_dim, query_hd, width, batch}),
        k_flat.view({head_dim, kv_heads, width, batch}),
        v_flat.view({head_dim, kv_heads, width, batch}),
        qsa.index_query.view({index_hd, 4, width, batch}),
        qsa.index_key.view({index_hd, width, batch}),
    };
    const ops::QsaBatchView batch_view{positions, valid_columns, kv_table_rows};
    // Two norms of 256 for the mixer's heads and two of 128 for the indexer's, all unit-offset.
    const ops::QsaPrepareParameters prepare_parameters{
        p.query_norm, p.key_norm, indexer.query_norm, indexer.key_norm,
        config_.rms_norm_eps, config_.rope_parameters->rope_theta,
    };
    auto* stream_runtime =
        const_cast<text_arch::QsaStreamRuntime*>(batch_text_kv_->qsa_stream_runtime());
    const bool streamed = stream_runtime != nullptr && stream_runtime->enabled();
    text_arch::QsaStreamLayerRuntime* stream_layer = nullptr;
    if (streamed) {
        stream_layer = &stream_runtime->layer(static_cast<std::uint32_t>(fidx));
    }
    // One cache view for both planes: the index plane is addressed through the main cache's own
    // block table, which prepare itself requires to be the identical tensor. Streamed mode has no
    // paged main K/V planes; its authority is the per-layer host/slot view above.
    PagedKVBatchLayerView main_cache{};
    ops::QsaIndexCacheView index_cache{};
    ops::QsaCacheView cache{};
    if (!streamed) {
        main_cache = batch_text_kv_->batch_layer_view(static_cast<std::uint32_t>(fidx));
        index_cache = {
            batch_text_kv_->qsa_index_layer(static_cast<std::uint32_t>(fidx)),
            main_cache.block_tables,
        };
        cache = {main_cache, index_cache};
    }
    const ops::QsaRawRecordWriteView records{
        qsa.record_keys.view({index_hd, width, batch}),
        qsa.record_rope.view({3, width, batch}),
        *active_qsa_offsets_,
    };
    const ops::QsaTailStateView before = qsa_tail_view(fidx, source_slots);

    // `query` and `index_query` exactly alias their projections, which prepare admits: it is the
    // normalization and rotation of that same storage, not a second buffer.
    auto& qsa_timer = qsa_op_timer();
    qsa_timer.begin(s);
    // Diagnostic only (NINFER_QSA_TIER_TIMING): split the tiered resolver+upload span from the
    // sparse-GQA span so a slow prefill chunk can be attributed to the pager or the attention Op.
    const bool qsa_tier_timing =
        streamed && stream_layer->tiered() &&
        std::getenv("NINFER_QSA_TIER_TIMING") != nullptr;
    cudaEvent_t qsa_tier_ev0 = nullptr, qsa_tier_ev1 = nullptr, qsa_tier_ev2 = nullptr;
    if (qsa_tier_timing) {
        (void)cudaEventCreate(&qsa_tier_ev0);
        (void)cudaEventCreate(&qsa_tier_ev1);
        (void)cudaEventCreate(&qsa_tier_ev2);
        (void)cudaEventRecord(qsa_tier_ev0, s);
    }
    Tensor prepared_query      = projected.query;
    Tensor prepared_index_query = projected.index_query;
    // task-55 (Tree-16 QSA tree-aware verify, BF16 non-streamed paged dense-equivalent subset).
    // When a tree verify binding is bound for this pass: stage the tree columns into QSA VRAM
    // scratch with ops::qsa_prepare over a scratch paged cache (no persistent KV/index/tail
    // write), gather the prepared K/V columns into the dense-tree per-lane column scratch
    // (rows[b].kv_k/kv_v + fidx*stride), run the masked dense tree GQA over the persistent
    // committed prefix [0, base) + visible ancestor columns, apply the output gate, and return
    // through the normal output projection. The dense-equivalent subset requires every row
    // base + live_T <= 4 * selection_blocks (the indexer then selects all blocks, so QSA chain
    // sparse attention == dense masked attention). Longer prefixes, rk4v4/other storages and
    // streamed host-tier QSA stay on the chain verifier (the gate keeps them there; a binding
    // outside the subset throws here instead of silently corrupting persistent state).
    if (ph == Phase::Verify && tree16_attention_ != nullptr && active_sequence_batch_ != 0) {
        namespace qd = ops::detail::qsa;
        if constexpr (!qd::qsa_tree16_device_ready) {
            throw std::logic_error(
                "qsa_mix: Tree-16 QSA tree-aware verify device path is not available");
        } else {
            const Tree16AttentionBinding& tb = *tree16_attention_;
            // task-89 (Tree-16 verify rectangle trim): `width` is the active verify width
            // (active_sequence_width_ == tb.columns == T: W = k+1 untrimmed, or the EV-selected
            // T < k+1 under the trim, batch == 1). Every scratch table, the raw/rope record
            // tensors, gather, masked attention and the output gate below are sized by `width`;
            // the scratch view's columns (and qsa_tree16_stream_info().columns) follow this W,
            // and qsa_tree16_acquire_scratch reuses its maximum-width allocation across W changes
            // (only the view offsets and holder.view.columns change). The round meta cache key
            // includes `width`, so a W change with the same frame pointers cannot reuse stale
            // host metadata or skip the scratch-table uploads.
            if (streamed) {
                if (!qd::qsa_tree16_streamed_device_ready)
                    throw std::logic_error(
                        "qsa_mix: QSA tree-aware verify streamed subset is not available; keep "
                        "chain");
                if (stream_layer == nullptr)
                    throw std::logic_error(
                        "qsa_mix: QSA tree-aware verify streamed layer runtime is missing");
            }
            const KvCacheStorage tree_storage =
                streamed ? stream_runtime->storage() : main_cache.storage;
            const bool rk4v4 = tree_storage == KvCacheStorage::RotatedInt4KeyInt4ValueGroup64;
            if (tree_storage != KvCacheStorage::BFloat16 &&
                !(rk4v4 && qd::qsa_tree16_rk4v4_device_ready))
                throw std::logic_error(
                    "qsa_mix: QSA tree-aware verify supports only BF16 or rk4v4 paged/streamed "
                    "KV; keep chain");
            if (state_only)
                throw std::logic_error("qsa_mix: QSA tree-aware verify cannot run state_only");
            const int head_dim_v = static_cast<int>(head_dim);
            const int query_hd_v = static_cast<int>(query_hd);
            const int kv_heads_v = static_cast<int>(kv_heads);
            if (head_dim_v != 256 || (kv_heads_v != 1 && kv_heads_v != 2) ||
                (query_hd_v != 12 && query_hd_v != 16 && query_hd_v != 24) || batch > 8 ||
                width > 16) {
                throw std::logic_error("qsa_mix: QSA tree-aware verify head geometry unsupported");
            }
            if (tb.kv_layer_stride_bytes == 0)
                throw std::logic_error(
                    "qsa_mix: QSA tree-aware verify needs per-lane KV column scratch");
            int base_host[8] = {};
            int live_host[8] = {};
            int table_rows_host[8] = {};
            for (int b = 0; b < batch; ++b) {
                const Tree16AttentionRow& row = tb.rows[b];
                if (row.cache_positions == nullptr || row.visible == nullptr ||
                    row.valid_nodes == nullptr || row.kv_k == nullptr || row.kv_v == nullptr)
                    throw std::logic_error(
                        "qsa_mix: QSA tree-aware verify binding row is incomplete");
            }
            const bool tree_timing = qsa_tree16_timing_enabled();
            using TreeClock = std::chrono::steady_clock;
            const TreeClock::time_point tree_t0 =
                tree_timing ? TreeClock::now() : TreeClock::time_point{};
            TreeClock::time_point tree_t_meta = tree_t0;
            TreeClock::time_point tree_t_upload = tree_t0;
            TreeClock::time_point tree_t_prefix = tree_t0;
            TreeClock::time_point tree_t_prepare = tree_t0;
            TreeClock::time_point tree_t_gather = tree_t0;
            TreeClock::time_point tree_t_attn = tree_t0;
            auto& meta_cache = qsa_tree16_verify_meta_cache();
            const bool meta_hit =
                meta_cache.hits(fidx) && meta_cache.payload.binding == &tb &&
                meta_cache.payload.batch == batch && meta_cache.payload.width == width &&
                meta_cache.payload.streamed == streamed && meta_cache.payload.rk4v4 == rk4v4 &&
                meta_cache.payload.kv_table_rows ==
                    static_cast<const std::int32_t*>(kv_table_rows.data) &&
                [&] {
                    for (int b = 0; b < batch; ++b) {
                        if (meta_cache.payload.cache_positions[b] !=
                                tb.rows[b].cache_positions ||
                            meta_cache.payload.valid_nodes[b] != tb.rows[b].valid_nodes)
                            return false;
                    }
                    return true;
                }();
            if (meta_hit) {
                for (int b = 0; b < batch; ++b) {
                    base_host[b] = meta_cache.payload.base_host[b];
                    live_host[b] = meta_cache.payload.live_host[b];
                    table_rows_host[b] = meta_cache.payload.table_rows_host[b];
                }
            } else {
                for (int b = 0; b < batch; ++b) {
                    const Tree16AttentionRow& row = tb.rows[b];
                    if (cudaMemcpyAsync(&base_host[b], row.cache_positions, sizeof(std::int32_t),
                                        cudaMemcpyDeviceToHost, s) != cudaSuccess ||
                        cudaMemcpyAsync(&live_host[b], row.valid_nodes, sizeof(std::int32_t),
                                        cudaMemcpyDeviceToHost, s) != cudaSuccess)
                        throw std::runtime_error("qsa_mix tree verify: row metadata read failed");
                }
                if (cudaMemcpyAsync(table_rows_host, kv_table_rows.data,
                                    static_cast<std::size_t>(batch) * sizeof(std::int32_t),
                                    cudaMemcpyDeviceToHost, s) != cudaSuccess)
                    throw std::runtime_error("qsa_mix tree verify: table-row metadata read failed");
                if (cudaStreamSynchronize(s) != cudaSuccess)
                    throw std::runtime_error("qsa_mix tree verify: row metadata sync failed");
            }
            if (tree_timing) tree_t_meta = TreeClock::now();
            const int selection_blocks = static_cast<int>(config_.indexer->selection_blocks());
            const int visible_limit = qd::qsa_tree16_dense_subset_visible_limit(selection_blocks);
            int max_table_row = 0;
            int max_logical_pages = 1;
            for (int b = 0; b < batch; ++b) {
                if (base_host[b] < 0 || live_host[b] < 1 || live_host[b] > width ||
                    table_rows_host[b] < 0 || table_rows_host[b] >= 64 ||
                    base_host[b] + live_host[b] > visible_limit) {
                    throw std::logic_error(
                        "qsa_mix: QSA tree-aware verify dense-equivalent subset needs every row "
                        "base + live_T <= 4 * selection_blocks (and valid live/table-row "
                        "metadata); keep this round on the chain verifier");
                }
                max_table_row = std::max(max_table_row, table_rows_host[b]);
                max_logical_pages =
                    std::max(max_logical_pages, (base_host[b] + width + 63) / 64);
            }
            if (streamed) {
                // Shadow geometry is stable across the dense-equivalent subset: pages cover the
                // full 4*S visible limit so the scratch is allocated once (streamed shadow cache
                // carries both the prefix [0, base) and the staged columns).
                max_logical_pages = std::max(1, (visible_limit + 63) / 64);
                for (int b = 0; b < batch; ++b) {
                    for (int c = b + 1; c < batch; ++c) {
                        if (table_rows_host[b] == table_rows_host[c])
                            throw std::logic_error(
                                "qsa_mix: QSA streamed tree verify needs distinct table rows");
                    }
                }
            }
            const int pages_per_row = streamed ? max_logical_pages : 2;
            const int layers_cap = static_cast<int>(config_.num_hidden_layers);
            std::string scratch_error;
            const auto scratch = qd::qsa_tree16_acquire_scratch(
                layers_cap, static_cast<int>(width), static_cast<int>(batch), head_dim_v,
                kv_heads_v, max_logical_pages, max_table_row + 1, pages_per_row, tree_storage,
                &scratch_error);
            if (scratch.raw_records == nullptr)
                throw std::runtime_error("qsa_mix tree verify: QSA tree scratch unavailable: " +
                                         scratch_error);
            if (fidx < 0 || fidx >= scratch.layers)
                throw std::runtime_error(
                    "qsa_mix tree verify: layer index exceeds QSA tree scratch");
            if (!qd::qsa_tree16_record_layer_meta(fidx, indexer.key_norm.data,
                                                  prepare_parameters.rms_epsilon,
                                                  prepare_parameters.rope_theta,
                                                  prepare_parameters.norm_unit_offset))
                throw std::runtime_error("qsa_mix tree verify: layer prepare metadata rejected");
            // Host-built scratch block table: each lane's two physical pages (2*b, 2*b+1) cover
            // the logical pages touched by [base, base+columns); every other entry stays -1.
            std::vector<std::int32_t> block_table_host(
                static_cast<std::size_t>(max_table_row + 1) * max_logical_pages, -1);
            std::vector<std::int32_t> base_host4(static_cast<std::size_t>(batch));
            std::vector<std::int32_t> stage_positions(static_cast<std::size_t>(width) * batch);
            for (int b = 0; b < batch; ++b) {
                const int table_row = table_rows_host[b];
                if (streamed) {
                    // Streamed shadow: every logical page of the row maps into its own shadow
                    // pages [b*pages_per_row, (b+1)*pages_per_row). Prefix tokens are copied from
                    // the stream authority into them; qsa_prepare stages base..base+width-1.
                    for (int lp = 0; lp < max_logical_pages; ++lp) {
                        block_table_host[static_cast<std::size_t>(table_row) * max_logical_pages +
                                          lp] = b * pages_per_row + lp;
                    }
                } else {
                    const int first_page = base_host[b] >> 6;
                    for (int lp = first_page; lp * 64 < base_host[b] + width; ++lp) {
                        const int rel = lp - first_page;
                        if (rel < 0 || rel > 1)
                            throw std::logic_error(
                                "qsa_mix tree verify: staging window exceeds 2 pages");
                        block_table_host[static_cast<std::size_t>(table_row) * max_logical_pages +
                                          lp] = 2 * b + rel;
                    }
                }
                base_host4[static_cast<std::size_t>(b)] = base_host[b];
                for (int col = 0; col < width; ++col)
                    stage_positions[static_cast<std::size_t>(col) +
                                    static_cast<std::size_t>(width) * b] = base_host[b] + col;
            }
            const auto upload = [&](void* destination, const void* source, std::size_t bytes) {
                if (cudaMemcpyAsync(destination, source, bytes, cudaMemcpyHostToDevice, s) !=
                    cudaSuccess)
                    throw std::runtime_error("qsa_mix tree verify: scratch upload failed");
            };
            // The scratch tables contain only this round's base positions / table rows / width;
            // they stay valid for every later layer unless the scratch allocation changed.
            const bool scratch_match =
                meta_hit && meta_cache.payload.block_tables == scratch.block_tables &&
                meta_cache.payload.stage_positions == scratch.stage_positions &&
                meta_cache.payload.base_positions == scratch.base_positions &&
                meta_cache.payload.offsets_zero == scratch.offsets_zero &&
                meta_cache.payload.logical_pages == max_logical_pages &&
                meta_cache.payload.table_rows_cap == scratch.table_rows_cap;
            if (!scratch_match) {
                upload(scratch.block_tables, block_table_host.data(), block_table_host.size() * 4);
                upload(scratch.stage_positions, stage_positions.data(), stage_positions.size() * 4);
                upload(scratch.base_positions, base_host4.data(), base_host4.size() * 4);
                // Record offsets are read-only for qsa_prepare (always zero); clear them with the
                // rest of the round's scratch tables so the memset is not repeated per layer.
                if (cudaMemsetAsync(scratch.offsets_zero, 0,
                                    static_cast<std::size_t>(batch) * sizeof(std::int32_t), s) !=
                    cudaSuccess)
                    throw std::runtime_error("qsa_mix tree verify: scratch offsets clear failed");
            }
            {
                QsaTree16VerifyMeta payload{};
                payload.binding = &tb;
                payload.batch = batch;
                payload.width = width;
                payload.streamed = streamed;
                payload.rk4v4 = rk4v4;
                payload.kv_table_rows = static_cast<const std::int32_t*>(kv_table_rows.data);
                for (int b = 0; b < batch; ++b) {
                    payload.cache_positions[b] = tb.rows[b].cache_positions;
                    payload.valid_nodes[b] = tb.rows[b].valid_nodes;
                    payload.base_host[b] = base_host[b];
                    payload.live_host[b] = live_host[b];
                    payload.table_rows_host[b] = table_rows_host[b];
                }
                payload.block_tables = scratch.block_tables;
                payload.stage_positions = scratch.stage_positions;
                payload.base_positions = scratch.base_positions;
                payload.offsets_zero = scratch.offsets_zero;
                payload.logical_pages = max_logical_pages;
                payload.table_rows_cap = scratch.table_rows_cap;
                meta_cache.store(fidx, payload);
            }
            if (tree_timing) tree_t_upload = TreeClock::now();
            if (streamed) {
                // task-66: copy persistent prefix tokens [0, base) from the stream authority into
                // the shadow paged cache. Tiered host: pin chunks of blocks into the pinned window
                // and read via its slot table; non-tiered host pool / device-resident: direct
                // block pointer. No stream-authority bytes are written during verify.
                if (stream_layer->tiered()) {
                    auto* tier = stream_layer->host_tier.get();
                    const std::uint64_t window_blocks = tier->window_blocks();
                    const int chunk_cap = static_cast<int>(
                        std::max<std::uint64_t>(1, window_blocks / 2));
                    for (int b = 0; b < batch; ++b) {
                        const int base = base_host[b];
                        if (base <= 0) continue;
                        const int blocks_total = (base + 3) / 4;
                        const int table_row = table_rows_host[b];
                        for (int g0 = 0; g0 < blocks_total;) {
                            const int count = std::min(chunk_cap, blocks_total - g0);
                            std::vector<std::uint64_t> globals(static_cast<std::size_t>(count));
                            for (int i = 0; i < count; ++i)
                                globals[static_cast<std::size_t>(i)] =
                                    static_cast<std::uint64_t>(table_row) *
                                        static_cast<std::uint64_t>(
                                            stream_runtime->blocks_per_row()) +
                                    static_cast<std::uint64_t>(g0 + i);
                            tier->pin_blocks(globals.data(), globals.size(), s);
                            qd::QsaTree16StreamPrefixArgs pa{};
                            pa.storage = tree_storage;
                            pa.k_pages = scratch.k_pages;
                            pa.v_pages = scratch.v_pages;
                            pa.k_scales = scratch.k_scales;
                            pa.v_scales = scratch.v_scales;
                            pa.pages_per_row = pages_per_row;
                            pa.row_index = b;
                            pa.table_row = table_row;
                            pa.first_block = g0;
                            pa.block_count = count;
                            pa.base = base;
                            pa.kv_heads = kv_heads_v;
                            pa.blocks_per_row = stream_runtime->blocks_per_row();
                            pa.stream_block_base = tier->window_device_base();
                            pa.stream_slot_table = tier->device_slot_table();
                            qd::qsa_tree16_stream_copy_prefix(pa, s);
                            // Publish an event after the copy kernel so a later pin/evict waits
                            // for these window reads before reusing the slots.
                            tier->record_window_release(s);
                            g0 += count;
                        }
                    }
                } else {
                    const std::uint8_t* src_base = nullptr;
                    if (stream_layer->device_resident) {
                        src_base = stream_layer->state->slots();
                    } else if (stream_layer->host != nullptr) {
                        src_base = stream_layer->host->device_view();
                    } else {
                        throw std::logic_error(
                            "qsa_mix: QSA streamed tree verify has no stream KV authority");
                    }
                    for (int b = 0; b < batch; ++b) {
                        const int base = base_host[b];
                        if (base <= 0) continue;
                        qd::QsaTree16StreamPrefixArgs pa{};
                        pa.storage = tree_storage;
                        pa.k_pages = scratch.k_pages;
                        pa.v_pages = scratch.v_pages;
                        pa.k_scales = scratch.k_scales;
                        pa.v_scales = scratch.v_scales;
                        pa.pages_per_row = pages_per_row;
                        pa.row_index = b;
                        pa.table_row = table_rows_host[b];
                        pa.first_block = 0;
                        pa.block_count = (base + 3) / 4;
                        pa.base = base;
                        pa.kv_heads = kv_heads_v;
                        pa.blocks_per_row = stream_runtime->blocks_per_row();
                        pa.stream_block_base = src_base;
                        pa.stream_slot_table = nullptr;
                        qd::qsa_tree16_stream_copy_prefix(pa, s);
                    }
                }
            }
            if (tree_timing) tree_t_prefix = TreeClock::now();
            const int pages = scratch.pages;
            Tensor scratch_k = rk4v4
                                   ? Tensor(scratch.k_pages, DType::U8, {128, 64, kv_heads_v, pages})
                                   : Tensor(scratch.k_pages, DType::BF16,
                                            {head_dim_v, 64, kv_heads_v, pages});
            Tensor scratch_v = rk4v4
                                   ? Tensor(scratch.v_pages, DType::U8, {128, 64, kv_heads_v, pages})
                                   : Tensor(scratch.v_pages, DType::FP16,
                                            {head_dim_v, 64, kv_heads_v, pages});
            Tensor scratch_k_scale =
                rk4v4 ? Tensor(scratch.k_scales, DType::FP16, {4, 64, kv_heads_v, pages})
                      : Tensor();
            Tensor scratch_v_scale =
                rk4v4 ? Tensor(scratch.v_scales, DType::FP16, {4, 64, kv_heads_v, pages})
                      : Tensor();
            Tensor scratch_index(scratch.index_keys, DType::BF16, {128, 16, 1, pages});
            Tensor scratch_table(scratch.block_tables, DType::I32,
                                 {max_logical_pages, max_table_row + 1});
            Tensor scratch_positions(scratch.stage_positions, DType::I32,
                                     {static_cast<int>(width), static_cast<int>(batch)});
            Tensor scratch_offsets(scratch.offsets_zero, DType::I32,
                                   {static_cast<int>(batch)});
            PagedKVBatchLayerView scratch_main{};
            scratch_main.k_pages = scratch_k;
            scratch_main.v_pages = scratch_v;
            scratch_main.k_scale_pages = scratch_k_scale;
            scratch_main.v_scale_pages = scratch_v_scale;
            scratch_main.block_tables = scratch_table;
            scratch_main.head_dim = head_dim_v;
            scratch_main.num_kv_heads = kv_heads_v;
            scratch_main.storage = tree_storage;
            const ops::QsaIndexCacheView scratch_index_cache{scratch_index, scratch_table};
            const ops::QsaCacheView scratch_cache{scratch_main, scratch_index_cache};
            const ops::QsaBatchView scratch_batch{scratch_positions, valid_columns,
                                                  kv_table_rows};
            auto* raw_layer = scratch.raw_records +
                              static_cast<std::size_t>(fidx) * scratch.raw_layer_bytes;
            auto* rope_layer = scratch.rope_records +
                               static_cast<std::size_t>(fidx) * scratch.rope_layer_bytes;
            Tensor scratch_records_raw(
                raw_layer, DType::BF16,
                {128, static_cast<int>(width), static_cast<int>(batch)});
            Tensor scratch_records_rope(
                rope_layer, DType::I32,
                {3, static_cast<int>(width), static_cast<int>(batch)});
            const ops::QsaRawRecordWriteView scratch_records{
                scratch_records_raw, scratch_records_rope, scratch_offsets};
            // Staging prepare: qsa_prepare over the scratch paged cache writes normed/RoPE K/V
            // into scratch pages at physical staging cells base+column, plus scratch index
            // leaves and the raw index-key records. Persistent main/index/tail authority is
            // untouched (the persistent tail `before` is read-only input for a straddling block).
            ops::qsa_prepare(projected, prepare_parameters, scratch_batch, rope, before,
                             scratch_cache, scratch_records, prepared_query,
                             prepared_index_query, execution);
            if (tree_timing) tree_t_prepare = TreeClock::now();
            // Gather the prepared K/V columns into the dense-tree per-lane column scratch
            // (kv_k/kv_v + fidx * kv_layer_stride_bytes): K BF16 / V FP16.
            qd::QsaTree16GatherArgs gather{};
            gather.k_pages = scratch.k_pages;
            gather.v_pages = scratch.v_pages;
            gather.k_scales = scratch.k_scales;
            gather.v_scales = scratch.v_scales;
            gather.storage = tree_storage;
            gather.kv_stage = rk4v4
                                  ? scratch.kv_stage + static_cast<std::size_t>(fidx) *
                                                            scratch.kv_stage_layer_bytes
                                  : nullptr;
            gather.columns = static_cast<int>(width);
            gather.batch = static_cast<int>(batch);
            gather.head_dim = head_dim_v;
            gather.kv_heads = kv_heads_v;
            gather.pages_per_row = pages_per_row;
            for (int b = 0; b < batch; ++b) {
                const Tree16AttentionRow& row = tb.rows[b];
                gather.base[b] = base_host[b];
                gather.first_page[b] = streamed ? 0 : (base_host[b] >> 6);
                gather.k_out[b] = static_cast<std::uint8_t*>(row.kv_k) +
                                  static_cast<std::size_t>(fidx) * tb.kv_layer_stride_bytes;
                gather.v_out[b] = static_cast<std::uint8_t*>(row.kv_v) +
                                  static_cast<std::size_t>(fidx) * tb.kv_layer_stride_bytes;
            }
            qd::qsa_tree16_gather_kv_columns(gather, s);
            if (tree_timing) tree_t_gather = TreeClock::now();
            qsa_timer.mark(1, s);
            // Dense masked tree GQA over the committed BF16 paged main cache [0, base) + the
            // visible ancestor columns. Matches the chain QSA sparse attention in the
            // dense-equivalent subset.
            Tensor attention = qsa.attention.view({head_dim, query_hd, width, batch});
            const int persistent_logical_pages = streamed ? 0 : main_cache.block_tables.ne[0];
            // Streamed rounds read prefix [0, base) + staged columns from the QSA shadow paged
            // cache; non-streamed rounds read the persistent paged main cache for the prefix.
            const int attn_logical_pages = streamed ? max_logical_pages : persistent_logical_pages;
            const Tensor& attn_k_pages = streamed ? scratch_k : main_cache.k_pages;
            const Tensor& attn_v_pages = streamed ? scratch_v : main_cache.v_pages;
            const Tensor& attn_k_scale = streamed ? scratch_k_scale : main_cache.k_scale_pages;
            const Tensor& attn_v_scale = streamed ? scratch_v_scale : main_cache.v_scale_pages;
            const auto* attn_tables =
                streamed ? scratch.block_tables
                         : static_cast<const std::int32_t*>(main_cache.block_tables.data);
            const std::size_t q_row_elems = static_cast<std::size_t>(head_dim_v) *
                                            static_cast<std::size_t>(query_hd_v) *
                                            static_cast<std::size_t>(width);
            const float attention_scale =
                1.0f / std::sqrt(static_cast<double>(head_dim_v));
            const auto* table_rows_ptr =
                static_cast<const std::int32_t*>(kv_table_rows.data);
            for (int row = 0; row < batch; ++row) {
                const Tree16AttentionRow& tr = tb.rows[row];
                auto* k_scratch = static_cast<std::uint8_t*>(tr.kv_k) +
                                  static_cast<std::size_t>(fidx) * tb.kv_layer_stride_bytes;
                auto* v_scratch = static_cast<std::uint8_t*>(tr.kv_v) +
                                  static_cast<std::size_t>(fidx) * tb.kv_layer_stride_bytes;
                const auto* q_row = static_cast<const std::uint16_t*>(prepared_query.data) +
                                    static_cast<std::size_t>(row) * q_row_elems;
                auto* out_row = static_cast<std::uint16_t*>(attention.data) +
                                static_cast<std::size_t>(row) * q_row_elems;
                if (rk4v4) {
                    qd::QsaTree16Rk4v4AttentionArgs attn{};
                    attn.query = q_row;
                    attn.k_columns = k_scratch;
                    attn.v_columns = v_scratch;
                    attn.cache_positions = tr.cache_positions;
                    attn.visible = tr.visible;
                    attn.valid_nodes = tr.valid_nodes;
                    attn.k_pages = attn_k_pages.data;
                    attn.v_pages = attn_v_pages.data;
                    attn.k_scale_pages = attn_k_scale.data;
                    attn.v_scale_pages = attn_v_scale.data;
                    attn.k_token_stride = attn_k_pages.nb[1];
                    attn.k_head_stride = attn_k_pages.nb[2];
                    attn.k_page_stride = attn_k_pages.nb[3];
                    attn.v_token_stride = attn_v_pages.nb[1];
                    attn.v_head_stride = attn_v_pages.nb[2];
                    attn.v_page_stride = attn_v_pages.nb[3];
                    attn.ks_token_stride = attn_k_scale.nb[1];
                    attn.ks_head_stride = attn_k_scale.nb[2];
                    attn.ks_page_stride = attn_k_scale.nb[3];
                    attn.vs_token_stride = attn_v_scale.nb[1];
                    attn.vs_head_stride = attn_v_scale.nb[2];
                    attn.vs_page_stride = attn_v_scale.nb[3];
                    attn.block_tables = attn_tables;
                    attn.table_row = table_rows_ptr + row;
                    attn.columns = static_cast<int>(width);
                    attn.kv_heads = kv_heads_v;
                    attn.query_heads = query_hd_v;
                    attn.logical_pages = attn_logical_pages;
                    attn.scale = attention_scale;
                    attn.out = out_row;
                    qd::qsa_tree16_attention_masked_rk4v4(attn, s);
                } else {
                    strata::kernels::df2_tree16_attention_masked_bf16(
                        q_row, k_scratch, v_scratch, tr.cache_positions, tr.visible,
                        tr.valid_nodes, attn_k_pages.data, attn_v_pages.data, attn_tables,
                        table_rows_ptr + row, head_dim_v, query_hd_v, kv_heads_v,
                        static_cast<int>(width), 1, attn_logical_pages, attention_scale,
                        out_row, s);
                }
            }
            if (tree_timing) tree_t_attn = TreeClock::now();
            // Output gate (same as the dense reference arm).
            {
                Tensor gated_out = attention.view({head_dim, query_hd, T});
                ops::sigmoid_mul(gate_flat.view({head_dim, query_hd, T}), gated_out, s);
            }
            qsa_timer.mark(2, s);
            qsa_timer.mark(3, s);
            qsa_timer.mark(4, s);
            qsa_timer.end(s, fidx);
            {
                Tensor attn_out = qsa.attention.view({query_w, T});
                if (normalized != nullptr) {
                    ops::linear(attn_out, p.output.weight, x, p.output.policy, work_, s);
                } else if (ops::w4a8_supported(p.output.weight, T)) {
                    ops::w4a8_linear_add(attn_out, p.output.weight, x, work_, s);
                } else {
                    ops::linear_add(attn_out, p.output.weight, x, p.output.policy, work_, s);
                }
                if (loop_hook)
                    ninfer::loop::loop_lora_add_bf16(
                        attn_out.data, loop_QW, x.data, loop_N, loop_hook_pass_,
                        loop_hook_layer_, ninfer::loop::LoopTarget::kQsaO, T, s);
            }
            if (tree_timing) {
                const auto tree_ms = [](TreeClock::time_point a, TreeClock::time_point b) {
                    return std::chrono::duration<double, std::milli>(b - a).count();
                };
                const TreeClock::time_point tree_t_out = TreeClock::now();
                std::fprintf(stderr,
                             "[qsa-tree-t] layer=%d batch=%d width=%d meta=%.3f upload=%.3f "
                             "prefix=%.3f prepare=%.3f gather=%.3f attn=%.3f out=%.3f total=%.3f "
                             "ms meta_reused=%d streamed=%d\n",
                             fidx, static_cast<int>(batch), static_cast<int>(width),
                             tree_ms(tree_t0, tree_t_meta), tree_ms(tree_t_meta, tree_t_upload),
                             tree_ms(tree_t_upload, tree_t_prefix),
                             tree_ms(tree_t_prefix, tree_t_prepare),
                             tree_ms(tree_t_prepare, tree_t_gather),
                             tree_ms(tree_t_gather, tree_t_attn),
                             tree_ms(tree_t_attn, tree_t_out), tree_ms(tree_t0, tree_t_out),
                             meta_hit ? 1 : 0, streamed ? 1 : 0);
                std::fflush(stderr);
            }
            static int tree16_log_count = 0;
            if (tree16_log_count < 256) {
                ++tree16_log_count;
                std::fprintf(stderr,
                             "[qsa-tree16] layer=%d columns=%d batch=%d base0=%d live0=%d "
                             "mode=%s-%sdense-equivalent\n",
                             fidx, static_cast<int>(width), static_cast<int>(batch),
                             base_host[0], live_host[0], rk4v4 ? "rk4v4" : "bf16",
                             streamed ? "streamed-" : "");
                std::fflush(stderr);
            }
            return;
        }
    }
    bool tier_window_direct = false;
    std::uint64_t tier_visible_blocks = 0;  // tiered prepare's host-visible prefix, in 4-token blocks
    ops::detail::qsa::QsaDirectDecision direct_decision{};
    // task-28: A3 slot-budget chunking stays opt-in (diagnostic/safety net); the default answer
    // to an overflowing direct pass is the demand group path.
    static const bool qsa_overflow_chunk = [] {
        const char* value = std::getenv("NINFER_QSA_OVERFLOW_CHUNK");
        return value != nullptr && value[0] != '\0' && value[0] != '0';
    }();
    if (streamed) {
        ops::QsaPrepareStreamCache stream_prepare{
            stream_runtime->storage(),
            stream_runtime->kv_heads(),
            stream_runtime->blocks_per_row(),
            stream_layer->tiered() || stream_layer->device_resident
                ? nullptr
                : static_cast<std::uint8_t*>(stream_layer->host->device_view()),
            stream_layer->state->slots(),
            stream_layer->state->map().page_table,
            stream_layer->index_keys,
        };
        stream_prepare.index_key_scales = stream_layer->index_key_scales;
        stream_prepare.index_key_bits = stream_layer->index_key_bits;
        stream_prepare.index_coarse_keys = stream_layer->index_coarse_keys;
        stream_prepare.index_coarse_scales = stream_layer->index_coarse_scales;
        stream_prepare.index_max_concurrency = stream_runtime->index_max_concurrency();
        stream_prepare.index_active_lanes = stream_runtime->index_active_lanes();
        if (stream_layer->tiered()) {
            const auto tier_t0 = std::chrono::steady_clock::now();
            auto* tier = stream_layer->host_tier.get();
            int pass_visible_host = active_qsa_visible_tokens_;
            // P4.2d: the verify rectangle's callers supply Host mirrors of its positions/valid
            // columns (see TargetVerifyFrameView). Derive the "whole visible prefix pinned" bound
            // from them for width>1 too, so a captured verify records the direct branch instead of
            // the D2H + stream-synchronise metadata fallback. The GQA `pass_visible` below still
            // reads active_qsa_visible_tokens_ (0 here), keeping its capacity envelope unchanged.
            if ((width == 1 || (active_qsa_visible_tokens_ <= 0 && window_capture())) &&
                active_qsa_positions_host_.size() >=
                    static_cast<std::size_t>(width) * batch &&
                (width == 1 ||
                 active_valid_columns_host_.size() >= static_cast<std::size_t>(batch))) {
                for (int b = 0; b < batch; ++b) {
                    const int live =
                        width == 1
                            ? 1
                            : std::min(width, active_valid_columns_host_[static_cast<std::size_t>(b)]);
                    for (int t = 0; t < live; ++t) {
                        const int p = active_qsa_positions_host_[
                            static_cast<std::size_t>(b) * width + t];
                        if (p >= 0) pass_visible_host = std::max(pass_visible_host, p + 1);
                    }
                }
            }
            const std::uint64_t visible_blocks =
                pass_visible_host > 0 ? (static_cast<std::uint64_t>(pass_visible_host) + 3) / 4 : 0;
            tier_visible_blocks = visible_blocks;
            // task-83: the host-tier direct branch only needs the rows an active state lane can
            // address. A shrunken StateImage residency (state1..2) makes the startup C8 table
            // (max_concurrency x loop capacity = 16 rows) behave like the C1/C2 equivalent (2..4
            // rows): without this, window/16 = 8192 tokens was the direct-branch ceiling even
            // when only 1..2 state lanes existed. Only active lanes in each loop pass are pinned.
            const auto& loop_now = ninfer::loop::loop_adapter();
            const std::uint32_t loop_capacity =
                loop_now.loaded() && loop_now.num_passes > 0
                    ? static_cast<std::uint32_t>(loop_now.num_passes)
                    : 1U;
            const std::uint32_t active_state_slots =
                state_.active_base_slots() > 0
                    ? static_cast<std::uint32_t>(state_.active_base_slots())
                    : 0U;
            const auto active_rows = ninfer::qsa_active_table_rows(
                stream_runtime->table_rows(), loop_capacity, active_state_slots);
            const std::uint64_t total_rows = active_rows.rows;
            const bool conservative =
                pass_visible_host > 0 && total_rows > 0 &&
                total_rows <= tier->window_blocks() &&
                visible_blocks <= tier->window_blocks() / total_rows;
            static const bool no_tier_window_direct = [] {
                const char* v = std::getenv("NINFER_QSA_NO_TIER_WINDOW_DIRECT");
                return v != nullptr && *v != '\0' && std::strtol(v, nullptr, 10) != 0;
            }();
            // task-28 (three-tier design §3.1): direct branch eligibility is now the default rule
            // instead of the opt-in NINFER_QSA_TIER_DIRECT_GUARD. A pass may use the direct
            // (single resolve + single GQA) branch only when the pinned window covers the visible
            // prefix AND the pass's worst-case selected-block union fits the device slot pool,
            // so the resolver cannot overflow into slot<0 host UVA reads. Otherwise it goes
            // through the demand group path (the resolver-overflow recovery that splits groups
            // and uploads every needed block). NINFER_QSA_OVERFLOW_CHUNK=1 re-admits direct with
            // the A3 chunk loop as an opt-in diagnostic/safety net.
            ops::detail::qsa::QsaDirectInputs direct_in;
            direct_in.window_covers_prefix = conservative;
            direct_in.direct_disabled = no_tier_window_direct;
            direct_in.overflow_chunk = qsa_overflow_chunk;
            direct_in.batch = batch;
            direct_in.width = width;
            direct_in.visible_blocks = visible_blocks;
            direct_in.n_slots = stream_layer->state->n_slots();
            direct_in.selected_blocks = config_.indexer->selection_blocks();
            direct_in.capture_decode = window_capture() && width == 1;
            direct_decision = ops::detail::qsa::qsa_decide_direct(direct_in);
            const bool direct_allowed = direct_decision.direct;
            if (!direct_allowed && !window_capture()) {
                static bool told_demote = false;
                if (!told_demote) {
                    told_demote = true;
                    std::fprintf(stderr,
                                 "[qsa-tier] route=demand width=%d batch=%d visible_blocks=%llu "
                                 "union_bound=%llu n_slots=%d reason=%s\n",
                                 width, batch, static_cast<unsigned long long>(visible_blocks),
                                 static_cast<unsigned long long>(direct_decision.union_bound),
                                 direct_in.n_slots, direct_decision.reason);
                    std::fflush(stderr);
                }
            }
            if (direct_allowed) {
                // Pin the visible prefix. task-98: incremental pin is also safe when the pinned
                // window is smaller than the block table (live 131072 < 1048576). The cache is
                // keyed on window epoch + tier mapping/eviction epoch + active row geometry; any
                // eviction/resize/drop moves an epoch and falls back to a full re-pin. The eager
                // direct branch's conservative condition keeps active visible blocks within the
                // window, so normal token growth only pins the new tail. The captured path keeps
                // its own cache in decode.cpp with the same epoch checks.
                const auto blocks_per_row =
                    static_cast<std::uint64_t>(stream_runtime->blocks_per_row());
                static const bool eager_pin_incremental = [] {
                    const char* value = std::getenv("NINFER_HL_PIN_INCREMENTAL");
                    if (value == nullptr || value[0] == '\0') return false;
                    char* end = nullptr;
                    const long parsed = std::strtol(value, &end, 10);
                    return end != value && parsed != 0;
                }();
                const bool incremental = eager_pin_incremental;
                if (incremental) {
                    // The helper advances the per-row prefix only after pin_blocks() returns and
                    // the tier mapping epoch is unchanged; a failed/evicting pin leaves/clears the
                    // prefix so the next step re-issues full or tail pins safely.
                    text_arch::qsa_eager_pin_incremental_step(
                        stream_layer->eager_pin_cache, tier,
                        ops::detail::qsa::qsa_host_tier_window_epoch(),
                        stream_runtime->table_rows(), blocks_per_row, visible_blocks,
                        active_rows.passes, active_rows.lane_slots, active_rows.max_concurrency,
                        [tier, s](const std::uint64_t* globals, std::size_t count) {
                            tier->pin_blocks(globals, count, s);
                        },
                        [tier]() { return tier->mapping_epoch(); });
                } else {
                    std::vector<std::uint64_t> pins;
                    pins.reserve(static_cast<std::size_t>(total_rows * visible_blocks));
                    for (std::uint32_t pass = 0; pass < active_rows.passes; ++pass) {
                        const std::uint64_t row_base =
                            static_cast<std::uint64_t>(pass) * active_rows.max_concurrency;
                        for (std::uint32_t lane = 0; lane < active_rows.lane_slots; ++lane) {
                            const std::uint64_t r = row_base + lane;
                            if (r >= stream_runtime->table_rows()) continue; // defensive
                            for (std::uint64_t g = 0; g < visible_blocks; ++g)
                                pins.push_back(r * blocks_per_row + g);
                        }
                    }
                    if (!pins.empty()) {
                        tier->pin_blocks(pins.data(), pins.size(), s);
                    }
                }
                // Dirty contract: qsa_prepare_streamed writes each live token's (row, p/4) block
                // through the mapped pinned window, and the tier flushes a victim on eviction only
                // when that slot is marked dirty (read-only upload victims stay clean). The direct
                // branch pins the whole visible prefix but does not evict while
                // visible_blocks <= window/total_rows; at the first demand-path prepare past that
                // bound (window < n_blocks scenes such as C8/1M auto: 32768 blocks, 8 rows) the
                // target pin evicts these very blocks. Without this mark their latest token bytes
                // are dropped instead of written back. Mark exactly what this prepare writes from
                // the host mirrors the direct branch requires; if a caller ever reaches here
                // without them, mark every mapped block so eviction flushes conservatively.
                {
                    const bool host_mirrors =
                        active_qsa_positions_host_.size() >=
                            static_cast<std::size_t>(width) * batch &&
                        active_qsa_table_rows_host_.size() >= static_cast<std::size_t>(batch) &&
                        (width == 1 ||
                         active_valid_columns_host_.size() >= static_cast<std::size_t>(batch));
                    if (host_mirrors) {
                        for (int b = 0; b < batch; ++b) {
                            const int tr =
                                active_qsa_table_rows_host_[static_cast<std::size_t>(b)];
                            if (tr < 0) continue;
                            const int live =
                                width == 1
                                    ? 1
                                    : std::min<int>(
                                          width,
                                          active_valid_columns_host_[static_cast<std::size_t>(b)]);
                            // task-68: one dirty mark per 4-token block instead of one per live
                            // token (positions are consecutive inside a live row, so a block's
                            // tokens are adjacent; marking is idempotent and order-independent).
                            std::uint64_t last_block = ~std::uint64_t(0);
                            for (int t = 0; t < live; ++t) {
                                const int p = active_qsa_positions_host_[
                                    static_cast<std::size_t>(b) * width + t];
                                if (p < 0) continue;
                                const std::uint64_t block =
                                    static_cast<std::uint64_t>(tr) * blocks_per_row +
                                    static_cast<std::uint64_t>(p / 4);
                                if (block == last_block) continue;
                                last_block = block;
                                tier->mark_dirty_global(block);
                            }
                        }
                    } else {
                        static bool told_direct_without_mirrors = false;
                        if (!told_direct_without_mirrors) {
                            told_direct_without_mirrors = true;
                            std::fprintf(stderr,
                                         "[qsa-tier] direct prepare reached without host position "
                                         "mirrors; marking every mapped window block dirty so "
                                         "eviction flushes conservatively\n");
                            std::fflush(stderr);
                        }
                        tier->mark_all_mapped_dirty();
                    }
                }
                stream_prepare.host_window =
                    const_cast<std::uint8_t*>(tier->window_device_base());
                stream_prepare.host_slot_table = tier->device_slot_table();
                ops::qsa_prepare_streamed(projected, prepare_parameters, batch_view, rope, before,
                                          stream_prepare, records, prepared_query,
                                          prepared_index_query, execution);
                tier_window_direct = true;
                if (std::getenv("NINFER_QSA_HOST_TIER_STATS") != nullptr) {
                    const auto tier_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - tier_t0).count();
                    std::fprintf(stderr,
                                 "[qsa-host-prepare] layer=%d tokens=%d w=%d b=%d vis=%d "
                                 "blocks=%llu window=%llu "
                                 "total=%.2fms direct=1\n",
                                 fidx, width * batch, width, batch, pass_visible_host,
                                 static_cast<unsigned long long>(total_rows * visible_blocks),
                                 static_cast<unsigned long long>(tier->window_blocks()), tier_ms);
                    std::fflush(stderr);
                }
            } else if (stream_layer->host_tier->demand_paging_enabled() &&
                       active_qsa_positions_host_.size() >=
                           static_cast<std::size_t>(width) * batch &&
                       active_qsa_table_rows_host_.size() >= static_cast<std::size_t>(batch) &&
                       (active_valid_columns_host_.size() >= static_cast<std::size_t>(batch) ||
                        width == 1)) {
                std::vector<std::int32_t> blocks;
                blocks.reserve(static_cast<std::size_t>(width) * batch);
                for (int b = 0; b < batch; ++b) {
                    const int tr = active_qsa_table_rows_host_[static_cast<std::size_t>(b)];
                    const int live = width == 1
                                         ? 1
                                         : active_valid_columns_host_[static_cast<std::size_t>(b)];
                    for (int t = 0; t < width && t < live; ++t) {
                        const int p = active_qsa_positions_host_[
                            static_cast<std::size_t>(b) * width + t];
                        if (p < 0) continue;
                        const std::int64_t block =
                            std::int64_t(tr) * stream_runtime->blocks_per_row() + (p / 4);
                        if (block < 0 || block >= 2147483647LL)
                            throw std::runtime_error(
                                "qsa_layer host-tier prepare: block id out of range");
                        blocks.push_back(static_cast<std::int32_t>(block));
                    }
                }
                std::sort(blocks.begin(), blocks.end());
                blocks.erase(std::unique(blocks.begin(), blocks.end()), blocks.end());
                if (blocks.size() > tier->window_blocks())
                    throw std::runtime_error(
                        "qsa_layer host-tier prepare: target blocks exceed pinned window");
                std::uint64_t new_needed = 0;
                for (const std::int32_t block : blocks)
                    if (tier->slot_of(static_cast<std::uint64_t>(block)) < 0) ++new_needed;
                std::vector<std::uint64_t> pin_globals(blocks.begin(), blocks.end());
                tier->pin_blocks(pin_globals.data(), pin_globals.size(), s);
                for (const std::int32_t block : blocks)
                    tier->mark_dirty_global(static_cast<std::uint64_t>(block));
                stream_prepare.host_window =
                    const_cast<std::uint8_t*>(tier->window_device_base());
                stream_prepare.host_slot_table = tier->device_slot_table();
                ops::qsa_prepare_streamed(projected, prepare_parameters, batch_view, rope, before,
                                          stream_prepare, records, prepared_query,
                                          prepared_index_query, execution);
                if (std::getenv("NINFER_QSA_HOST_TIER_STATS") != nullptr) {
                    const auto tier_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - tier_t0).count();
                    std::fprintf(stderr,
                                 "[qsa-host-prepare] layer=%d tokens=%d w=%d b=%d vis=%d "
                                 "blocks=%zu window=%llu "
                                 "total=%.2fms direct=hostpin new=%llu\n",
                                 fidx, width * batch, width, batch, pass_visible_host,
                                 blocks.size(),
                                 static_cast<unsigned long long>(tier->window_blocks()), tier_ms,
                                 static_cast<unsigned long long>(new_needed));
                    std::fflush(stderr);
                }
            } else {
            // Pageable D2H copies block inside the CUDA driver until the stream drains. When
            // QSA's metadata fallback runs behind expert doorbell waits, that can hold the
            // submission path the seat-upload thread needs to arm those same doorbells (WDDM
            // deadlock). Land the tiny metadata reads in pinned memory so the copies enqueue
            // asynchronously and the stream synchronize below can make progress.
            const std::size_t position_count = static_cast<std::size_t>(width) * batch;
            const std::size_t row_count = static_cast<std::size_t>(batch);
            PinnedHostBuffer pos_storage(position_count * sizeof(std::int32_t));
            PinnedHostBuffer valid_storage(row_count * sizeof(std::int32_t));
            PinnedHostBuffer table_rows_storage(row_count * sizeof(std::int32_t));
            auto* const pos = static_cast<std::int32_t*>(pos_storage.data());
            auto* const valid = static_cast<std::int32_t*>(valid_storage.data());
            auto* const table_rows = static_cast<std::int32_t*>(table_rows_storage.data());
            if (cudaMemcpyAsync(pos, batch_view.positions.data, position_count * sizeof(std::int32_t),
                                cudaMemcpyDeviceToHost, s) != cudaSuccess ||
                cudaMemcpyAsync(valid, batch_view.valid_columns.data,
                                row_count * sizeof(std::int32_t),
                                cudaMemcpyDeviceToHost, s) != cudaSuccess ||
                cudaMemcpyAsync(table_rows, batch_view.table_rows.data,
                                row_count * sizeof(std::int32_t), cudaMemcpyDeviceToHost, s) !=
                    cudaSuccess)
                throw std::runtime_error("qsa_layer host-tier prepare: metadata read failed");
            if (cudaStreamSynchronize(s) != cudaSuccess)
                throw std::runtime_error("qsa_layer host-tier prepare: metadata sync failed");
            std::vector<std::int32_t> blocks;
            blocks.reserve(position_count);
            for (int b = 0; b < batch; ++b) {
                const int tr = table_rows[b];
                for (int t = 0; t < width; ++t) {
                    if (t >= valid[b]) break;
                    const int p = pos[static_cast<std::size_t>(b) * width + t];
                    if (p < 0) continue;
                    const std::int64_t block =
                        std::int64_t(tr) * stream_runtime->blocks_per_row() + (p / 4);
                    if (block < 0 || block >= 2147483647LL)
                        throw std::runtime_error("qsa_layer host-tier prepare: block id out of range");
                    blocks.push_back(static_cast<std::int32_t>(block));
                }
            }
            std::sort(blocks.begin(), blocks.end());
            blocks.erase(std::unique(blocks.begin(), blocks.end()), blocks.end());
            if (blocks.size() > tier->window_blocks())
                throw std::runtime_error(
                    "qsa_layer host-tier prepare: target blocks exceed pinned window");
            std::vector<std::uint64_t> pin_globals(blocks.begin(), blocks.end());
            tier->pin_blocks(pin_globals.data(), pin_globals.size(), s);
            stream_prepare.host_window =
                const_cast<std::uint8_t*>(tier->window_device_base());
            stream_prepare.host_slot_table = tier->device_slot_table();
            ops::qsa_prepare_streamed(projected, prepare_parameters, batch_view, rope, before,
                                      stream_prepare, records, prepared_query, prepared_index_query,
                                      execution);
            if (cudaStreamSynchronize(s) != cudaSuccess)
                throw std::runtime_error("qsa_layer host-tier prepare: kernel sync failed");
            for (const std::int32_t block : blocks)
                tier->flush_block(static_cast<std::uint64_t>(block));
            if (std::getenv("NINFER_QSA_HOST_TIER_STATS") != nullptr) {
                const auto tier_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - tier_t0).count();
                std::fprintf(stderr,
                             "[qsa-host-prepare] layer=%d tokens=%d blocks=%zu window=%llu "
                             "total=%.2fms\n",
                             fidx, width * batch, blocks.size(),
                             static_cast<unsigned long long>(tier->window_blocks()), tier_ms);
                std::fflush(stderr);
            }
            }
        } else {
            ops::qsa_prepare_streamed(projected, prepare_parameters, batch_view, rope, before,
                                      stream_prepare, records, prepared_query, prepared_index_query,
                                      execution);
        }
    } else {
        ops::qsa_prepare(projected, prepare_parameters, batch_view, rope, before, cache, records,
                         prepared_query, prepared_index_query, execution);
    }
    qsa_meta_probe("after-prepare", fidx, positions, valid_columns, *active_qsa_base_positions_,
                   *active_qsa_offsets_, source_slots, destination_slots, batch, s);
    qsa_timer.mark(1, s);
    qsa_mark(s, "prepare", fidx);
    if (state_only) {
        // task-29 (L39 state-only prune): prepare has written the main KV, the streamed
        // host-window / device slots and the index planes (the tiered pin/direct/demand/flush
        // logic above is reused unchanged). The raw index-key tail hand-off is the only other
        // state writer, so run it here and return before the indexer, block selection, sparse
        // attention and the output projection.
        ops::QsaRawRecordReadView read_records{records.raw_keys, records.rope_positions,
                                               *active_qsa_base_positions_, valid_columns};
        ops::qsa_tail_extract(before, read_records, valid_columns,
                              qsa_tail_view(fidx, destination_slots), execution);
        // task-29: keep the NINFER_QSA_KV_DUMP state snapshots reachable under state_only too so
        // the L39 prune-on/off KV/index/tail bytes can be hash-compared (attention/query dumps
        // are not produced by an early return). Same four groups as the normal path below.
        if (!streamed) {
            qsa_dump_tensor("NINFER_QSA_KV_DUMP", "main_key", main_cache.k_pages, fidx, 0, s);
            qsa_dump_tensor("NINFER_QSA_KV_DUMP", "main_value", main_cache.v_pages, fidx, 0, s);
            qsa_dump_tensor("NINFER_QSA_KV_DUMP", "main_key_scale", main_cache.k_scale_pages, fidx,
                            0, s);
            qsa_dump_tensor("NINFER_QSA_KV_DUMP", "main_value_scale", main_cache.v_scale_pages,
                            fidx, 0, s);
            qsa_dump_tensor("NINFER_QSA_KV_DUMP", "index_key", index_cache.keys, fidx, 0, s);
        }
        qsa_dump_tensor("NINFER_QSA_KV_DUMP", "tail_keys",
                        qsa_tail_view(fidx, destination_slots).raw_keys, fidx, 0, s);
        qsa_timer.mark(2, s);
        qsa_timer.mark(3, s);
        qsa_timer.mark(4, s);
        qsa_timer.end(s, fidx);
        if (qsa_tier_timing) {
            (void)cudaEventDestroy(qsa_tier_ev0);
            (void)cudaEventDestroy(qsa_tier_ev1);
            (void)cudaEventDestroy(qsa_tier_ev2);
        }
        return;
    }
    // Same names the dense arm writes: its post-norm/post-RoPE Q and its pre-append V.
    qsa_dump_tensor("NINFER_QSA_LAYER_DUMP", "query",
                    prepared_query.view({head_dim, query_hd, T}), fidx, T, s);
    qsa_dump_tensor("NINFER_QSA_LAYER_DUMP", "value_in",
                    projected.value.view({head_dim, kv_heads, T}), fidx, T, s);

    // The envelope is the resolved capacity, which is also what the startup plan priced: a host
    // launch promise, fixed across every replay, never a mask. It is taken from the cache the Ops
    // actually address: a decode pass binds its tables through `batch_text_kv_` and leaves `kv_`
    // empty, and a zero envelope would let the Ops size nothing and then score live blocks.
    const auto visible =
        std::min<std::uint32_t>(batch_text_kv_->max_context(), ops::qsa_visible_token_ceiling());
    if (visible == 0) { throw std::logic_error("QSA envelope needs a resolved cache capacity"); }
    Tensor attention   = qsa.attention.view({head_dim, query_hd, width, batch});
    // The read-only dense Op takes one execution row's own table, which only a single-lane pass
    // carries; a batch traversal binds its tables through `batch_text_kv_` instead, so it stays on
    // the sparse arm even under the switch.
    const bool dense_read = !streamed && qsa_dense_read() && batch == 1 && kv_.valid();
    if (!streamed && qsa_dense_read() && !dense_read) {
        static const bool told = [] {
            std::fprintf(stderr,
                         "[qsa] NINFER_QSA_DENSE_READ has no read-only row for this pass; the "
                         "layer runs the sparse arm\n");
            std::fflush(stderr);
            return true;
        }();
        (void)told;
    }
    if (dense_read) {
        // S2's own stage: prepare owns the cache, and the dense Op reads that cache back without
        // appending anything (`prepared_query` is already the normalized, rotated query).
        Tensor dense_out = attention.view({head_dim, query_hd, T});
        ops::causal_softmax_attention_cached(
            prepared_query.view({head_dim, query_hd, T}), positions.view({T}),
            {head_dim, query_hd, kv_heads},
            static_cast<float>(1.0 / std::sqrt(static_cast<double>(head_dim))),
            kv_.layer_view(static_cast<std::uint32_t>(fidx)),
            ops::CausalAttentionExecutionEnvelope{visible, visible}, work_, dense_out, execution);
        ops::sigmoid_mul(gate_flat.view({head_dim, query_hd, T}), dense_out, s);
        qsa_timer.mark(2, s);
        qsa_timer.mark(3, s);
    } else {
        const auto selection_blocks =
            static_cast<std::int32_t>(config_.indexer->selection_blocks());
        const auto pass_visible =
            active_qsa_visible_tokens_ > 0
                ? std::min<std::uint32_t>(visible, static_cast<std::uint32_t>(active_qsa_visible_tokens_))
                : 0u;
        // A prefill pass binds its host-known prefix (pass_visible); the indexer only has to score
        // those candidate blocks, not the 1m capture capacity. Without this, a 1m geometry makes
        // every chunk index 262144 columns (and can select blocks beyond the pass's prefix).
        // Decode/verify leave pass_visible at 0 and keep the fixed capacity envelope.
        // A pass whose bound is smaller than its own row width cannot be a valid prefill prefix
        // (observed: a tail-scheduling pass with pass_visible=1 and width=1024); keep the capacity
        // envelope there instead of shrinking the indexer workspace to nothing.
        const auto indexer_visible =
            pass_visible >= static_cast<std::uint32_t>(width) ? pass_visible : visible;
        const ops::QsaIndexerExecutionEnvelope indexer_envelope{
            indexer_visible, config_.indexer->selection_blocks()};
        const ops::QsaSparseGqaExecutionEnvelope gqa_envelope{visible, pass_visible};
        ops::QsaBlockSelection selected{
            qsa.block_ids.view({selection_blocks, width, batch}),
            qsa.block_counts.view({width, batch}),
        };
        if (streamed) {
            ops::QsaIndexerStreamCache stream_index{
                static_cast<const std::uint8_t*>(stream_layer->index_keys),
                stream_runtime->blocks_per_row(),
            };
            stream_index.key_scales = stream_layer->index_key_scales;
            stream_index.key_bits = stream_layer->index_key_bits;
            stream_index.coarse_keys = stream_layer->index_coarse_keys;
            stream_index.coarse_scales = stream_layer->index_coarse_scales;
            stream_index.index_max_concurrency = stream_runtime->index_max_concurrency();
            stream_index.index_active_lanes = stream_runtime->index_active_lanes();
            ops::qsa_indexer_streamed(prepared_index_query, stream_index, batch_view,
                                      indexer_envelope, work_, selected, execution);
        } else {
            ops::qsa_indexer(prepared_index_query, index_cache, batch_view, indexer_envelope,
                             work_, selected, execution);
        }
        qsa_timer.mark(2, s);
        if (std::getenv("NINFER_QSA_SEL_STATS") != nullptr) {
            std::vector<std::int32_t> counts(static_cast<std::size_t>(width) * batch);
            if (cudaMemcpyAsync(counts.data(), selected.block_counts.data,
                                counts.size() * sizeof(std::int32_t), cudaMemcpyDeviceToHost,
                                s) == cudaSuccess &&
                cudaStreamSynchronize(s) == cudaSuccess) {
                std::int64_t total = 0;
                std::int32_t max_count = 0, full = 0;
                for (std::int32_t c : counts) {
                    total += c;
                    if (c > max_count) max_count = c;
                    if (c >= static_cast<std::int32_t>(visible / 4)) ++full;
                }
                std::fprintf(stderr,
                             "[qsa-sel] layer=%d queries=%zu counts_sum=%lld max=%d full=%d "
                             "visible=%u\n",
                             fidx, counts.size(), static_cast<long long>(total), max_count, full,
                             indexer_visible);
                std::fflush(stderr);
            }
        }
        // KV-streaming feasibility diagnostic (2026-12-15): the selected block ids/counts are the
        // exact read set the sparse read will use. Dump them under the existing layer/T gate so a
        // host can measure how many 4-token blocks (and how many 64-token pages contain them) a
        // step actually reads. The dense arm above has no selection and dumps nothing.
        static std::uint32_t selection_dump_seq[64] = {};
        const std::uint32_t seq = selection_dump_seq[static_cast<std::uint32_t>(fidx) & 63U]++;
        const std::string ids_name = "block_ids_s" + std::to_string(seq);
        const std::string counts_name = "block_counts_s" + std::to_string(seq);
        qsa_dump_tensor("NINFER_QSA_SELECTION_DUMP", ids_name.c_str(), qsa.block_ids, fidx,
                        width * batch, s);
        qsa_dump_tensor("NINFER_QSA_SELECTION_DUMP", counts_name.c_str(), qsa.block_counts, fidx,
                        width * batch, s);
        if (!streamed && std::getenv("NINFER_QSA_KV_STREAM_PROBE") != nullptr) {
            qsa_kv_stream_probe(fidx, selected, width * batch, s);
        }
    qsa_mark(s, "indexer", fidx);
        // The sparse Op applies the output gate itself, so its output is already the gated
        // attention result the dense arm computes with sigmoid_mul.
        const Tensor gated_query = gate_flat.view({head_dim, query_hd, width, batch});
        if (streamed) {
            static const bool stream_timing =
                std::getenv("NINFER_QSA_STREAM_TIMING") != nullptr;
            cudaEvent_t resolve_begin = nullptr, resolve_mid = nullptr, resolve_end = nullptr;
            static const bool safe_host_fallback = [] {
                const char* v = std::getenv("NINFER_QSA_SAFE_HOST_FALLBACK");
                return v != nullptr && *v != '\0' && std::strtol(v, nullptr, 10) != 0;
            }();
            ops::QsaSparseGqaStreamCache stream_gqa{
                stream_runtime->storage(),
                stream_runtime->kv_heads(),
                stream_layer->state->n_slots(),
                stream_runtime->blocks_per_row(),
                stream_layer->state->map().page_table,
                stream_layer->state->slots(),
                stream_layer->tiered()
                    ? static_cast<const std::uint8_t*>(
                          stream_layer->host_tier->window_device_base())
                    : stream_layer->device_resident
                          ? static_cast<const std::uint8_t*>(stream_layer->state->slots())
                          : static_cast<const std::uint8_t*>(stream_layer->host->device_view()),
            };
            // NINFER_QSA_SAFE_HOST_FALLBACK=1 (env-gated, default unchanged): address the slot<0
            // host fallback through the pinned-window slot table instead of using the logical block
            // id as a window offset. A direct-branch resolver overflow (or any other unresolved
            // miss) then reads the correct pinned window block, in bounds, instead of reading
            // window[block] (out of range when window<n_blocks; a different block otherwise).
            if (safe_host_fallback && stream_layer->tiered())
                stream_gqa.host_slot_table = stream_layer->host_tier->device_slot_table();
            // task-22 (Strata f4206a902 A3): proactive slot-budget chunking. One resolve+attention
            // pass can only keep `n_slots` blocks resident; when the pass's worst-case
            // selected-block union exceeds the pool, the resolver overflows, uploads nothing and
            // the sparse GQA read falls back to the host window for every unresolved block (the
            // 262K bench measured 266 ms/layer against 12 ms with zero misses). Split the
            // rectangle into row chunks of at most `kv_chunk` queries and resolve+upload+attend
            // each chunk before the next chunk can evict its slots.
            //
            // The split only engages when NINFER_QSA_OVERFLOW_CHUNK=1 and the conservative union
            // bound exceeds the pool; the default answer to an overflowing pass is the demand
            // group path (qsa_decide_direct denies direct when the bound exceeds the pool).
            const std::int32_t n_slots = stream_layer->state->n_slots();
            const std::int64_t kv_rows = std::int64_t(width) * batch;
            const std::int32_t kv_chunk =
                ops::detail::qsa::kv_stream_max_rows_per_chunk(n_slots, selection_blocks);
            const std::uint64_t per_query_budget = static_cast<std::uint64_t>(
                ops::detail::qsa::kv_stream_query_block_budget(selection_blocks));
            const std::uint64_t whole_union_bound =
                tier_window_direct ? direct_decision.union_bound
                                   : static_cast<std::uint64_t>(kv_rows) * per_query_budget;
            // task-28: A3 slot-budget chunking stays opt-in (NINFER_QSA_OVERFLOW_CHUNK=1). The
            // default answer to an overflowing direct pass is the demand group path; the legacy
            // non-tiered full-pinned host pool keeps its own opt-in chunk path.
            const bool slot_chunked = qsa_overflow_chunk && kv_rows > kv_chunk &&
                                      whole_union_bound > static_cast<std::uint64_t>(n_slots);
            const bool direct_chunk_route = tier_window_direct && direct_decision.chunked;
            // One chunk uses the same per-(batch row, token range) slicing as the demand loop, so
            // positions/valid/table rows and the [cap][tokens][batch] ids stay consistent.
            // `tiered_direct` selects the GPU-only window upload; otherwise the full-pinned host
            // pool upload (`kv_stream_resolve_qsa_step`). Attention is per query row and a chunk's
            // blocks are all uploaded before its attention, so chunking is bit-identical to a
            // fitting single pass.
            const auto streamed_chunked_attention = [&](bool tiered_direct) {
                for (int sb = 0; sb < batch; ++sb) {
                    for (std::int32_t t0 = 0; t0 < width;) {
                        const std::int32_t len = std::min<std::int32_t>(kv_chunk, width - t0);
                        Tensor q_sub = prepared_query.slice(3, sb, 1).slice(2, t0, len);
                        Tensor gate_sub = gated_query.slice(3, sb, 1).slice(2, t0, len);
                        Tensor out_sub = attention.slice(3, sb, 1).slice(2, t0, len);
                        Tensor pos_sub =
                            batch_view.positions.slice(1, sb, 1).slice(0, t0, len);
                        Tensor valid_sub = batch_view.valid_columns.slice(0, sb, 1);
                        Tensor rows_sub = batch_view.table_rows.slice(0, sb, 1);
                        Tensor ids_sub =
                            selected.block_ids.slice(2, sb, 1).slice(1, t0, len);
                        Tensor counts_sub =
                            selected.block_counts.slice(1, sb, 1).slice(0, t0, len);
                        ops::QsaBatchView sub_batch{pos_sub, valid_sub, rows_sub};
                        ops::QsaBlockSelection sub_selected{ids_sub, counts_sub};
                        if (tiered_direct) {
                            ops::detail::qsa::kv_stream_resolve_qsa_serial(
                                stream_layer->state->map(),
                                static_cast<const std::int32_t*>(ids_sub.data),
                                static_cast<const std::int32_t*>(counts_sub.data),
                                static_cast<const std::int32_t*>(pos_sub.data),
                                static_cast<const std::int32_t*>(valid_sub.data),
                                static_cast<const std::int32_t*>(rows_sub.data), len, 1,
                                stream_runtime->blocks_per_row(), selection_blocks, s);
                            ops::detail::qsa::kv_stream_upload_missed_window(
                                stream_layer->state->map(),
                                stream_layer->host_tier->device_slot_table(),
                                stream_layer->host_tier->window_device_base(),
                                stream_layer->state->slots(),
                                stream_layer->host_tier->block_bytes(), s);
                        } else {
                            ops::detail::qsa::kv_stream_resolve_qsa_step(
                                *stream_layer->state, *stream_layer->host,
                                static_cast<const std::int32_t*>(ids_sub.data),
                                static_cast<const std::int32_t*>(counts_sub.data),
                                static_cast<const std::int32_t*>(pos_sub.data),
                                static_cast<const std::int32_t*>(valid_sub.data),
                                static_cast<const std::int32_t*>(rows_sub.data), len, 1,
                                stream_runtime->blocks_per_row(), selection_blocks, s);
                        }
                        ops::qsa_sparse_gqa_streamed(q_sub, gate_sub, stream_gqa, sub_batch,
                                                     sub_selected, gqa_envelope, work_, out_sub,
                                                     execution);
                        t0 += len;
                    }
                }
                if (tiered_direct) stream_layer->host_tier->record_window_release(s);
                if (std::getenv("NINFER_QSA_TIER_EVENTS") != nullptr) {
                    static int chunk_notice = 0;
                    if (chunk_notice < 64) {
                        ++chunk_notice;
                        std::fprintf(
                            stderr,
                            "[qsa-chunk] layer=%d width=%d batch=%d rows=%lld n_slots=%d "
                            "kv_chunk=%d union_bound=%llu branch=%s -> slot-chunked "
                            "resolve/attention\n",
                            fidx, width, batch, static_cast<long long>(kv_rows), n_slots, kv_chunk,
                            static_cast<unsigned long long>(whole_union_bound),
                            tiered_direct ? "tier-direct" : "host-pool");
                        std::fflush(stderr);
                    }
                }
            };
            const char* qsa_route = "none";
            bool gqa_done = false;
            if (stream_layer->tiered()) {
                if (qsa_tier_timing) (void)cudaEventRecord(qsa_tier_ev0, s);
                if (tier_window_direct) {
                    if (direct_chunk_route) {
                        // NINFER_QSA_OVERFLOW_CHUNK=1: the pass's union bound exceeds the pool,
                        // so it runs through the A3 chunk loop (every chunk fits the pool).
                        ops::detail::qsa::qsa_tier_stats_add(
                            ops::detail::qsa::qsa_tier_counters().chunked_passes);
                        qsa_route = "direct-chunked";
                        streamed_chunked_attention(true);
                        gqa_done = true;
                    } else {
                    ops::detail::qsa::qsa_tier_stats_add(
                        ops::detail::qsa::qsa_tier_counters().direct_passes);
                    qsa_route = (direct_decision.reason[0] == 'c' && direct_decision.reason[1] == 'a')
                                    ? "direct-capture"
                                    : "direct";
                    ops::detail::qsa::kv_stream_resolve_qsa_serial(
                        stream_layer->state->map(),
                        static_cast<const std::int32_t*>(selected.block_ids.data),
                        static_cast<const std::int32_t*>(selected.block_counts.data),
                        static_cast<const std::int32_t*>(batch_view.positions.data),
                        static_cast<const std::int32_t*>(batch_view.valid_columns.data),
                        static_cast<const std::int32_t*>(batch_view.table_rows.data), width, batch,
                        stream_runtime->blocks_per_row(), selection_blocks, s);
                    ops::detail::qsa::kv_stream_upload_missed_window(
                        stream_layer->state->map(),
                        stream_layer->host_tier->device_slot_table(),
                        stream_layer->host_tier->window_device_base(),
                        stream_layer->state->slots(), stream_layer->host_tier->block_bytes(), s);
                    stream_layer->host_tier->record_window_release(s);
                    }
                } else {
                    if (stream_layer->host_tier->demand_paging_enabled()) {
                        ops::detail::qsa::qsa_tier_stats_add(
                            ops::detail::qsa::qsa_tier_counters().demand_passes);
                        qsa_route = "demand";
                        ops::detail::qsa::kv_stream_resolve_qsa_serial(
                            stream_layer->state->map(),
                            static_cast<const std::int32_t*>(selected.block_ids.data),
                            static_cast<const std::int32_t*>(selected.block_counts.data),
                            static_cast<const std::int32_t*>(batch_view.positions.data),
                            static_cast<const std::int32_t*>(batch_view.valid_columns.data),
                            static_cast<const std::int32_t*>(batch_view.table_rows.data), width,
                            batch, stream_runtime->blocks_per_row(), selection_blocks, s);
                        // task-41: the overflow check and the miss upload share one stream
                        // synchronisation (kv_stream_upload_missed_batch_or_overflow returns false
                        // on overflow and uploads otherwise). The full-rectangle attempt itself is
                        // unchanged; only its accepted branch loses the second host sync.
                        if (ops::detail::qsa::kv_stream_upload_missed_batch_or_overflow(
                                *stream_layer->state, *stream_layer->host_tier, s)) {
                            ops::detail::qsa::qsa_tier_stats_add(
                                ops::detail::qsa::qsa_tier_counters().demand_window_hits);
                            qsa_tier_event(
                                stream_layer, fidx,
                                tier_event_row,
                                width * batch, width * batch, 0);
                        } else {
                            ops::detail::qsa::qsa_tier_stats_add(
                                ops::detail::qsa::qsa_tier_counters().demand_overflows);
                            qsa_tier_event(
                                stream_layer, fidx,
                                tier_event_row,
                                width * batch, width * batch, 1);
                            // One pass's selected-block union can exceed the device slot pool at
                            // long context. Retry in single-row token groups and halve the group
                            // whenever the resolver still overflows. Each accepted group is
                            // uploaded and consumed by sparse GQA immediately, so the next group
                            // may evict its slots.
                            // NINFER_QSA_TIER_SPLIT=1 (diagnostic, default off): attribute the
                            // group-halving demand loop to its four pieces. Two GPU event pairs
                            // per accepted group give the device span of resolve, upload and
                            // sparse GQA separately; the host clock around each call says how
                            // much of that span is host pin/sync work (the stream is drained at
                            // every resolver check, so host time is not hidden inside a launch).
                            static const bool tier_split_timing = [] {
                                const char* v = std::getenv("NINFER_QSA_TIER_SPLIT");
                                return v != nullptr && *v != '\0' &&
                                       std::strtol(v, nullptr, 10) != 0;
                            }();
                            struct TierSplitPair {
                                int kind;  // 0=resolve, 1=upload span, 2=gqa
                                int a, b;  // indices into split_ev
                            };
                            std::vector<cudaEvent_t> split_ev;
                            std::vector<TierSplitPair> split_pairs;
                            double split_h[4] = {0.0, 0.0, 0.0, 0.0};  // host resolve/overflow/upload/gqa
                            int split_attempts = 0, split_overflows = 0, split_groups = 0;
                            const auto split_host_now = [] { return std::chrono::steady_clock::now(); };
                            const auto split_host_ms = [](auto a, auto b) {
                                return std::chrono::duration<double, std::milli>(b - a).count();
                            };
                            const auto split_record = [&]() {
                                cudaEvent_t e = nullptr;
                                (void)cudaEventCreate(&e);
                                split_ev.push_back(e);
                                (void)cudaEventRecord(e, s);
                                return static_cast<int>(split_ev.size()) - 1;
                            };
                            // NINFER_QSA_TIER_GROUP0 (env-gated, default 256 = the historical start):
                            // operator ceiling for the first pass of a geometry; the search halves
                            // on a resolver overflow and (task-41) remembers the window it settled
                            // on for the following layers. A larger device slot pool
                            // (NINFER_QSA_STREAM_SLOTS) can hold a whole larger group's selection
                            // union; the search never grows back up, so a bigger start is the only
                            // way to exploit it.
                            static const std::int32_t tier_group0 = [] {
                                const char* v = std::getenv("NINFER_QSA_TIER_GROUP0");
                                if (v == nullptr || *v == '\0') return std::int32_t(256);
                                const long parsed = std::strtol(v, nullptr, 10);
                                if (parsed <= 0) return std::int32_t(256);
                                return static_cast<std::int32_t>(std::min<long>(parsed, 1L << 20));
                            }();
                            // task-41: seed the query-window search from the last window that fit
                            // this (slots, selection cap) geometry instead of restarting from
                            // tier_group0 in every indexed layer. The slot pool is per layer and
                            // shared by all table rows, so the window is per-lane: the lane loop
                            // below stays, and a merged C2..C8 pass does not resolve or upload a
                            // lane's window more than once per layer. See kv_stream_demand_plan.h.
                            static thread_local ops::detail::qsa::KvStreamDemandGroupSizer
                                demand_group_sizer;
                            const ops::detail::qsa::KvStreamDemandGroupConfig demand_group_config{
                                stream_layer->state->n_slots(), selection_blocks, tier_group0};
                            std::int32_t group = demand_group_sizer.begin(demand_group_config, width);
                            if (std::getenv("NINFER_QSA_TIER_EVENTS") != nullptr) {
                                std::fprintf(stderr,
                                             "[qsa-demand-group] layer=%d width=%d batch=%d "
                                             "slots=%d start_group=%d hint=%d\n",
                                             fidx, width, batch, stream_layer->state->n_slots(),
                                             group, demand_group_sizer.hint());
                                std::fflush(stderr);
                            }
                            for (int sb = 0; sb < batch; ++sb) {
                                for (std::int32_t t0 = 0; t0 < width;) {
                                    const std::int32_t len = std::min(group, width - t0);
                                    Tensor q_sub =
                                        prepared_query.slice(3, sb, 1).slice(2, t0, len);
                                    Tensor gate_sub =
                                        gated_query.slice(3, sb, 1).slice(2, t0, len);
                                    Tensor out_sub =
                                        attention.slice(3, sb, 1).slice(2, t0, len);
                                    Tensor pos_sub = batch_view.positions.slice(1, sb, 1)
                                                         .slice(0, t0, len);
                                    Tensor valid_sub =
                                        batch_view.valid_columns.slice(0, sb, 1);
                                    Tensor rows_sub = batch_view.table_rows.slice(0, sb, 1);
                                    Tensor ids_sub = selected.block_ids.slice(2, sb, 1)
                                                         .slice(1, t0, len);
                                    Tensor counts_sub = selected.block_counts.slice(1, sb, 1)
                                                            .slice(0, t0, len);
                                    ops::QsaBatchView sub_batch{pos_sub, valid_sub, rows_sub};
                                    ops::QsaBlockSelection sub_selected{ids_sub, counts_sub};
                                    const int ev_r0 =
                                        tier_split_timing ? (++split_attempts, split_record()) : -1;
                                    const auto h_r0 = split_host_now();
                                    ops::detail::qsa::kv_stream_resolve_qsa_serial(
                                        stream_layer->state->map(),
                                        static_cast<const std::int32_t*>(ids_sub.data),
                                        static_cast<const std::int32_t*>(counts_sub.data),
                                        static_cast<const std::int32_t*>(pos_sub.data),
                                        static_cast<const std::int32_t*>(valid_sub.data),
                                        static_cast<const std::int32_t*>(rows_sub.data), len, 1,
                                        stream_runtime->blocks_per_row(), selection_blocks, s);
                                    split_h[0] += split_host_ms(h_r0, split_host_now());
                                    if (tier_split_timing)
                                        split_pairs.push_back({0, ev_r0, split_record()});
                                    const auto h_o0 = split_host_now();
                                    // One host synchronisation both reads the resolver's overflow
                                    // bit and bounds the miss upload that follows. Returns false
                                    // (nothing uploaded, map untouched) when the call overflowed.
                                    const bool split_overflow =
                                        !ops::detail::qsa::kv_stream_upload_missed_batch_or_overflow(
                                            *stream_layer->state, *stream_layer->host_tier, s);
                                    split_h[1] += split_host_ms(h_o0, split_host_now());
                                    if (split_overflow) {
                                        ops::detail::qsa::qsa_tier_stats_add(
                                            ops::detail::qsa::qsa_tier_counters().demand_overflows);
                                        qsa_tier_event(
                                            stream_layer, fidx,
                                            tier_event_row,
                                            len, len, 1);
                                        if (tier_split_timing) ++split_overflows;
                                        // The previous floor of 64 queries still overflowed off
                                        // the 8192-slot pool at a 133,938-token console context
                                        // (prefill columns=1947, layers/19 -> HTTP 500). A
                                        // single query selects at most `selection_blocks`+1
                                        // (512+1) blocks, so keep halving down to one query
                                        // instead of failing: each accepted group is uploaded and
                                        // consumed by sparse GQA before the next group can evict
                                        // its slots. This also covers decode verify widths < 64
                                        // (e.g. 13 columns at 4096 slots).
                                        if (len <= 1)
                                            throw std::runtime_error(
                                                "QSA demand resolver overflow at a single-query "
                                                "group");
                                        // Only a full window proves the remembered size is
                                        // wrong; a short tail that overflows retries smaller for
                                        // this pass but must not cap the next layer's window.
                                        group = demand_group_sizer.overflow(len, len == group);
                                        continue;
                                    }
                                    // A full-group window proves `group` fits; a short tail window
                                    // says nothing about the full size and must not shrink the
                                    // remembered window.
                                    if (len == group) demand_group_sizer.accepted(group);
                                    ops::detail::qsa::qsa_tier_stats_add(
                                        ops::detail::qsa::qsa_tier_counters().demand_groups);
                                    qsa_route = "demand-split";
                                    const int ev_u0 = tier_split_timing ? split_record() : -1;
                                    const auto h_u0 = split_host_now();
                                    qsa_tier_event(
                                        stream_layer, fidx,
                                        tier_event_row,
                                        len, len, 0);
                                    split_h[2] += split_host_ms(h_u0, split_host_now());
                                    if (tier_split_timing)
                                        split_pairs.push_back(
                                            {1, ev_u0, split_record()});
                                    const int ev_g0 = tier_split_timing ? split_record() : -1;
                                    const auto h_g0 = split_host_now();
                                    ops::qsa_sparse_gqa_streamed(
                                        q_sub, gate_sub, stream_gqa, sub_batch, sub_selected,
                                        gqa_envelope, work_, out_sub, execution);
                                    split_h[3] += split_host_ms(h_g0, split_host_now());
                                    if (tier_split_timing) {
                                        ++split_groups;
                                        split_pairs.push_back({2, ev_g0, split_record()});
                                    }
                                    t0 += len;
                                }
                            }
                            if (tier_split_timing && !split_pairs.empty()) {
                                (void)cudaStreamSynchronize(s);
                                double split_gpu[4] = {0.0, 0.0, 0.0, 0.0};
                                int prev_gqa_end = -1;
                                for (const auto& pair : split_pairs) {
                                    float ms = 0.0f;
                                    if (cudaEventElapsedTime(&ms, split_ev[pair.a],
                                                             split_ev[pair.b]) == cudaSuccess)
                                        split_gpu[pair.kind] += static_cast<double>(ms);
                                    if (pair.kind == 0 && prev_gqa_end >= 0) {
                                        float gap = 0.0f;
                                        if (cudaEventElapsedTime(&gap, split_ev[prev_gqa_end],
                                                                 split_ev[pair.a]) == cudaSuccess)
                                            split_gpu[3] += static_cast<double>(gap);
                                    }
                                    if (pair.kind == 2) prev_gqa_end = pair.b;
                                }
                                std::fprintf(
                                    stderr,
                                    "[qsa-tier-split] layer=%d groups=%d attempts=%d overflows=%d "
                                    "gpu resolve=%.2f upload_span=%.2f gqa=%.2f between=%.2f ms | "
                                    "host resolve=%.2f overflow_wait=%.2f upload=%.2f gqa=%.2f ms\n",
                                    fidx, split_groups, split_attempts, split_overflows,
                                    split_gpu[0], split_gpu[1], split_gpu[2], split_gpu[3],
                                    split_h[0], split_h[1], split_h[2], split_h[3]);
                                std::fflush(stderr);
                                for (auto e : split_ev) (void)cudaEventDestroy(e);
                            }
                            gqa_done = true;
                        }
                    } else {
                        ops::detail::qsa::kv_stream_resolve_qsa_host_step(
                            *stream_layer->state, *stream_layer->host_tier,
                            static_cast<const std::int32_t*>(selected.block_ids.data),
                            static_cast<const std::int32_t*>(selected.block_counts.data),
                            static_cast<const std::int32_t*>(batch_view.positions.data),
                            static_cast<const std::int32_t*>(batch_view.valid_columns.data),
                            static_cast<const std::int32_t*>(batch_view.table_rows.data), width,
                            batch, stream_runtime->blocks_per_row(), selection_blocks, s);
                    }
                }
                if (qsa_tier_timing) (void)cudaEventRecord(qsa_tier_ev1, s);
            } else if (stream_layer->device_resident) {
                // task-22 (A7 fallback): device-resident streamed KV publishes an identity
                // residency map at construction (page_table[b] = b, slot_block[s] = s), so every
                // selected block is already in its own device slot; there is nothing to resolve
                // or upload. The sparse GQA call below reads the slots directly.
                ops::detail::qsa::qsa_tier_stats_add(
                    ops::detail::qsa::qsa_tier_counters().device_resident_passes);
                qsa_route = "device-resident";
            } else if (stream_timing) {
                (void)cudaEventCreate(&resolve_begin);
                (void)cudaEventCreate(&resolve_mid);
                (void)cudaEventCreate(&resolve_end);
                (void)cudaEventRecord(resolve_begin, s);
                const auto map = stream_layer->state->map();
                ops::detail::qsa::kv_stream_resolve_qsa_serial(
                    map, static_cast<const std::int32_t*>(selected.block_ids.data),
                    static_cast<const std::int32_t*>(selected.block_counts.data),
                    static_cast<const std::int32_t*>(batch_view.positions.data),
                    static_cast<const std::int32_t*>(batch_view.valid_columns.data),
                    static_cast<const std::int32_t*>(batch_view.table_rows.data), width, batch,
                    stream_runtime->blocks_per_row(), selection_blocks, s);
                (void)cudaEventRecord(resolve_mid, s);
                ops::detail::qsa::kv_stream_upload_missed(
                    map, stream_layer->host->device_view(), stream_layer->state->slots(),
                    stream_layer->host->block_bytes(), s);
                (void)cudaEventRecord(resolve_end, s);
                (void)cudaEventSynchronize(resolve_end);
                float resolve_ms = 0.0f, upload_ms = 0.0f;
                (void)cudaEventElapsedTime(&resolve_ms, resolve_begin, resolve_mid);
                (void)cudaEventElapsedTime(&upload_ms, resolve_mid, resolve_end);
                std::int32_t ctl[5]{};
                (void)cudaMemcpy(ctl, map.ctl, sizeof(ctl), cudaMemcpyDeviceToHost);
                std::fprintf(stderr,
                             "[qsa-stream-t] layer=%d resolve=%.3f ms upload=%.3f ms misses=%d "
                             "hits=%d overflow=%d\n",
                             fidx, static_cast<double>(resolve_ms),
                             static_cast<double>(upload_ms), ctl[2], ctl[4], ctl[3]);
                std::fflush(stderr);
                (void)cudaEventDestroy(resolve_begin);
                (void)cudaEventDestroy(resolve_mid);
                (void)cudaEventDestroy(resolve_end);
            } else {
                ops::detail::qsa::qsa_tier_stats_add(
                    ops::detail::qsa::qsa_tier_counters().host_pool_passes);
                if (slot_chunked) {
                    qsa_route = "host-pool-chunked";
                    streamed_chunked_attention(false);
                    gqa_done = true;
                } else {
                qsa_route = "host-pool";
                ops::detail::qsa::kv_stream_resolve_qsa_step(
                    *stream_layer->state, *stream_layer->host,
                    static_cast<const std::int32_t*>(selected.block_ids.data),
                    static_cast<const std::int32_t*>(selected.block_counts.data),
                    static_cast<const std::int32_t*>(batch_view.positions.data),
                    static_cast<const std::int32_t*>(batch_view.valid_columns.data),
                    static_cast<const std::int32_t*>(batch_view.table_rows.data), width, batch,
                    stream_runtime->blocks_per_row(), selection_blocks, s);
                }
            }
            if (!gqa_done) {
                ops::qsa_sparse_gqa_streamed(prepared_query, gated_query, stream_gqa, batch_view,
                                             selected, gqa_envelope, work_, attention, execution);
            }
            if (std::getenv("NINFER_QSA_TIER_EVENTS") != nullptr) {
                static int route_notice = 0;
                if (route_notice < 512) {
                    ++route_notice;
                    std::fprintf(stderr,
                                 "[qsa-route] layer=%d width=%d batch=%d n_slots=%d "
                                 "visible_blocks=%llu union_bound=%llu route=%s direct_ok=%d "
                                 "reason=%s device_resident=%d window=%llu\n",
                                 fidx, width, batch, n_slots,
                                 static_cast<unsigned long long>(tier_visible_blocks),
                                 static_cast<unsigned long long>(whole_union_bound), qsa_route,
                                 direct_decision.direct ? 1 : 0, direct_decision.reason,
                                 stream_layer->device_resident ? 1 : 0,
                                 stream_layer->tiered()
                                     ? static_cast<unsigned long long>(
                                           stream_layer->host_tier->window_blocks())
                                     : 0ULL);
                    std::fflush(stderr);
                }
            }
            ops::detail::qsa::qsa_tier_stats_tick();
            if (qsa_tier_timing) (void)cudaEventRecord(qsa_tier_ev2, s);
        } else {
            ops::qsa_sparse_gqa(prepared_query, gated_query, main_cache, batch_view, selected,
                                gqa_envelope, work_, attention, execution);
        }
        qsa_timer.mark(3, s);
    qsa_mark(s, "sparse_gqa", fidx);
    }

    // The mixer's own output per rectangle column: both arms write the same tensor, so one probe
    // covers the sparse and the dense reading of the same pass.
    if (active_sequence_batch_ != 0) {
        verify_column_probe("attn-out", attention, head_dim * query_hd,
                            static_cast<std::int32_t>(attention.nb[2]), width,
                            static_cast<std::int32_t>(fidx), s);
    }

    ops::QsaRawRecordReadView read_records{
        records.raw_keys, records.rope_positions, *active_qsa_base_positions_, valid_columns};
    ops::qsa_tail_extract(before, read_records, valid_columns,
                          qsa_tail_view(fidx, destination_slots), execution);
    qsa_timer.mark(4, s);
    qsa_timer.end(s, fidx);
    if (qsa_tier_timing) {
        (void)cudaEventSynchronize(qsa_tier_ev2);
        float tier_resolve_upload_ms = 0.0f, tier_gqa_ms = 0.0f;
        (void)cudaEventElapsedTime(&tier_resolve_upload_ms, qsa_tier_ev0, qsa_tier_ev1);
        (void)cudaEventElapsedTime(&tier_gqa_ms, qsa_tier_ev1, qsa_tier_ev2);
        std::fprintf(stderr,
                     "[qsa-tier-t] layer=%d resolve+upload=%.2f gqa=%.2f ms window=%llu\n", fidx,
                     static_cast<double>(tier_resolve_upload_ms),
                     static_cast<double>(tier_gqa_ms),
                     static_cast<unsigned long long>(stream_layer->host_tier->window_blocks()));
        std::fflush(stderr);
        (void)cudaEventDestroy(qsa_tier_ev0);
        (void)cudaEventDestroy(qsa_tier_ev1);
        (void)cudaEventDestroy(qsa_tier_ev2);
    }
    qsa_mark(s, "tail_extract", fidx);

    if (!streamed) {
        qsa_dump_tensor("NINFER_QSA_KV_DUMP", "main_key", main_cache.k_pages, fidx, 0, s);
        qsa_dump_tensor("NINFER_QSA_KV_DUMP", "main_value", main_cache.v_pages, fidx, 0, s);
        qsa_dump_tensor("NINFER_QSA_KV_DUMP", "main_key_scale", main_cache.k_scale_pages, fidx, 0,
                        s);
        qsa_dump_tensor("NINFER_QSA_KV_DUMP", "main_value_scale", main_cache.v_scale_pages, fidx, 0,
                        s);
        qsa_dump_tensor("NINFER_QSA_KV_DUMP", "index_key", index_cache.keys, fidx, 0, s);
    }
    // The coverage check: after this call the written index blocks and the raw-key tail must tile
    // 0..p with no hole. The tail plane is dumped whole so the check can address the row's slot.
    qsa_dump_tensor("NINFER_QSA_KV_DUMP", "tail_keys",
                    qsa_tail_view(fidx, destination_slots).raw_keys, fidx, 0, s);
    qsa_dump_tensor("NINFER_QSA_LAYER_DUMP", "attention", attention, fidx, T, s);

    {
        Tensor attn_out = qsa.attention.view({query_w, T});
        nan_probe_tensor("qsa-attn", attn_out, 100 + std::size_t(fidx), s);
        if (normalized != nullptr) {
            // The four-stream correction owns the residual, so the projection is a pure write.
            ops::linear(attn_out, p.output.weight, x, p.output.policy, work_, s);
        } else if (ops::w4a8_supported(p.output.weight, T)) {
            ops::w4a8_linear_add(attn_out, p.output.weight, x, work_, s);
        } else {
            ops::linear_add(attn_out, p.output.weight, x, p.output.policy, work_, s);
        }
        if (loop_hook) {
            ninfer::loop::loop_lora_add_bf16(attn_out.data, loop_QW, x.data, loop_N, loop_hook_pass_,
                                             loop_hook_layer_, ninfer::loop::LoopTarget::kQsaO, T, s);
        }
    }
}


} // namespace ninfer::models::text_arch::execution
