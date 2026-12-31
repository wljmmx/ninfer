#include "ops/linear_attention/gated_delta_net/launch.h"

#include "core/device.h"
#include "ops/linear_attention/gated_delta_net/recurrent.cuh"

#include <cuda_bf16.h>

#include <bit>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <type_traits>

namespace ninfer::ops::detail::gated_delta_net {
namespace {

static_assert(sizeof(GdnReplayFoldKernelRow) == 16);
static_assert(alignof(GdnReplayFoldKernelRow) == 16);
static_assert(sizeof(GdnReplayFoldKernelRows) == 1024);
static_assert(alignof(GdnReplayFoldKernelRows) == 16);
static_assert(std::is_trivially_copyable_v<GdnReplayFoldKernelRows>);

template <bool NormalizeQK>
void launch_recurrent_direct_fixed(const Tensor& q, const Tensor& k, const Tensor& v,
                                   const Tensor& g, const Tensor& beta, float scale,
                                   const Tensor& state_read, Tensor& state_write, Tensor& out,
                                   cudaStream_t stream) {
    const auto heads = head_map::of(q.ne[1], v.ne[1]);
    const dim3 grid(static_cast<unsigned>(v.ne[1]), 1, static_cast<unsigned>(kStateDim / kBlockDv));
    const dim3 block(kWarpSize, kNumWarps, 1);
    recurrent_bf16_direct_kernel<NormalizeQK><<<grid, block, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(q.data), static_cast<const __nv_bfloat16*>(k.data),
        static_cast<const __nv_bfloat16*>(v.data), static_cast<const float*>(g.data),
        static_cast<const float*>(beta.data), static_cast<const float*>(state_read.data),
        static_cast<float*>(state_write.data), static_cast<__nv_bfloat16*>(out.data), q.ne[2],
        heads, scale);
    CUDA_CHECK(cudaGetLastError());
}

template <bool NormalizeInputs>
void launch_recurrent_batch_update_fixed(const Tensor& q, const Tensor& k, const Tensor& v,
                                          const Tensor& g, const Tensor& beta, float scale,
                                          Tensor& ssm_states, const Tensor& source_state_slots,
                                          const Tensor& destination_state_slots,
                                          const Tensor& valid_columns, Tensor& out,
                                          cudaStream_t stream,
                                          std::int64_t state_slot_stride_override) {
    const auto heads = head_map::of(q.ne[1], v.ne[1]);
    const dim3 grid(static_cast<unsigned>(v.ne[1]), static_cast<unsigned>(q.ne[3]),
                    static_cast<unsigned>(kStateDim / kBlockDv));
    const dim3 block(kWarpSize, kNumWarps, 1);
    const std::int64_t state_slot_stride =
        state_slot_stride_override != 0
            ? state_slot_stride_override
            : static_cast<std::int64_t>(kStateDim) * kStateDim * ssm_states.ne[2];
    const BatchUpdateAccess access{
        static_cast<const __nv_bfloat16*>(q.data),
        static_cast<const __nv_bfloat16*>(k.data),
        static_cast<const __nv_bfloat16*>(v.data),
        static_cast<const float*>(g.data),
        static_cast<const float*>(beta.data),
        static_cast<const float*>(ssm_states.data),
        static_cast<float*>(ssm_states.data),
        static_cast<const std::int32_t*>(source_state_slots.data),
        static_cast<const std::int32_t*>(destination_state_slots.data),
        static_cast<__nv_bfloat16*>(out.data),
        heads,
        static_cast<std::int32_t>(q.ne[2]),
        valid_columns.data == nullptr
            ? nullptr
            : static_cast<const std::int32_t*>(valid_columns.data),
        state_slot_stride,
        scale,
    };
    // Opt-in (NINFER_DEC_GDN_REC_OCC=6|8): the default build uses 96 registers (5 CTAs/SM,
    // 20 warps). Capping registers for a higher occupancy target only changes scheduling, never
    // the per-token state arithmetic order, so the result stays bit-exact.
    static const int occupancy_mode = [] {
        const char* value = std::getenv("NINFER_DEC_GDN_REC_OCC");
        return value == nullptr ? 0 : std::atoi(value);
    }();
    if (occupancy_mode == 6)
        recurrent_batch_update_kernel<NormalizeInputs, 6><<<grid, block, 0, stream>>>(access);
    else if (occupancy_mode == 8)
        recurrent_batch_update_kernel<NormalizeInputs, 8><<<grid, block, 0, stream>>>(access);
    else
        recurrent_batch_update_kernel<NormalizeInputs><<<grid, block, 0, stream>>>(access);
    CUDA_CHECK(cudaGetLastError());
}

template <bool Masked>
void launch_recurrent_record_fixed(const Tensor& q, const Tensor& k, const Tensor& v,
                                   const Tensor& g, const Tensor& beta, float scale,
                                   const Tensor& ssm_states, const Tensor& valid_columns,
                                   const Tensor& initial_state_slots, Tensor& key_record,
                                   Tensor& value_record, Tensor& gate_record, Tensor& out,
                                   cudaStream_t stream,
                                   std::int64_t state_slot_stride_override) {
    const auto heads = head_map::of(q.ne[1], v.ne[1]);
    const dim3 grid(static_cast<unsigned>(v.ne[1]), static_cast<unsigned>(q.ne[3]),
                    static_cast<unsigned>(kStateDim / kBlockDv));
    const dim3 block(kWarpSize, kNumWarps, 1);
    const std::int64_t state_slot_stride =
        state_slot_stride_override != 0
            ? state_slot_stride_override
            : static_cast<std::int64_t>(kStateDim) * kStateDim * ssm_states.ne[2];
    const RecordAccess<Masked> access{
        static_cast<const __nv_bfloat16*>(q.data),
        static_cast<const __nv_bfloat16*>(k.data),
        static_cast<const __nv_bfloat16*>(v.data),
        static_cast<const float*>(g.data),
        static_cast<const float*>(beta.data),
        static_cast<const float*>(ssm_states.data),
        Masked ? static_cast<const std::int32_t*>(valid_columns.data) : nullptr,
        static_cast<const std::int32_t*>(initial_state_slots.data),
        static_cast<__nv_bfloat16*>(key_record.data),
        static_cast<__nv_bfloat16*>(value_record.data),
        reinterpret_cast<uint2*>(gate_record.data),
        static_cast<__nv_bfloat16*>(out.data),
        heads,
        q.ne[2],
        state_slot_stride,
        scale,
    };
    recurrent_record_kernel<Masked><<<grid, block, 0, stream>>>(access);
    CUDA_CHECK(cudaGetLastError());
}

template <class Geometry, class RowSet, bool PathMode>
void launch_replay_fold_fixed(const GdnReplayRecords& records,
                              LinearAttentionStateAllLayersView states,
                              const RowSet& rows, std::int32_t active_batch,
                              std::int32_t active_passes,
                              cudaStream_t stream) {
    const FoldAccess<Geometry, RowSet, PathMode> access{
        static_cast<const __nv_bfloat16*>(records.key.data),
        static_cast<const __nv_bfloat16*>(records.value.data),
        reinterpret_cast<const uint2*>(records.gate.data),
        static_cast<const __nv_bfloat16*>(records.conv.data),
        static_cast<float*>(states.recurrent_layer0.data),
        static_cast<__nv_bfloat16*>(states.conv_layer0.data),
        states.recurrent_layer_stride_bytes / static_cast<std::int64_t>(sizeof(float)),
        states.conv_layer_stride_bytes / static_cast<std::int64_t>(sizeof(__nv_bfloat16)),
        states.recurrent_slot_stride_bytes != 0
            ? states.recurrent_slot_stride_bytes / static_cast<std::int64_t>(sizeof(float))
            : static_cast<std::int64_t>(Geometry::kValueHeads) * kStateDim * kStateDim,
        states.conv_slot_stride_bytes != 0
            ? states.conv_slot_stride_bytes / static_cast<std::int64_t>(sizeof(__nv_bfloat16))
            : 3LL * Geometry::kConvChannels,
        records.spec.record_capacity,
        records.spec.width,
        records.spec.layers,
        active_batch,
        active_passes,
        records.spec.extra_layer_mask,
        records.spec.extra_capacity,
        rows,
    };
    const std::int64_t active_entries =
        static_cast<std::int64_t>(active_batch) * records.spec.layers +
        static_cast<std::int64_t>(active_batch) * (active_passes - 1) *
            std::popcount(records.spec.extra_layer_mask);
    const dim3 grid(static_cast<unsigned>(Geometry::kValueHeads),
                    static_cast<unsigned>(active_entries),
                    static_cast<unsigned>(kStateDim / kBlockDv));
    const dim3 block(kWarpSize, kNumWarps, 1);
    recurrent_fold_kernel<Geometry, RowSet, PathMode><<<grid, block, 0, stream>>>(access);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void launch_recurrent(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                      const Tensor& beta, float scale, bool normalize_qk, Tensor& ssm_state,
                      Tensor& out, cudaStream_t stream) {
    if (normalize_qk) {
        launch_recurrent_direct_fixed<true>(q, k, v, g, beta, scale, ssm_state, ssm_state, out,
                                            stream);
    } else {
        launch_recurrent_direct_fixed<false>(q, k, v, g, beta, scale, ssm_state, ssm_state, out,
                                             stream);
    }
}

void launch_recurrent_inout(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                            const Tensor& beta, float scale, bool normalize_qk,
                            const Tensor& ssm_state_in, Tensor& ssm_state_out, Tensor& out,
                            cudaStream_t stream) {
    if (normalize_qk) {
        launch_recurrent_direct_fixed<true>(q, k, v, g, beta, scale, ssm_state_in, ssm_state_out,
                                            out, stream);
    } else {
        launch_recurrent_direct_fixed<false>(q, k, v, g, beta, scale, ssm_state_in, ssm_state_out,
                                             out, stream);
    }
}

void launch_recurrent_batch_update(const Tensor& q, const Tensor& k, const Tensor& v,
                                   const Tensor& g, const Tensor& beta, float scale,
                                   bool normalize_qk, Tensor& ssm_states,
                                   const Tensor& source_state_slots,
                                   const Tensor& destination_state_slots,
                                   const Tensor& valid_columns, Tensor& out,
                                   cudaStream_t stream,
                                   std::int64_t state_slot_stride) {
    if (normalize_qk) {
        launch_recurrent_batch_update_fixed<true>(q, k, v, g, beta, scale, ssm_states,
                                                   source_state_slots, destination_state_slots,
                                                   valid_columns, out, stream,
                                                   state_slot_stride);
    } else {
        launch_recurrent_batch_update_fixed<false>(q, k, v, g, beta, scale, ssm_states,
                                                   source_state_slots, destination_state_slots,
                                                   valid_columns, out, stream,
                                                   state_slot_stride);
    }
}

void launch_recurrent_record(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                             const Tensor& beta, float scale, const Tensor& ssm_states,
                             const Tensor& valid_columns, const Tensor& initial_state_slots,
                             Tensor& key_record, Tensor& value_record, Tensor& gate_record,
                             Tensor& out, cudaStream_t stream,
                             std::int64_t state_slot_stride) {
    if (valid_columns.data == nullptr) {
        launch_recurrent_record_fixed<false>(q, k, v, g, beta, scale, ssm_states, valid_columns,
                                             initial_state_slots, key_record, value_record,
                                             gate_record, out, stream, state_slot_stride);
    } else {
        launch_recurrent_record_fixed<true>(q, k, v, g, beta, scale, ssm_states, valid_columns,
                                            initial_state_slots, key_record, value_record,
                                            gate_record, out, stream, state_slot_stride);
    }
}

void launch_replay_fold(const GdnReplayRecords& records, LinearAttentionStateAllLayersView states,
                        const GdnReplayFoldKernelRows& rows, std::int32_t active_batch,
                        std::int32_t active_passes,
                        cudaStream_t stream) {
    if (records.spec.layers == FoldGeometry48x48::kLayers &&
        records.spec.qk_heads == FoldGeometry48x48::kQkHeads &&
        records.spec.value_heads == FoldGeometry48x48::kValueHeads &&
        records.spec.conv_channels == FoldGeometry48x48::kConvChannels) {
        launch_replay_fold_fixed<FoldGeometry48x48, GdnReplayFoldKernelRows, false>(
            records, states, rows, active_batch, active_passes, stream);
        return;
    }
    if (records.spec.layers == FoldGeometry30x32::kLayers &&
        records.spec.qk_heads == FoldGeometry30x32::kQkHeads &&
        records.spec.value_heads == FoldGeometry30x32::kValueHeads &&
        records.spec.conv_channels == FoldGeometry30x32::kConvChannels) {
        launch_replay_fold_fixed<FoldGeometry30x32, GdnReplayFoldKernelRows, false>(
            records, states, rows, active_batch, active_passes, stream);
        return;
    }
    if (records.spec.layers == FoldGeometry36x24::kLayers &&
        records.spec.qk_heads == FoldGeometry36x24::kQkHeads &&
        records.spec.value_heads == FoldGeometry36x24::kValueHeads &&
        records.spec.conv_channels == FoldGeometry36x24::kConvChannels) {
        launch_replay_fold_fixed<FoldGeometry36x24, GdnReplayFoldKernelRows, false>(
            records, states, rows, active_batch, active_passes, stream);
        return;
    }
    if (records.spec.layers == FoldGeometry36x48::kLayers &&
        records.spec.qk_heads == FoldGeometry36x48::kQkHeads &&
        records.spec.value_heads == FoldGeometry36x48::kValueHeads &&
        records.spec.conv_channels == FoldGeometry36x48::kConvChannels) {
        launch_replay_fold_fixed<FoldGeometry36x48, GdnReplayFoldKernelRows, false>(
            records, states, rows, active_batch, active_passes, stream);
        return;
    }
    throw std::invalid_argument("GDN replay fold launcher received an unregistered geometry");
}

void launch_replay_fold_path(const GdnReplayRecords& records, LinearAttentionStateAllLayersView states,
                             const GdnReplayPathFoldKernelRows& rows, std::int32_t active_batch,
                             cudaStream_t stream) {
    if (records.spec.layers == FoldGeometry48x48::kLayers &&
        records.spec.qk_heads == FoldGeometry48x48::kQkHeads &&
        records.spec.value_heads == FoldGeometry48x48::kValueHeads &&
        records.spec.conv_channels == FoldGeometry48x48::kConvChannels) {
        launch_replay_fold_fixed<FoldGeometry48x48, GdnReplayPathFoldKernelRows, true>(
            records, states, rows, active_batch, 1, stream);
        return;
    }
    if (records.spec.layers == FoldGeometry30x32::kLayers &&
        records.spec.qk_heads == FoldGeometry30x32::kQkHeads &&
        records.spec.value_heads == FoldGeometry30x32::kValueHeads &&
        records.spec.conv_channels == FoldGeometry30x32::kConvChannels) {
        launch_replay_fold_fixed<FoldGeometry30x32, GdnReplayPathFoldKernelRows, true>(
            records, states, rows, active_batch, 1, stream);
        return;
    }
    if (records.spec.layers == FoldGeometry36x24::kLayers &&
        records.spec.qk_heads == FoldGeometry36x24::kQkHeads &&
        records.spec.value_heads == FoldGeometry36x24::kValueHeads &&
        records.spec.conv_channels == FoldGeometry36x24::kConvChannels) {
        launch_replay_fold_fixed<FoldGeometry36x24, GdnReplayPathFoldKernelRows, true>(
            records, states, rows, active_batch, 1, stream);
        return;
    }
    if (records.spec.layers == FoldGeometry36x48::kLayers &&
        records.spec.qk_heads == FoldGeometry36x48::kQkHeads &&
        records.spec.value_heads == FoldGeometry36x48::kValueHeads &&
        records.spec.conv_channels == FoldGeometry36x48::kConvChannels) {
        launch_replay_fold_fixed<FoldGeometry36x48, GdnReplayPathFoldKernelRows, true>(
            records, states, rows, active_batch, 1, stream);
        return;
    }
    throw std::invalid_argument("GDN replay fold path launcher received an unregistered geometry");
}

namespace {

// Tree-16 verify record capture: one block per (row, tree column), 256 threads copying that column's
// conv (pre-conv projection), key/value (post-conv) and {g,beta} record slices. Columns at or past
// the row's live node count stay untouched: the path fold only reads accepted path columns, which
// are live nodes.
__global__ void __launch_bounds__(256) tree_record_columns_kernel(GdnTreeRecordColumnsArgs a) {
    const int flat = static_cast<int>(blockIdx.x);
    const int row  = flat / a.width;
    const int col  = flat - row * a.width;
    if (row >= a.rows || col >= a.live[row]) { return; }
    const int tid = static_cast<int>(threadIdx.x);
    const std::int64_t record_col = flat; // row * width + col, this layer's record plane
    for (int i = tid; i < a.conv_channels; i += 256) {
        a.conv_record[record_col * a.conv_channels + i] =
            a.qkv[record_col * a.conv_channels + i];
    }
    const int key_width   = a.key_dim * a.qk_heads;
    const int value_width = a.value_dim * a.value_heads;
    for (int i = tid; i < key_width; i += 256) {
        a.key_record[record_col * key_width + i] = a.key[record_col * key_width + i];
    }
    for (int i = tid; i < value_width; i += 256) {
        a.value_record[record_col * value_width + i] = a.value[record_col * value_width + i];
    }
    for (int h = tid; h < a.value_heads; h += 256) {
        // GdnReplayRecordLayer::gate is [2, value_heads, width, rows] with the two values
        // contiguous (ne0=2), and the replay fold reads it as uint2 pairs per (column, head):
        // gate[2 * (record_col * value_heads + h)] = g, [+1] = beta. Writing g then beta as two
        // separate head blocks (the old layout) only happened to work for value_heads == 1; on
        // Qwen4-35B (32 value heads) the fold read g values as beta and exploded the recurrent
        // state after the first tree round.
        const std::int64_t pair =
            (static_cast<std::int64_t>(record_col) * a.value_heads + h) * 2;
        a.gate_record[pair]     = a.g[record_col * a.value_heads + h];
        a.gate_record[pair + 1] = a.beta[record_col * a.value_heads + h];
    }
}

} // namespace

void launch_tree_record_columns(const GdnTreeRecordColumnsArgs& args, cudaStream_t stream) {
    if (args.rows <= 0 || args.rows > 8 || args.width <= 0 ||
        args.total_columns != args.width * args.rows || args.conv_channels <= 0 ||
        args.key_dim <= 0 || args.qk_heads <= 0 || args.value_dim <= 0 ||
        args.value_heads <= 0) {
        throw std::invalid_argument("GDN tree record capture: invalid rectangle");
    }
    tree_record_columns_kernel<<<dim3(static_cast<unsigned>(args.rows * args.width)), 256, 0,
                                 stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail::gated_delta_net
