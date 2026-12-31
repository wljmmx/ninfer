#pragma once

#include "core/gdn_replay_records.h"
#include "core/linear_attention_state.h"
#include "core/tensor.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::detail::gated_delta_net {

struct alignas(16) GdnReplayFoldKernelRow {
    std::int32_t source_state_slot;
    std::int32_t destination_state_slot;
    std::int32_t commit_columns;
    std::int32_t pass = 0;
};

struct alignas(16) GdnReplayFoldKernelRows {
    GdnReplayFoldKernelRow row[64];
};

// Tree-16 path fold: the same row slots and extent as the chain fold plus the accepted path's
// device path array (`path[k]` is a record column in [0,width), k < commit_columns). `path` is read
// by the kernel; the rows themselves are copied by value, like the chain fold rows. Batch is at most
// kMaximumConcurrency = 8 (record_capacity <= max_concurrency).
struct alignas(16) GdnReplayPathFoldKernelRow {
    std::int32_t source_state_slot;
    std::int32_t destination_state_slot;
    std::int32_t commit_columns;
    std::int32_t reserved = 0;
    const std::int32_t* path = nullptr;
};

struct alignas(16) GdnReplayPathFoldKernelRows {
    GdnReplayPathFoldKernelRow row[8];
};

// Per-column record capture for the Tree-16 verify: copies one layer's projected conv record (qkv,
// pre-conv), its key/value recurrence records (post-conv rectangle outputs) and its {g,beta} gate
// columns into the layer's GdnReplayRecords planes. Columns [0, live[row]) are copied for each row;
// tail columns stay untouched (the path fold never reads them).
struct alignas(16) GdnTreeRecordColumnsArgs {
    const __nv_bfloat16* qkv;
    const __nv_bfloat16* key;
    const __nv_bfloat16* value;
    const float* g;
    const float* beta;
    __nv_bfloat16* conv_record;
    __nv_bfloat16* key_record;
    __nv_bfloat16* value_record;
    float* gate_record;
    std::int32_t conv_channels;
    std::int32_t key_dim;
    std::int32_t qk_heads;
    std::int32_t value_dim;
    std::int32_t value_heads;
    std::int32_t width;
    std::int32_t rows;
    std::int32_t total_columns;
    std::int32_t live[8];
};

void launch_recurrent(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                      const Tensor& beta, float scale, bool normalize_qk, Tensor& ssm_state,
                      Tensor& out, cudaStream_t stream);

void launch_recurrent_inout(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                            const Tensor& beta, float scale, bool normalize_qk,
                            const Tensor& ssm_state_in, Tensor& ssm_state_out, Tensor& out,
                            cudaStream_t stream);

void launch_recurrent_batch_update(const Tensor& q, const Tensor& k, const Tensor& v,
                                   const Tensor& g, const Tensor& beta, float scale,
                                   bool normalize_qk, Tensor& ssm_states,
                                   const Tensor& source_state_slots,
                                   const Tensor& destination_state_slots,
                                   const Tensor& valid_columns, Tensor& out,
                                   cudaStream_t stream,
                                   std::int64_t state_slot_stride = 0);

void launch_recurrent_record(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                             const Tensor& beta, float scale, const Tensor& ssm_states,
                             const Tensor& valid_columns, const Tensor& initial_state_slots,
                             Tensor& key_record, Tensor& value_record, Tensor& gate_record,
                             Tensor& out, cudaStream_t stream,
                             std::int64_t state_slot_stride = 0);

void launch_replay_fold(const GdnReplayRecords& records, LinearAttentionStateAllLayersView states,
                        const GdnReplayFoldKernelRows& rows, std::int32_t active_batch,
                        std::int32_t active_passes, cudaStream_t stream);

void launch_replay_fold_path(const GdnReplayRecords& records, LinearAttentionStateAllLayersView states,
                             const GdnReplayPathFoldKernelRows& rows, std::int32_t active_batch,
                             cudaStream_t stream);

void launch_tree_record_columns(const GdnTreeRecordColumnsArgs& args, cudaStream_t stream);

} // namespace ninfer::ops::detail::gated_delta_net
