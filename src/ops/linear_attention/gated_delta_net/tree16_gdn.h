#pragma once

// Module-internal ops for the Tree-16 GDN per-node verify and accepted-path fold.
//
// The tree verify writes per-column ReplaySSM records (qkv projection, post-conv key/value and
// {g,beta}) into the existing GdnReplayRecords buffer for the layer; after the greedy tree accept
// the accepted path's record columns are replayed through every GDN layer from the persistent
// source slot into the persistent destination StateImage slot. Both operations are VRAM-only and
// leave the chain gdn_replay_fold path untouched.

#include "core/tensor.h"
#include "ninfer/ops/gdn_replay.h"

#include <cstdint>
#include <span>

#include <cuda_runtime.h>

namespace ninfer::ops {

struct GdnReplayPathFoldRow {
    std::int32_t source_state_slot      = -1;
    std::int32_t destination_state_slot = -1;
    const std::int32_t* path            = nullptr; // device I32 [commit_columns]
    std::int32_t commit_columns         = 0;       // a + 1, in [0, records.spec.width]
};

// Path-gather sibling of gdn_replay_fold. For every row it replays the record columns
// path[0..commit_columns) in path order through every GDN layer from source_state_slot into
// destination_state_slot. `path` is a device I32 array; its values must be in [0, records.spec.width)
// (not host-validated). With path[k] == k the result is bit-identical to gdn_replay_fold on the same
// records and slots. commit_columns == 0 is a strict no-op for that row (no record/state access).
// Rows follow the chain fold's slot rules: source/destination may alias in place per row,
// destinations are distinct, and no destination overwrites another active row's source.
void gated_delta_net_replay_fold_path(const GdnReplayRecords& records,
                                      LinearAttentionStateAllLayersView states,
                                      std::span<const GdnReplayPathFoldRow> rows,
                                      cudaStream_t stream);

// Copies one GDN layer's per-column tree verify records into `records` (a layer slice from
// GdnReplayRecords::layer / layer_for_pass): qkv is the pre-conv projection column, key/value are
// the post-conv recurrence input columns, g/beta are the control columns of the verify rectangle
// ([.., T] with T = width * batch, column = row * width + tree column). Only columns
// [0, live[row]) are copied; tail columns stay untouched. width in [2, 16], batch in [1, 8].
void gated_delta_net_tree_capture_records(const Tensor& qkv, const Tensor& key, const Tensor& value,
                                          const Tensor& g, const Tensor& beta,
                                          const GdnReplayRecordLayer& records,
                                          std::int32_t width, std::int32_t batch,
                                          const std::int32_t* live, cudaStream_t stream);

} // namespace ninfer::ops
