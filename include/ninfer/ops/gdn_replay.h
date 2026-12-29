#pragma once

#include "core/gdn_replay_records.h"
#include "core/linear_attention_state.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <span>

namespace ninfer::ops {

struct GdnReplayFoldRow {
    std::int32_t source_state_slot;
    std::int32_t destination_state_slot;
    std::int32_t commit_columns;
};

/**
 * Prepared Op: gdn_replay_fold
 *
 * Replays each row's [0,commit_columns) record prefix across every registered GDN layer and
 * updates the caller-selected absolute linear-attention destination state slot. rows[b] always maps
 * to physical record row b; rows are not filtered, compressed, or reordered in the single-pass
 * form. The active row count is rows.size() and must be in [1,records.spec.record_capacity].
 *
 * source_state_slot and destination_state_slot are in [0,states.spec.slot_count). A row may be
 * in-place. Destinations are distinct and cannot overwrite another active row's source.
 * source_state_slot is the absolute slot used to produce that row's records. commit_columns is in
 * [0,T]. Zero is a
 * strict no-op for the row: no record or state is read and neither recurrent state nor convolution
 * history is written. For a positive extent, the Op consumes raw key/value/{g,beta} records in
 * order, writes the final FP32 recurrent state, and sets convolution history to
 * tail_3(old_history || conv_record[0:commit_columns]). Both state regions must be bit-identical
 * to the corresponding Nth snapshot of the same full physical record-producing block, with the
 * same initial state and represented inputs. Projection is not re-evaluated at the commit width.
 *
 * Construction validates the immutable record/state geometry, layout, address ranges and
 * disjointness once. execute() validates only active rows, state selectors and commit extents.
 * The bound record/state addresses must remain stable for the plan lifetime. CUDA Graph capture
 * copies row descriptors by value; replay consumes record/state contents at the bound addresses,
 * while changing host row descriptors requires a new capture.
 *
 * The Op admits the registered all-layer geometries (48,16,48,10240), (30,16,32,8192),
 * (36,16,48,10240) and (36,8,24,5120) as (layers,Q/K heads,V heads,conv channels); it owns no
 * workspace or device allocation, and does not read query or generate token output. The four
 * record planes are read-only, disjoint, and do not overlap either state region.
 */
class GdnReplayFoldPlan {
public:
    GdnReplayFoldPlan(const GdnReplayRecords& records, LinearAttentionStateAllLayersView states);

    void execute(std::span<const GdnReplayFoldRow> rows, cudaStream_t stream) const;
    // Multi-pass form: rows are pass-major, rows[p * active_batch + lane]. Pass zero reads the
    // base layer bank; extra passes read the compact layer bank selected by extra_layer_mask.
    // active_batch is in [1,record_capacity], and active_passes is in [1,8]. Both extents must be
    // positive and rows.size() must equal active_batch * active_passes. All rows across every pass
    // form one active set: destinations must be globally distinct and cannot overwrite any other
    // active row's source. The single launch creates no cross-pass dependencies, so one pass
    // cannot consume another pass's destination in the same execute() call.
    void execute(std::span<const GdnReplayFoldRow> rows, std::int32_t active_batch,
                 std::int32_t active_passes, cudaStream_t stream) const;

private:
    GdnReplayRecords records_;
    LinearAttentionStateAllLayersView states_;
};

} // namespace ninfer::ops
