#pragma once

#include "ops/softmax_attention/qsa/stream_layout.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace ninfer::ops { struct E8TraceRecord; }

namespace ninfer::ops::detail::qsa {

template <class T>
struct PrepareColumns {
    T* data;
    std::int64_t column, outer;

    __device__ T* at(int feature, std::int64_t c, int row = 0) const {
        return data + feature + c * column + std::int64_t(row) * outer;
    }
};

template <class T>
struct PreparePage {
    T* data;
    std::int64_t row, head, page;

    __device__ T* at(int p, int h, int slot) const {
        return data + std::int64_t(p) * row + std::int64_t(h) * head + std::int64_t(slot) * page;
    }
};

// Defined by the E8 codec header (namespace ninfer::ops).
struct PrepareArguments {
    const __nv_bfloat16 *q, *k, *v, *iq, *ik, *wq, *wk, *wiq, *wik;
    __nv_bfloat16 *out_q, *out_iq;
    const std::int32_t *positions, *rope, *valid, *table_rows, *slots, *offsets, *tables;
    std::int64_t table_stride;
    PrepareColumns<const __nv_bfloat16> tail;
    PrepareColumns<const std::int32_t> first_rope;
    PrepareColumns<__nv_bfloat16> raw_records;
    PrepareColumns<std::int32_t> rope_records;
    PreparePage<__nv_bfloat16> index_keys;
    PreparePage<std::uint8_t> keys, values, key_scales, value_scales;
    int tokens, batch, axes, kv_heads, query_heads;
    float epsilon;
    double frequency[32];
    // Default-off diagnostic (NINFER_QSA_E8_DUMP): print one line per E8 subspace with the values
    // its residual-axis decision was made from, for the row `e8_dump_row` (-1 = the executing row).
    int e8_dump     = 0;
    int e8_dump_row = -1;
    int e8_dump_plane = -1;
    int e8_dump_head  = -1;
    // Default-off input-side export (NINFER_QSA_V_SRC_TRACE): what prepare_kv actually read for one
    // (t, head) - the row index `m` it derived, the position `p` it wrote to, and the 256 projection
    // values it encoded.
    float* v_trace       = nullptr;
    int* v_trace_count   = nullptr;
    int v_trace_capacity = 0;
    int v_trace_t        = -1;
    int v_trace_head     = -1;
    // Default-off entry log (NINFER_QSA_PREP_ENTRY): every (t, head) this kernel reaches, unfiltered,
    // capped by NINFER_QSA_PREP_ENTRY_N. Answers whether a pass reaches prepare_kv at all.
    int* prep_entry_count = nullptr;
    int prep_entry_n      = 0;
    ninfer::ops::E8TraceRecord* trace_out = nullptr;
    int* trace_count         = nullptr;
    int trace_capacity       = 0;
    // Streamed prepare fork (null/false on the original 64-token paged cache). The host pool is
    // authoritative; `stream_slots` is the optional write-through destination when the block is
    // currently resident. `stream_index_keys` is the direct GPU-resident [block][128] BF16 plane.
    std::uint8_t* stream_host_blocks = nullptr;
    std::uint8_t* stream_host_window = nullptr;
    const std::int32_t* stream_host_slot_table = nullptr;
    std::uint8_t* stream_slots = nullptr;
    const std::int32_t* stream_slot_table = nullptr;
    __nv_bfloat16* stream_index_keys = nullptr;
    // Optional symmetric-int8 index-key plane: when stream_index_scales is non-null, completed
    // blocks are written as 128 int8 values into stream_index_keys_q8 with one float scale per
    // block in stream_index_scales (dequant = q*scale). Null keeps the BF16 plane above.
    std::int8_t* stream_index_keys_q8 = nullptr;
    float* stream_index_scales = nullptr;
    int stream_index_bits = 0; // 0 = BF16, 8 = int8, 4 = packed int4, 1 = float8 E4M3
    // Optional Q8 superblock plane (one block per 4 leaf blocks): pointer null disables it.
    std::int8_t* stream_coarse_index_keys_q8 = nullptr;
    float* stream_coarse_index_scales = nullptr;
    std::int64_t stream_blocks_per_row = 0;
    // R4b: compact index-plane row mapping (0 = identity/full). These apply ONLY to the index
    // writes below; the streamed KV write in prepare_cache.cuh keeps the logical table row.
    int index_max_concurrency = 0;
    int index_active_lanes = 0;
    SparseGqaStreamLayout stream_layout{};
    // true: folded gain-1 weights, effective gain = 1 + weight (Qwen3.8 text QSA artifacts).
    // false: raw checkpoint gammas, effective gain = weight (Qwen4 MTP sidecar).
    bool norm_unit_offset = true;
};
} // namespace ninfer::ops::detail::qsa
