#pragma once

// task-22: port of Strata f4206a902 (A3) - proactive slot-budget chunking of streamed-KV
// resolve + sparse-attention passes.
//
// A QSA layer owns one device slot pool (`n_slots` 4-token blocks) shared by every query row of a
// pass. `kv_stream_resolve_qsa_serial` only mutates the residency map when the number of distinct
// blocks named by the call fits the pool; an overflowing call leaves the map untouched and sets
// ctl[3] (kv_stream.cu, `kv_stream_claim_misses`), and the sparse GQA read then serves every
// unresolved block through the slot<0 host fallback - slow UVA reads of the pinned host window
// ("slow by design" in sparse_gqa_addresses). The direct host-tier branch had no overflow
// recovery: a wide prefill/verify rectangle whose selected-block union exceeds the pool silently
// degraded to host reads (measured on the 262K bench: first overflow at 131072 tokens with
// n_slots=32768, ~0.7-1.4M host block addresses per launch, 266 ms/layer vs 12 ms).
//
// Strata's A3 computes the number of query rows that fit one resolve+attention pass
// (`kv_stream_max_rows_per_chunk`, v0.2.47 engine/include/strata/kernels/kv_stream.hpp:88-94):
// each query touches at most `ceil(cap / page_size) + 2` distinct blocks (selected cells mapped to
// pages plus boundary pages), and rows = n_slots / blocks_per_q (at least 1).
//
// Mapping to ninfer: the selected ids are already 4-token blocks (no page division), and the
// resolver visits at most `selected_blocks` selected ids plus one partial tail block per query
// (kv_stream.cu:101-133). This port keeps Strata's "+2" budget shape as one extra block of margin
// over the exact `selected_blocks + 1` read set: the same "+1 -> +2" change Strata made to
// `max_pages_per_q` in verify.cpp:3826. The demand sizer's exact `selected_blocks + 1` contract in
// kv_stream_demand_plan.h is untouched (it is a guaranteed-overflow-free query window, not the
// slot-budget chunk).

#include <cstdint>

namespace ninfer::ops::detail::qsa {

// Per-query block budget used for slot-budget arithmetic (union bounds and chunk sizes).
// Strata's `max_pages_per_q = ceil(cap / page_size) + 2` maps to `selected_blocks + 2` here:
// ninfer's residency unit is already the 4-token block, and the exact read set of one query is
// `selected_blocks` ids plus its partial tail block.
[[nodiscard]] constexpr std::int32_t
kv_stream_query_block_budget(std::int32_t selected_blocks) noexcept {
    return selected_blocks > 0 ? selected_blocks + 2 : 2;
}

// Maximum query rows that can share one resolve + attention pass without overflowing `n_slots`.
// Mirrors Strata's kv_stream_max_rows_per_chunk(n_slots, cap, page_size): a non-positive pool or
// selection budget yields 1 (the caller keeps its halving/fallback path), and the result is at
// least 1 even when one query's worst-case budget exceeds the pool.
[[nodiscard]] constexpr std::int32_t
kv_stream_max_rows_per_chunk(std::int32_t n_slots, std::int32_t selected_blocks) noexcept {
    if (n_slots <= 0 || selected_blocks <= 0) return 1;
    const std::int32_t budget = kv_stream_query_block_budget(selected_blocks);
    const std::int32_t rows   = n_slots / budget;
    return rows > 1 ? rows : 1;
}

} // namespace ninfer::ops::detail::qsa
