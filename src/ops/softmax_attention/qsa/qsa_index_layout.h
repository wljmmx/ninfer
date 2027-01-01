#pragma once

// R4b: compact active-row layout for the streamed QSA leaf/coarse index planes.
//
// The logical table row is pass * max_concurrency + lane. A runtime whose elastic StateImage
// currently exposes only `active_lanes` base lanes (state1..state8) only ever addresses lanes
// [0, active_lanes) in each loop pass. The index planes can therefore be allocated for
// `passes * active_lanes` physical rows instead of the full `table_rows = passes * max_concurrency`
// rows. KV block ids, host-tier slot tables, pin/dirty targets and paged (non-streamed) index
// planes keep using the logical row and are intentionally NOT remapped here.
//
// Mapping (active_lanes <= 0, max_concurrency <= 0 or active_lanes >= max_concurrency are the
// identity/full geometry; this also keeps every old caller and every off-switch at full rows):
//   compact_row = (row / max_concurrency) * active_lanes + (row % max_concurrency)
// An inactive logical lane maps to a row occupied by another pass, so callers must validate the
// logical row with qsa_index_row_valid()/qsa_index_row_base() before writing.

#include <cstdint>
#include <cstdlib>
#include <cstring>

#if defined(__CUDACC__)
#define NINFER_QSA_INDEX_LAYOUT_HD __host__ __device__
#else
#define NINFER_QSA_INDEX_LAYOUT_HD
#endif

namespace ninfer::ops::detail::qsa {

// Off by default: GPU bit-exact A/B must pass before the compact allocation becomes the default.
// The same spelling is read by the runtime constructor, the startup [tier-plan] accounting and
// the pure host tests. "0" (or unset/empty) keeps the historical full-table allocation.
#if !defined(__CUDA_ARCH__)
[[nodiscard]] inline bool qsa_index_compact_rows_requested() noexcept {
    const char* value = std::getenv("NINFER_QSA_INDEX_COMPACT_ROWS");
    return value != nullptr && *value != '\0' && std::strcmp(value, "0") != 0;
}
#endif

[[nodiscard]] NINFER_QSA_INDEX_LAYOUT_HD inline int
qsa_compact_index_row(int row, int max_concurrency, int active_lanes) noexcept {
    if (max_concurrency <= 0 || active_lanes <= 0 || active_lanes >= max_concurrency) return row;
    // max_concurrency is the small C1..C8 deployment width (a power of two). Keep the hot
    // indexer/prepare path free of a variable integer divide: use shifts/masks for the shapes the
    // engine actually builds and fall back to the general formula for anything else.
    switch (max_concurrency) {
    case 1: return row;
    case 2: return (row >> 1) * active_lanes + (row & 1);
    case 4: return (row >> 2) * active_lanes + (row & 3);
    case 8: return (row >> 3) * active_lanes + (row & 7);
    case 16: return (row >> 4) * active_lanes + (row & 15);
    default: return (row / max_concurrency) * active_lanes + (row % max_concurrency);
    }
}

[[nodiscard]] NINFER_QSA_INDEX_LAYOUT_HD inline bool
qsa_index_row_valid(int row, int table_rows, int max_concurrency, int active_lanes) noexcept {
    if (row < 0 || row >= table_rows) return false;
    if (max_concurrency <= 0 || active_lanes <= 0 || active_lanes >= max_concurrency) return true;
    return (row % max_concurrency) < active_lanes;
}

[[nodiscard]] NINFER_QSA_INDEX_LAYOUT_HD inline std::uint64_t
qsa_compact_index_rows(std::uint64_t table_rows, std::uint32_t max_concurrency,
                       std::uint32_t active_lanes) noexcept {
    if (max_concurrency == 0 || active_lanes == 0 || active_lanes >= max_concurrency)
        return table_rows;
    return (table_rows / max_concurrency) * active_lanes;
}

// R4b bucket quantization: allocate index rows for a power-of-two lane bucket (clamped to
// max_concurrency) instead of the exact active-lane count. StateImage lane growth/shrink happens
// one lane at a time at quiescent points; without buckets an 8->1 shrink would migrate the whole
// index plane seven times. With buckets the 1..8 lane ladder maps to 1, 2, 4, 4, 8, 8, 8, 8
// mapped lanes, so only bucket crossings migrate (1<->2, 2<->3/4, 4<->5/8) and the mapping
// parameter everywhere is the returned bucket, never the instantaneous lane count.
[[nodiscard]] inline std::uint32_t
qsa_index_bucket_lanes(std::uint32_t active_lanes, std::uint32_t max_concurrency) noexcept {
    if (active_lanes == 0 || max_concurrency == 0) return 0;
    if (active_lanes >= max_concurrency) return max_concurrency;
    std::uint32_t bucket = 1;
    while (bucket < active_lanes) bucket <<= 1;
    return bucket < max_concurrency ? bucket : max_concurrency;
}

// Physical index rows for `active_lanes` real base lanes under the bucket policy. The mapping
// parameter (and every kernel/cache index_active_lanes field) must use qsa_index_bucket_lanes().
[[nodiscard]] inline std::uint64_t
qsa_index_bucket_rows(std::uint64_t table_rows, std::uint32_t max_concurrency,
                      std::uint32_t active_lanes) noexcept {
    const std::uint32_t bucket = qsa_index_bucket_lanes(active_lanes, max_concurrency);
    return qsa_compact_index_rows(table_rows, max_concurrency, bucket);
}

// Physical index-plane block id for (logical_row, g) with logical row = pass * max + lane.
// `blocks_per_row` is the index row stride; g is the leaf-block ordinal within that row.
[[nodiscard]] NINFER_QSA_INDEX_LAYOUT_HD inline std::int64_t
qsa_index_block_id(int table_row, std::int64_t g, std::int64_t blocks_per_row,
                   int max_concurrency, int active_lanes) noexcept {
    return static_cast<std::int64_t>(
               qsa_compact_index_row(table_row, max_concurrency, active_lanes)) *
               blocks_per_row +
           g;
}

// Logical row -> physical index-plane base block (first block of the row). False when the row is
// out of range or names an inactive lane of the compact geometry; checkpoint row I/O uses this so
// an inactive lane is rejected instead of silently landing on another pass's data.
[[nodiscard]] NINFER_QSA_INDEX_LAYOUT_HD inline bool
qsa_index_row_base(std::uint64_t logical_row, std::uint64_t table_rows,
                   std::uint32_t max_concurrency, std::uint32_t active_lanes,
                   std::int64_t blocks_per_row, std::uint64_t& base) noexcept {
    if (logical_row >= table_rows || table_rows > 0x7fffffffULL ||
        blocks_per_row <= 0) {
        return false;
    }
    const int row = qsa_compact_index_row(static_cast<int>(logical_row),
                                          static_cast<int>(max_concurrency),
                                          static_cast<int>(active_lanes));
    // qsa_index_row_valid takes int table_rows; the runtime caps table_rows well below INT_MAX.
    if (!qsa_index_row_valid(static_cast<int>(logical_row), static_cast<int>(table_rows),
                             static_cast<int>(max_concurrency),
                             static_cast<int>(active_lanes))) {
        return false;
    }
    base = static_cast<std::uint64_t>(row) * static_cast<std::uint64_t>(blocks_per_row);
    return true;
}

// Bytes of an index-plane allocation with `to_rows` physical rows when `bytes` is known for
// `from_rows`. Per-row bytes are constant (layers * blocks_per_row * per-block units), so the
// scaling is exact. Returns 0 for a zero/invalid source so callers can treat unknown as no-op.
[[nodiscard]] inline std::uint64_t
qsa_index_scaled_bytes(std::uint64_t bytes, std::uint64_t from_rows,
                       std::uint64_t to_rows) noexcept {
    if (bytes == 0 || from_rows == 0) return 0;
    // The compact geometry is bounded by ~tens of GiB and <= 64 rows; the product is far below
    // 2^64. Divide first to keep the operation overflow-free even for larger debug inputs.
    const std::uint64_t per_row = bytes / from_rows;
    return per_row * to_rows;
}

// Extra device bytes the layer-by-layer index resize needs beyond the current allocation when
// growing from current_rows to target_rows: the net index delta plus the old size of one layer
// (the peak is T(new) + L(old) because the new layer is allocated before the old one is freed).
// Shrinks need no preflight here (the runtime allocates before freeing and returns memory).
[[nodiscard]] inline std::uint64_t
qsa_index_growth_need_device_bytes(std::uint64_t current_device_bytes,
                                   std::uint64_t current_rows, std::uint64_t target_rows,
                                   std::uint64_t layers) noexcept {
    if (current_device_bytes == 0 || current_rows == 0 || layers == 0 ||
        target_rows <= current_rows) {
        return 0;
    }
    const std::uint64_t target_device =
        qsa_index_scaled_bytes(current_device_bytes, current_rows, target_rows);
    const std::uint64_t old_layer = current_device_bytes / layers;
    return (target_device - current_device_bytes) + old_layer;
}

} // namespace ninfer::ops::detail::qsa

#undef NINFER_QSA_INDEX_LAYOUT_HD
