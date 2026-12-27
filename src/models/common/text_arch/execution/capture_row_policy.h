#pragma once

#include <cstdint>
#include <vector>

namespace ninfer::models::text_arch::execution {

// task-76: graph capture needs one free KV execution row per row of a representative batch.
// The text table is always allocated. A backend table (MTP or DFlash Full) is optional: pack-native
// DFlash2 artifacts have no Full table, so backend_rows is empty and the old capture path wrote
// 0..batch-1 into the unused dflash_kv_table_rows ingress. Do not require backend rows that were
// never allocated, and keep the old fallback mapping for that unused ingress.
[[nodiscard]] inline bool graph_capture_rows_available(
    std::uint32_t batch_size, std::uint32_t text_free_rows, bool backend_allocated,
    std::uint32_t backend_free_rows) noexcept {
    if (batch_size == 0U || batch_size > text_free_rows) { return false; }
    return !backend_allocated || batch_size <= backend_free_rows;
}

[[nodiscard]] inline std::int32_t graph_capture_backend_row(
    std::uint32_t row, const std::vector<std::int32_t>& selected_backend_rows) noexcept {
    return selected_backend_rows.empty() ? static_cast<std::int32_t>(row)
                                         : selected_backend_rows[row];
}

} // namespace ninfer::models::text_arch::execution
