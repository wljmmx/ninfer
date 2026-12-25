#pragma once

// Finish-time streamed-QSA export fallback.
//
// A bound-row export is only possible while the checkpoint's KV address still owns a stream row.
// detach_checkpoint() snapshots the row blocks before deactivation into local_qsa_stream, so a
// finish export whose bound row is already gone can still publish the pass-0 blocks. Without this
// the LMCache publish guard sees qsa_stream_blocks == 0 and skips the whole finish record.
//
// Pure host helper so the selection rule is testable without a GPU or a live server.

#include <cstdint>
#include <vector>

namespace ninfer::models::text_arch::detail {

// Returns true and copies snapshot pass 0 into the main-row export when the direct bound-row
// export produced nothing. A non-zero exported_blocks means the direct export won and is left
// untouched. The snapshot must carry at least one pass with matching kv/index vectors.
[[nodiscard]] inline bool apply_finish_qsa_stream_fallback(
    std::uint32_t exported_blocks, std::uint32_t snapshot_blocks,
    const std::vector<std::vector<std::byte>>& snapshot_kv,
    const std::vector<std::vector<std::byte>>& snapshot_index,
    std::vector<std::byte>* out_kv, std::vector<std::byte>* out_index,
    std::uint32_t* out_blocks) {
    if (exported_blocks != 0 || snapshot_blocks == 0 || snapshot_kv.empty() ||
        snapshot_kv.size() != snapshot_index.size() || snapshot_kv.front().empty() ||
        out_kv == nullptr || out_index == nullptr || out_blocks == nullptr) {
        return false;
    }
    *out_kv    = snapshot_kv.front();
    *out_index = snapshot_index.front();
    *out_blocks = snapshot_blocks;
    return true;
}

} // namespace ninfer::models::text_arch::detail
