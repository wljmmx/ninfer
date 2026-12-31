#pragma once

#include "core/transfer_work.h"

#include <cstdint>
#include <span>
#include <vector>

namespace ninfer::models::text_arch::detail {

// task-35: restore-run estimate for pages that have no Device replica.
//
// The real restore path (binding collect() -> enqueue_context_transfers()) first calls
// ensure_host_resident() on every missing page, then groups the pages into H2D copies by
// contiguous (Host extent, page_offset). A page whose Host replica is only the spill marker has
// no extent; ensure_host_resident() reads it back from the spill file into a *fresh one-page*
// Host extent, so it can neither join a neighbour's H2D run nor carry one, and it costs one
// restore copy (file -> arena) on top of its own one-page H2D copy.
//
// planning/source.cpp used to infer runs from HostKVPageReplica::extent/page_offset directly.
// That happened to split spilled pages only because two invalid extent handles compare equal
// while their page_offset stays 0; nothing said so, and the restore copy was never priced. This
// header makes both explicit so the estimate is computed (and tested) by the same rule the copy
// path actually follows. The restore path itself is unchanged.
struct KVRestoreRun {
    std::uint32_t pages   = 0;      // pages copied in this H2D run
    bool spilled_restore  = false;  // single spilled page: Host restore precedes the H2D copy
};

// `PageFact` is any type with:
//   bool spilled;                          // Host replica is the spill marker, no arena extent
//   Extent extent;                         // comparable with ==; ignored for spilled pages
//   std::uint32_t page_offset;
// The caller passes ONLY pages that lack a Device replica, in logical order.
template <typename PageFact>
[[nodiscard]] std::vector<KVRestoreRun> plan_kv_restore_runs(std::span<const PageFact> pages) {
    std::vector<KVRestoreRun> runs;
    KVRestoreRun current{};
    const PageFact* previous = nullptr;
    const auto flush = [&] {
        if (current.pages != 0) {
            runs.push_back(current);
            current = KVRestoreRun{};
        }
        previous = nullptr;
    };
    for (const PageFact& page : pages) {
        if (page.spilled) {
            // On-demand Host restore, then a fresh single-page extent: always its own run.
            flush();
            runs.push_back(KVRestoreRun{.pages = 1, .spilled_restore = true});
            continue;
        }
        if (previous != nullptr && previous->extent == page.extent &&
            previous->page_offset + 1U == page.page_offset) {
            ++current.pages;
        } else {
            flush();
            current = KVRestoreRun{.pages = 1, .spilled_restore = false};
        }
        previous = &page;
    }
    flush();
    return runs;
}

// TransferWork for one planned run. `h2d_work` is the pool's host_transfer_run_work(run.pages).
// A spilled run needs the on-demand Host restore first (ensure_host_resident: spill-file read +
// fresh one-page arena extent). TransferWork has no SSD/restore account, so that leg is folded
// into the same HostToDevice requirement as one more page payload and one more copy operation —
// conservative (never less than the H2D copy alone), and only the candidate cost estimate sees it.
[[nodiscard]] inline TransferWork kv_restore_run_work(const KVRestoreRun& run,
                                                      TransferWork h2d_work) noexcept {
    if (run.spilled_restore) {
        h2d_work.payload_bytes += h2d_work.payload_bytes;
        h2d_work.copy_operations += 1U;
    }
    return h2d_work;
}

} // namespace ninfer::models::text_arch::detail
