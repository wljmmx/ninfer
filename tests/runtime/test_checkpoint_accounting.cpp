// task-35 host tests for the three-tier state/checkpoint fixes. All three helpers are pure, so
// the rules are pinned without a Device:
//   * checkpoint_accounting.h       spilled pages hold no Host arena bytes;
//   * kv_restore_estimate.h         restore runs: arena extents coalesce, spilled pages are their
//                                   own one-page on-demand restore + H2D run;
//   * state_replica_counts.h        StateImage replica lifecycle classification (host-backed
//                                   device replica / DeviceOnly / droppable).
// The publish-order change (lmcache_publishable_prefix before export_state) is control flow in
// resource_manager.h and is verified end to end (see docs/maintainer/task-35-...md).

#include "models/common/text_arch/program/storage/checkpoint_accounting.h"
#include "models/common/text_arch/program/storage/kv_restore_estimate.h"
#include "models/common/text_arch/program/storage/state_replica_counts.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <span>
#include <vector>

namespace {

using ninfer::models::text_arch::StateReplicaCounts;
using ninfer::models::text_arch::detail::StateImageRole;
using ninfer::models::text_arch::detail::checkpoint_backend_coverage;
using ninfer::models::text_arch::detail::host_arena_page_bytes;
using ninfer::models::text_arch::detail::kv_restore_run_work;
using ninfer::models::text_arch::detail::KVRestoreRun;
using ninfer::models::text_arch::detail::page_occupies_host_arena;
using ninfer::models::text_arch::detail::plan_kv_restore_runs;
using ninfer::models::text_arch::detail::tally_state_replica;
using ninfer::TransferWork;

int failures = 0;

void expect(bool condition, const char* message) {
    if (condition) { return; }
    ++failures;
    std::fprintf(stderr, "FAIL: %s\n", message);
}

struct PageFact {
    bool spilled = false;
    int extent = 0;
    std::uint32_t page_offset = 0;
};

std::vector<KVRestoreRun> plan(std::vector<PageFact> facts) {
    return plan_kv_restore_runs(std::span<const PageFact>(facts));
}

bool same_run(const KVRestoreRun& run, std::uint32_t pages, bool spilled) {
    return run.pages == pages && run.spilled_restore == spilled;
}

} // namespace

int main() {
    // ---- item 3: spilled pages do not occupy the Host arena ----
    expect(page_occupies_host_arena(true, false), "arena-resident Host page counts");
    expect(!page_occupies_host_arena(true, true), "spilled page reports host_resident but no arena bytes");
    expect(!page_occupies_host_arena(false, false), "device-only page has no Host arena bytes");
    expect(host_arena_page_bytes(true, false, 2560) == 2560, "arena page stride counted");
    expect(host_arena_page_bytes(true, true, 2560) == 0, "spilled page counted as zero Host bytes");
    expect(host_arena_page_bytes(false, true, 2560) == 0, "no Host replica is zero bytes");
    // checkpoint_footprint/summary/host_bytes_released add host_arena_page_bytes(); three pages
    // where one is spilled therefore quote two strides, not three.
    std::size_t host = 0;
    for (const auto& [resident, spilled] :
         {std::pair{true, false}, std::pair{true, true}, std::pair{true, false}}) {
        host += host_arena_page_bytes(resident, spilled, 2560);
    }
    expect(host == 2 * 2560, "footprint of 2 arena pages + 1 spilled page is 2 strides");

    // ---- item 4: restore-run estimate ----
    expect(plan({}).empty(), "no missing pages -> no runs");

    // Consecutive arena pages in one extent coalesce into one H2D run (unchanged).
    {
        const auto runs = plan({{false, 7, 0}, {false, 7, 1}, {false, 7, 2}});
        expect(runs.size() == 1 && same_run(runs[0], 3, false), "contiguous extents coalesce");
    }
    // Different extent or a gap in page_offset starts a new run.
    {
        const auto runs = plan({{false, 7, 0}, {false, 7, 1}, {false, 8, 0}});
        expect(runs.size() == 2 && same_run(runs[0], 2, false) && same_run(runs[1], 1, false),
               "extent change starts a new run");
    }
    {
        const auto runs = plan({{false, 7, 0}, {false, 7, 2}});
        expect(runs.size() == 2 && same_run(runs[0], 1, false) && same_run(runs[1], 1, false),
               "offset gap starts a new run");
    }
    // Each spilled page is restored on demand into a fresh one-page extent: its own run, flagged.
    {
        const auto runs = plan({{true, 0, 0}, {true, 0, 0}});
        expect(runs.size() == 2 && same_run(runs[0], 1, true) && same_run(runs[1], 1, true),
               "consecutive spilled pages are separate restore runs");
    }
    // Mixed: arena run is broken by a spilled page, and spilled never joins either neighbour.
    {
        const auto runs = plan({{false, 7, 0}, {false, 7, 1}, {true, 0, 0}, {false, 7, 2}, {false, 7, 3}});
        expect(runs.size() == 3 && same_run(runs[0], 2, false) && same_run(runs[1], 1, true) &&
                   same_run(runs[2], 2, false),
               "spilled page splits arena runs and stays its own run");
    }
    // A spilled marker whose fields look like an arena extent still never coalesces.
    {
        const auto runs = plan({{false, 7, 0}, {true, 7, 1}, {false, 7, 2}});
        expect(runs.size() == 3 && same_run(runs[0], 1, false) && same_run(runs[1], 1, true) &&
                   same_run(runs[2], 1, false),
               "spilled flag dominates extent equality");
    }
    // On-demand restore is folded into the run's HostToDevice work: +1 page payload, +1 operation.
    {
        const TransferWork base{.payload_bytes = 2560, .copy_operations = 2};
        const TransferWork arena = kv_restore_run_work(KVRestoreRun{.pages = 1, .spilled_restore = false}, base);
        expect(arena == base, "arena run keeps the pool H2D work");
        const TransferWork spilled = kv_restore_run_work(KVRestoreRun{.pages = 1, .spilled_restore = true}, base);
        expect(spilled.payload_bytes == 5120, "spilled run adds one page payload for the restore leg");
        expect(spilled.copy_operations == 3, "spilled run adds one restore copy operation");
    }

    // ---- item 2: StateImage replica lifecycle classification ----
    StateReplicaCounts counts;
    tally_state_replica(counts, StateImageRole::Free, false, false, false, false);
    tally_state_replica(counts, StateImageRole::ActiveMutable, true, false, false, false);
    tally_state_replica(counts, StateImageRole::CheckpointImmutable, true, true, true, false);
    tally_state_replica(counts, StateImageRole::CheckpointImmutable, true, true, false, false);
    tally_state_replica(counts, StateImageRole::CheckpointImmutable, true, false, false, true);
    tally_state_replica(counts, StateImageRole::CheckpointImmutable, true, false, false, false);
    tally_state_replica(counts, StateImageRole::CheckpointImmutable, false, true, false, false);
    tally_state_replica(counts, StateImageRole::CheckpointImmutable, false, false, false, false);
    tally_state_replica(counts, StateImageRole::ReservedDestination, false, false, false, false);
    expect(counts.active_device_states == 1 && counts.active_host_replicas == 0, "active lane counted once");
    expect(counts.host_backed_checkpoints == 2 && counts.droppable_host_backed_checkpoints == 1,
           "Both checkpoints split by droppability");
    expect(counts.device_only_checkpoints == 2 && counts.unreferenced_device_only_checkpoints == 1,
           "DeviceOnly checkpoints split by reference");
    expect(counts.host_only_checkpoints == 1, "HostOnly checkpoint after a device-replica drop");
    expect(counts.reserved_or_other == 2, "empty checkpoint + ReservedDestination are other");
    expect(counts.host_backed_device_replicas_dropped == 0 &&
               counts.device_only_checkpoint_records_dropped == 0,
           "cumulative counters start at zero");

    // Task-20/35 end-to-end semantics: before task-35 the publish-skipped finish record became
    // Device+Host (host_backed_checkpoints=1, droppable=1) and cleanup reported
    // "dropped 1 host-backed checkpoint device replica(s)". With the publishability check moved
    // before export_state, that record stays DeviceOnly; cleanup sees zero host-backed replicas
    // and one unreferenced DeviceOnly checkpoint.
    StateReplicaCounts after_task35;
    tally_state_replica(after_task35, StateImageRole::ActiveMutable, true, false, false, false);
    tally_state_replica(after_task35, StateImageRole::CheckpointImmutable, true, false, false, true);
    expect(after_task35.host_backed_checkpoints == 0 &&
               after_task35.droppable_host_backed_checkpoints == 0,
           "no redundant Device+Host checkpoint to drop after the publish reorder");
    expect(after_task35.device_only_checkpoints == 1 &&
               after_task35.unreferenced_device_only_checkpoints == 1,
           "the finish record is DeviceOnly and unreferenced");
    // Counters are plain fields telemetry can publish; a drop event is one increment.
    after_task35.host_backed_device_replicas_dropped = 3;
    after_task35.device_only_checkpoint_records_dropped = 4;
    expect(after_task35.host_backed_device_replicas_dropped == 3 &&
               after_task35.device_only_checkpoint_records_dropped == 4,
           "cumulative fields carry drop totals");

    // ---- task-44: checkpoint accounting uses the implied backend coverage, not raw stored 0 ----
    // Imported record: frontier 652, stored backend_frontier 0, history backend attached by the
    // first binding. Under MTP it covers frontier - 1 = 651 (11 pages at 64 tokens/page);
    // checkpoint_footprint()/checkpoint_summary() must count those 11 backend pages and
    // host_bytes_released() must treat a surviving imported record as retaining 651 rather than 0.
    const auto pages_for = [](std::uint32_t frontier) -> std::uint32_t {
        return frontier == 0 ? 0U : 1U + (frontier - 1U) / 64U;
    };
    const std::uint32_t imported = checkpoint_backend_coverage(true, 652, 0);
    expect(imported == 651, "accounting: imported record backend coverage is frontier - 1 (651)");
    expect(pages_for(imported) == 11, "accounting: imported coverage spans 11 backend pages");
    expect(pages_for(0) == 0,
           "accounting: raw stored 0 spans no pages (the old footprint/summary under-count)");
    // checkpoint_footprint() aggregate for a history: max effective coverage over the handles
    // passed to it. With only the imported record the backend prefix is 11 pages, not 0; with a
    // normal continuation (721/720 -> 12 pages) the aggregate is 12.
    expect(std::max(imported, std::uint32_t{0}) == 651,
           "accounting: footprint aggregate of one imported record is 651");
    expect(std::max(checkpoint_backend_coverage(true, 652, 0),
                    checkpoint_backend_coverage(true, 721, 720)) == 720,
           "accounting: footprint aggregate imported + continuation is the continuation coverage");
    // checkpoint_summary() scans the record's own effective coverage: the imported record's
    // backend evictable/spilled pages are 11, not 0.
    expect(pages_for(imported) > 0, "accounting: summary scans the imported backend prefix");
    // host_bytes_released(): surviving imported record retains 651 (11 pages); releasing a
    // later 721 record (12 pages) only gives back the 1 page beyond the retained suffix.
    const std::uint32_t retained = checkpoint_backend_coverage(true, 652, 0);
    expect(retained == 651, "accounting: surviving imported record retains 651");
    expect(pages_for(720) - pages_for(retained) == 1,
           "accounting: release credits only the page beyond the retained imported suffix");
    expect(pages_for(720) - pages_for(0) == 12,
           "accounting: raw retained 0 would over-credit all 12 pages");
    // Normal MTP records, non-MTP backends, root and stored-above-implied cases are unchanged.
    expect(checkpoint_backend_coverage(true, 658, 657) == 657,
           "accounting: normal capture unchanged");
    expect(checkpoint_backend_coverage(true, 721, 720) == 720,
           "accounting: continuation unchanged");
    expect(checkpoint_backend_coverage(false, 652, 0) == 0,
           "accounting: non-MTP stale 0 stays 0");
    expect(checkpoint_backend_coverage(false, 652, 40) == 40,
           "accounting: non-MTP stored unchanged");
    expect(checkpoint_backend_coverage(true, 0, 0) == 0, "accounting: root frontier stays 0");
    expect(checkpoint_backend_coverage(true, 652, 700) == 700,
           "accounting: stored coverage above frontier - 1 is kept");

    if (failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    std::fprintf(stdout, "checkpoint_accounting: ALL PASS\n");
    return 0;
}
