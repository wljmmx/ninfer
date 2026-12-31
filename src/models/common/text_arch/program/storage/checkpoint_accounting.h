#pragma once

#include "models/common/text_arch/program/storage/checkpoint_backend_requirement.h"

#include <cstddef>
#include <cstdint>

namespace ninfer::models::text_arch::detail {

// task-35: a spilled KV page keeps a Host replica marker (host_replica() with a spill_slot), so
// host_resident() stays true for readers; its bytes live in the spill file and occupy NO Host
// arena. Every accounting path that quotes Host-arena bytes (checkpoint_footprint(),
// checkpoint_summary(), host_bytes_released()) must therefore exclude spilled pages: counting
// them overstates how many arena bytes a release gives back. Kept pure so the host test pins the
// predicate without a Device.
[[nodiscard]] inline bool page_occupies_host_arena(bool host_resident, bool spilled) noexcept {
    return host_resident && !spilled;
}

[[nodiscard]] inline std::size_t host_arena_page_bytes(bool host_resident, bool spilled,
                                                       std::size_t page_stride) noexcept {
    return page_occupies_host_arena(host_resident, spilled) ? page_stride : 0U;
}

// task-44: backend coverage used by the checkpoint accounting paths (checkpoint_footprint(),
// checkpoint_summary(), host_bytes_released()). They must use the same implied coverage as
// refresh_history_requirements() and reclaim_backend_frontier(): an imported record (LMCache /
// checkpoint bytes; stored backend_frontier == 0, history backend attached by the first binding)
// covers frontier - 1 under MTP. Reading the raw stored 0 here counted zero backend pages in the
// footprint/summary (understating the retained backend prefix) and left retained_backend at 0 in
// host_bytes_released() (crediting a release with backend pages a surviving imported record still
// needs). Normal MTP records store frontier - 1 already (max is a no-op); non-MTP and frontier 0
// keep the stored value.
[[nodiscard]] inline std::uint32_t
checkpoint_backend_coverage(bool mtp, std::uint32_t frontier,
                            std::uint32_t stored_backend_frontier) noexcept {
    return checkpoint_backend_requirement(mtp, frontier, stored_backend_frontier);
}

} // namespace ninfer::models::text_arch::detail
