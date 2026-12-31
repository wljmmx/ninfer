#pragma once

#include <cstddef>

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

} // namespace ninfer::models::text_arch::detail
