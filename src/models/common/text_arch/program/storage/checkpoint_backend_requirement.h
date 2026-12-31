#pragma once

#include <algorithm>
#include <cstdint>

namespace ninfer::models::text_arch::detail {

// Backend (draft / MTP) KV coverage a retained checkpoint on one KV history requires.
//
// The text side has always derived its requirement from the record's frontier; the backend side
// used only the stored `backend_frontier`. Under MTP those are not the same number: a binding
// reuses the draft KV through `reuse_frontier - 1` (binding.cpp overrides
// transaction.backend_frontier with reuse_frontier - 1 for every source whose history carries a
// backend), regardless of what the record stored. A record that arrived without a backend — an
// LMCache restore carries text KV + state image only, and the backend address is attached on the
// first binding — keeps `backend_frontier == 0` even after that history gained a filled backend.
// When the record's higher-frontier sibling (the finish-time Continuation) was retired, the old
// aggregate truncated the backend address to 0 and the next identical request failed in
// prepare_activation() with "KV address space is not reservable for activation"
// (activation frontier 651 above committed frontier 0).
//
// For every normal record the stored value already equals frontier - 1 under MTP, so this helper
// is a no-op there; it only supplies the implied coverage for a stale record. It is kept pure so
// the rule can be pinned by a host test without a Device.
[[nodiscard]] inline std::uint32_t
checkpoint_backend_requirement(bool mtp, std::uint32_t frontier,
                               std::uint32_t stored_backend_frontier) noexcept {
    if (mtp && frontier != 0) {
        return std::max(stored_backend_frontier, frontier - 1U);
    }
    return stored_backend_frontier;
}

// What may actually be registered on (or trimmed from) the backend address right now.
//
// A checkpoint requirement may never exceed the address's committed frontier
// (KVAddressSpaceStore::set_checkpoint_requirement throws "KV checkpoint requirement exceeds
// committed frontier"). The implied coverage above is about what a *future* reuse will ask for,
// so at the moment a history first gains its backend (the binding's own
// refresh_history_requirements() runs before the prefill has written anything; committed is
// still 0) the requirement has to be clamped to what the address holds. Reading the stale 0 back
// into the requirement is what produced the task-20 failure in the first place, so the clamp is
// applied here and not by skipping the implied coverage: once the prefill/decode has committed
// the draft KV, the next refresh keeps frontier - 1 and the trim stops cutting below it.
[[nodiscard]] inline std::uint32_t
clamp_checkpoint_backend_requirement(std::uint32_t required,
                                     std::uint32_t committed_frontier) noexcept {
    return std::min(required, committed_frontier);
}

[[nodiscard]] inline std::uint32_t
applied_checkpoint_backend_requirement(bool mtp, std::uint32_t frontier,
                                       std::uint32_t stored_backend_frontier,
                                       std::uint32_t committed_frontier) noexcept {
    return clamp_checkpoint_backend_requirement(
        checkpoint_backend_requirement(mtp, frontier, stored_backend_frontier),
        committed_frontier);
}

} // namespace ninfer::models::text_arch::detail
