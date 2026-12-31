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

// task-40: reclaim-quote view of a record's backend coverage.
//
// reclaim.cpp attributes backend pages to checkpoint holders (physical_owner_sets), computes the
// retained suffix after a release (released_resources) and revalidates demotion holders
// (start_demote) through kv_pages_for_frontier(frontier). All three must use the same implied
// coverage as refresh_history_requirements() above:
//   * an imported record (LMCache / checkpoint bytes: text KV + state only, kv->backend attached
//     to the shared history on the first binding) keeps backend_frontier == 0 in its payload,
//     while the binding reuses draft KV through frontier - 1 under MTP. Feeding the raw 0 into
//     the owner map gives the record a zero-page backend interval -> its backend pages are
//     attributed to nobody and the reclaim quote underestimates (no release candidate / fewer
//     backend pages than are really held);
//   * the same raw 0 in released_resources() would leave retained_backend at 0 for a surviving
//     imported record, over-crediting a release with pages the retained record still needs;
//   * start_demote() would skip the imported record as a holder of pages it covers and refuse a
//     valid demotion ("Holder" mismatch).
// Normal records store frontier - 1 already (max() is a no-op); non-MTP keeps the stored value.
[[nodiscard]] inline std::uint32_t
reclaim_backend_frontier(bool mtp, std::uint32_t frontier,
                         std::uint32_t stored_backend_frontier) noexcept {
    return checkpoint_backend_requirement(mtp, frontier, stored_backend_frontier);
}

} // namespace ninfer::models::text_arch::detail
