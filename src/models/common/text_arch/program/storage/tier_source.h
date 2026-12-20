#pragma once

// Q54: what the third tier hands to a request, and what it deliberately is not.
//
// A checkpoint is a REFERENCE: it names an address space some sequence already owns, and the whole
// capture path is built on that - identity, pins, reference counts, a record that outlives the
// request that made it. An import from disk is an OWNERSHIP TRANSFER: the bytes arrive, nothing in
// this process owns them yet, and the request that asked for them becomes the owner.
//
// Trying to express the second as the first is what produced a chain of failures: a record with no
// identity that checkpoint_matches() must refuse, pages pinned by a requirement that exists to
// protect a request still using them, a page reference count that has to be 1 for a hand-over but 2
// after materialize+adopt, and two inspect_source() passes that must agree about a source whose
// identity was established by a lookup rather than by a ledger.
//
// So the import gets its own type and its own entry into binding. Nothing here is a checkpoint.

#include "core/kv_tier.h"
#include "models/common/text_arch/program/storage/kv_address_space.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

namespace ninfer::models::ple {
struct PleSlotSnapshot;
}

namespace ninfer::models::text_arch::detail {

// Qwen4Exp's PLE n-gram history only travels in the third-tier payload when this is set. Default
// off keeps the measured path unchanged: an old tier block without the sidecar, or any engine
// rollback that only reads two spans, is a miss, never a half-restored context.
[[nodiscard]] inline bool tier_ple_payload_enabled() noexcept {
    const char* value = std::getenv("NINFER_TIER_PLE");
    return value != nullptr && *value != '\0' && std::strcmp(value, "0") != 0;
}

// Owns everything an import brought in, and owns it alone. Dereference order matters: the address
// space is released before the page store it borrows, so the fields are declared in reverse of the
// release order a destructor would need if the store were owned here (it is not - both pointers are
// owned by the program).
struct TierSource {
    // The KV run, as a brand-new inactive address space holding exactly the imported pages.
    std::optional<KVAddressSpaceHandle> text;
    std::optional<KVAddressSpaceHandle> backend;
    std::uint32_t frontier       = 0;
    std::uint32_t backend_frontier = 0;

    // The state image, already published as a host replica. It is not attached to any checkpoint
    // record: it belongs to the request that adopts this source, and to nothing else.
    std::optional<StateImageHandle> state;

    // Qwen4Exp's PLE n-gram history at the checkpointed frontier. The tier's optional PleState span
    // carries it; binding imports it into the destination lane before any forward runs. Null for
    // models without PLE and for two-span payloads (which tier_open refuses for a PLE model).
    std::shared_ptr<const ::ninfer::models::ple::PleSlotSnapshot> ple;

    // QSA per-state-slot tail of the state slot this checkpoint's image was captured in. Not part
    // of the StateImage: binding restores it into whichever physical slot the imported image will
    // occupy (pending_device_slot), on the same transfer stream as the image copy.
    std::vector<std::byte> qsa_tail;

    // Streamed QSA: the checkpoint row's host K/V blocks (layer-major, `qsa_stream_blocks` blocks
    // per layer) and the matching index-plane slices. Binding writes them into the table row the
    // imported address is bound to, then the resolver repopulates the device map on demand.
    std::vector<std::byte> qsa_stream_kv;
    std::vector<std::byte> qsa_stream_index;
    std::uint32_t qsa_stream_blocks     = 0;
    std::uint32_t qsa_stream_source_row = 0;

    // Who must give this back if the request is never admitted. Kept explicit rather than implied by
    // a handle, because there is no record to look it up from - that is the whole point.
    bool materialised_host_copy = false;
};

} // namespace ninfer::models::text_arch::detail
