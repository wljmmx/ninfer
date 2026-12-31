#pragma once

#include "runtime/contract/resources.h"

#include <cstddef>

namespace ninfer::runtime {

[[nodiscard]] KvCapacityResolution resolve_kv_capacity(const KvCapacityPolicy& policy,
                                                       const SequenceCapacityCurve& curve,
                                                       std::size_t available_runtime_bytes);

// Split of the per-page device cost into the part that only exists while a page is resident and
// the part that must exist for every logical page (appendix BP).
//
// Both fields default to 0, which keeps the residency model inactive and leaves every existing
// caller byte-identical. Measured on the RTX 4090 / qwen3.8-27b / rk4v4-e8 configuration, the
// 983,044 B stride of a fully resident pool decomposes exactly as
//     payload = 983,040 B  (K/V planes of the 16 full-attention layers == 15,360 B/token x 64)
//     ledger  =       4 B  (one int32 block-table row per logical page at max_concurrency = 1)
// The page pool is sized by *physical* page groups; the block table is sized by *logical* page
// groups, so charging payload per resident page and ledger per logical page is what lets logical
// capacity exceed what the device can hold resident.
struct KvResidencyStrides {
    std::size_t payload_bytes_per_resident_page_group = 0;
    std::size_t ledger_bytes_per_logical_page_group   = 0;
    // port (sm_89): the original model only tiers the pages ABOVE the curve minimum, because the
    // minimum is the fully-resident cost of max_context - so a 256K dense request could never be
    // planned on a card that cannot hold its 9.4 GB KV. With this set the anchor is tiered too: the
    // fixed part of the anchor (workspace, graph, the non-KV persistent layout) stays put, and the
    // resident set falls to whatever the payload stride allows. Off by default, so every existing
    // caller keeps the "planner only, minimum always resident" semantics byte for byte.
    bool tier_minimum_residency = false;
    // Optional ceiling on Device-resident page groups (0 = no ceiling). The streamed-QSA
    // automatic plan sets this to the curve minimum: the legacy paged plane is only an auxiliary
    // plane (the real QSA KV lives in the QSA host tier), so declaring 8 x 1M logical pages for
    // admission must not spend ~300 MiB of Device memory keeping every extra-lane page resident.
    // The pages above the ceiling are backed by the Host arena (and the SSD spill tier behind it)
    // through the existing residency machinery. Explicit capacity plans leave this at 0.
    std::uint32_t resident_cap_page_groups = 0;
};

struct KvResidencyResolution {
    // The capacity the caller declared. For an explicit policy this is the requested page count;
    // for an automatic one it is max_concurrency x max_context (the curve's maximum), because that
    // is what "8 lanes of 204800" asks for. `logical_page_groups` is what the two tiers can actually
    // back, so it may be smaller - and then `degraded` says so.
    std::uint32_t declared_page_groups = 0;
    std::uint32_t logical_page_groups  = 0;
    std::uint32_t resident_page_groups = 0;
    // The Host budget the split was solved against, and whether the declared capacity did not fit
    // inside it (device resident + host backed).
    std::size_t host_budget_bytes = 0;
    bool        degraded          = false;
    // Anchor reservation (at the curve minimum, fully resident) + payload for the resident pages
    // beyond it + ledger for every logical page beyond it.
    std::size_t device_reservation_bytes         = 0;
    // Payload of the logical pages that are not resident; these live on the host side.
    std::size_t host_payload_bytes               = 0;
    // What the fully resident model would demand for the same logical capacity.
    std::size_t fully_resident_reservation_bytes = 0;
    bool        residency_active                 = false;
};

// The one formula both the resolution and the built plan are priced with: the anchor (fully
// resident at the curve minimum) plus payload for the pages resident beyond it plus ledger for every
// logical page beyond it. With `tier_minimum_residency` the anchor's payload is repriced per resident
// page, so `resident < curve.minimum_main_page_groups` is legal.
[[nodiscard]] std::size_t residency_device_bytes(const SequenceCapacityCurve& curve,
                                                 const KvResidencyStrides& strides,
                                                 std::uint32_t logical_page_groups,
                                                 std::uint32_t resident_page_groups);

// Resolves the logical capacity together with the residency the device budget can hold.
// Without `tier_minimum_residency` this is a planning model only: it reports what tiering would need
// and never relaxes the "physical pages >= logical pages" invariant of the decoder state. With it,
// the result IS runnable tiering and `resident_page_groups` is what the device pool must be built
// with.
//
// `available_host_bytes` is the Host arena budget the payload of every non-resident page has to fit
// in. It DEFAULTS TO UNBOUNDED, which is the pre-Host-budget contract (a plan that tiers reports what
// it would need); the engine passes the real figure, and then the logical capacity is capped at what
// device plus Host can back.
//
// An `Automatic` policy is derived from the declaration: logical = curve.maximum_main_page_groups
// (max_concurrency x max_context), device resident from `available_runtime_bytes`, Host pages from
// `available_host_bytes`. Only the residency split adapts; the logical capacity is the one the caller
// asked for unless the Host tier cannot back it, which is reported through `degraded`.
[[nodiscard]] KvResidencyResolution resolve_kv_capacity_with_residency(
    const KvCapacityPolicy& policy, const SequenceCapacityCurve& curve,
    const KvResidencyStrides& strides, std::size_t available_runtime_bytes,
    std::size_t available_host_bytes = static_cast<std::size_t>(-1));

// The Device residency pool is ONE physical page pool, and every live lane's KV address takes whole
// pages out of it. A lane therefore cannot be judged alone: two requests that each fit the pool can
// still over-subscribe it together, and under residency the history has to be resident for the whole
// step (the full-attention layers read all of it), so the overflow has no streaming answer - the
// capacity path answers it by pausing lanes that then pause each other, with nothing driving either
// back. Admission is the one place where the whole answer exists before any execution state is
// booked, so a newcomer that does not fit beside the lanes already resident is refused there.
//
// The three numbers are the page-exact ones: `capacity_tokens` is the live pool edge in tokens,
// `live_tokens` the sum over the lanes already resident of their own page-rounded demand (each lane
// rounds up on its own, because each lane's address owns whole pages - summing tokens first and
// dividing once would under-count), and `request_tokens` the newcomer's page-rounded demand. A zero
// capacity means there is no residency contract (every logical page is resident) and nothing to test.
struct KvResidencyShare {
    std::uint32_t capacity_tokens = 0;
    std::uint32_t live_tokens     = 0;
    std::uint32_t request_tokens  = 0;
};

[[nodiscard]] bool kv_residency_share_fits(const KvResidencyShare& share) noexcept;

} // namespace ninfer::runtime
