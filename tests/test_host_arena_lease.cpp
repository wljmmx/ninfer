// task-94: HostExpertResidency arena leases. A leased slot must stay untouched by later fills
// (claim scans skip it) until release_leases(token); probes are non-leasing; legacy settle releases
// only the legacy token; release is idempotent and token-scoped.
#include "core/expert_cache.h"
#include "models/common/text_arch/execution/host_expert_residency.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <span>
#include <utility>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace {

using namespace ninfer;
using namespace ninfer::models::text_arch::execution;

int fail(const char* what) {
    std::fprintf(stderr, "host arena lease test: %s\n", what);
    return 1;
}

std::byte* allocate_pageable(std::uint64_t bytes) {
#if defined(_WIN32)
    void* memory = VirtualAlloc(nullptr, static_cast<SIZE_T>(bytes), MEM_RESERVE | MEM_COMMIT,
                                PAGE_READWRITE);
    return static_cast<std::byte*>(memory);
#else
    return static_cast<std::byte*>(std::malloc(static_cast<std::size_t>(bytes)));
#endif
}

struct PatternReader final : ExpertBlobReader {
    const std::vector<std::vector<std::byte>>* images = nullptr;
    std::uint64_t image_bytes = 0;

    void read_entry(const ExpertFileEntry& entry,
                    std::span<std::byte> destination) const override {
        const auto offset = entry.chunks.empty() ? 0 : entry.chunks.front().file_offset;
        const std::size_t expert =
            image_bytes == 0 ? 0 : static_cast<std::size_t>(offset / image_bytes);
        if (expert >= images->size() || destination.size() < entry.image_bytes) {
            throw std::runtime_error("bad host arena lease test read");
        }
        std::memcpy(destination.data(), (*images)[expert].data(),
                    static_cast<std::size_t>(entry.image_bytes));
    }
};

bool slot_present(HostExpertResidency& residency, std::uint32_t expert, std::uint64_t& bytes) {
    return residency.arena_probe_image(0, expert, bytes);
}

} // namespace

int main() {
    constexpr std::uint32_t kCount = 4;
    const std::uint64_t shape[] = {256, 256};
    const auto expert_geometry = weight_geometry(QType::BF16, QuantLayout::Contiguous, shape);
    ExpertBankSpec spec{{expert_geometry}, {expert_geometry}, kCount, false};
    ExpertCacheConfig config;
    config.capacity_bytes = 1u << 20; // only used to describe the entry layout
    const auto requirements =
        describe_expert_cache(std::span<const ExpertBankSpec>(&spec, 1), config);
    if (requirements.banks.size() != 1) { return fail("describe_expert_cache"); }
    const auto entry_bytes = requirements.banks[0].entry_bytes;

    std::vector<std::vector<std::byte>> images(
        kCount, std::vector<std::byte>(static_cast<std::size_t>(entry_bytes)));
    for (std::uint32_t e = 0; e < kCount; ++e) {
        for (std::size_t i = 0; i < images[e].size(); ++i) {
            images[e][i] = static_cast<std::byte>((e + 1) * 41 + (i * 7) % 239);
        }
    }
    PatternReader reader;
    reader.images = &images;
    reader.image_bytes = entry_bytes;

    ExpertFileBank file_bank;
    for (std::uint32_t e = 0; e < kCount; ++e) {
        ExpertFileEntry entry;
        entry.image_bytes = entry_bytes;
        entry.chunks.push_back({0, static_cast<std::uint64_t>(e) * entry_bytes, entry_bytes, 0});
        file_bank.experts.push_back(std::move(entry));
    }

    // The tier is handed a pageable 2-slot block; no Device involved.
    const std::uint64_t slot_stride = (entry_bytes + (128u * 1024u) - 1) / (128u * 1024u) *
                                      (128u * 1024u);
    const std::uint64_t block_bytes = 2 * slot_stride;
    auto* memory = allocate_pageable(block_bytes);
    if (memory == nullptr) { return fail("allocate pageable host arena block"); }
    HostArenaBlock block;
    block.host = memory;
    block.device = nullptr;
    block.bytes = block_bytes;
    block.pageable = true;

    const auto bank_shape = [] {
        std::uint64_t bank_shape[] = {kCount * 256u, 256u};
        return weight_geometry(QType::BF16, QuantLayout::Contiguous, bank_shape);
    }();
    const WeightBankRegion region{0, kCount, 256, 256};
    const auto matrix_layout = describe_weight_bank(bank_shape, region);
    HostExpertBankDesc desc;
    desc.entry = requirements.banks[0];
    desc.gate_up_layout = matrix_layout;
    desc.down_layout = matrix_layout;
    desc.gate_up_geometry = bank_shape;
    desc.down_geometry = bank_shape;
    desc.per_expert = false;
    desc.resident = 0;
    HostWarmBudget budget;
    budget.routed_bytes = block_bytes;

    HostExpertResidency residency(std::span<const HostExpertBankDesc>(&desc, 1),
                                 std::span<const ExpertFileBank>(&file_bank, 1), &reader,
                                 budget, block);
    if (residency.routed_capacity() < 2) { return fail("host tier has fewer than two slots"); }

    auto ensure = [&](std::initializer_list<std::int32_t> experts) {
        const std::vector<std::int32_t> values(experts);
        residency.ensure(ExpertBankId{0}, std::span<const std::int32_t>(values), nullptr);
    };

    ensure({0, 1});
    std::uint64_t bytes = 0;
    if (!slot_present(residency, 0, bytes) || !slot_present(residency, 1, bytes)) {
        return fail("initial fill did not place both experts");
    }
    if (residency.slot_budget().in_flight != 0) {
        return fail("probe unexpectedly took a lease");
    }

    // Probe calls must not lease: with both slots probed, a third expert must still be claimable
    // (one of 0/1 is evicted) rather than throwing "every slot is in flight".
    ensure({2});
    if (residency.slot_budget().in_flight != 0) {
        return fail("probing changed the in-flight count");
    }
    std::uint32_t kept = kCount;
    for (std::uint32_t e : {0u, 1u}) {
        if (slot_present(residency, e, bytes)) { kept = e; }
    }
    if (kept == kCount || !slot_present(residency, 2, bytes)) {
        return fail("probe caused a slot to stay leased / third expert not placed");
    }

    // Take a token lease on the surviving expert, then force another fill. The fill must evict the
    // unleased slot (expert 2), not the leased one.
    const std::uint64_t token = 7;
    auto lease = residency.arena_lease_image(0, kept, token);
    if (!lease || lease->host_ptr == nullptr || lease->bytes != entry_bytes) {
        return fail("arena_lease_image did not return the expected ticket");
    }
    if (residency.slot_budget().in_flight != 1) {
        return fail("lease did not increment the in-flight count");
    }
    ensure({3});
    if (residency.slot_budget().in_flight != 1) {
        return fail("fill under lease cleared/changed the lease count");
    }
    if (!slot_present(residency, kept, bytes) || !slot_present(residency, 3, bytes)) {
        return fail("leased slot was evicted or the new expert was not placed");
    }
    std::uint64_t copy_bytes = 0;
    std::vector<std::byte> snapshot(static_cast<std::size_t>(entry_bytes));
    if (!residency.arena_image_copy(0, kept, snapshot.data(), entry_bytes, copy_bytes) ||
        copy_bytes != entry_bytes || snapshot != images[kept]) {
        return fail("leased slot's bytes changed under a fill");
    }

    // Token-scoped release: a second token remains live after releasing the first.
    const std::uint64_t token2 = 8;
    auto lease2 = residency.arena_lease_image(0, 3, token2);
    if (!lease2 || residency.slot_budget().in_flight != 2) {
        return fail("second token lease did not take");
    }
    residency.release_leases(token);
    residency.release_leases(token); // idempotent
    if (residency.slot_budget().in_flight != 1) {
        return fail("release_leases(token) did not drop exactly its own lease");
    }
    residency.release_leases(999999); // unknown token: no-op
    if (residency.slot_budget().in_flight != 1) { return fail("unknown release changed counts"); }
    residency.release_leases(token2);
    if (residency.slot_budget().in_flight != 0) {
        return fail("releasing token2 did not clear the last lease");
    }

    // Legacy raw-pointer API still works and settles only its own legacy token.
    auto legacy_lease = residency.arena_lease_image(0, kept, HostExpertResidency::kLegacyLeaseToken);
    if (!legacy_lease) { return fail("legacy lease could not be taken"); }
    if (residency.slot_budget().in_flight != 1) { return fail("legacy lease count wrong"); }
    residency.uploads_settled();
    if (residency.slot_budget().in_flight != 0) {
        return fail("legacy uploads_settled did not release the legacy token");
    }
    residency.uploads_settled(); // idempotent

    std::printf("host arena lease test: lease=ok claim_skip=ok probe_nonleasing=ok "
                "token_release=ok legacy=ok\n");
    return 0;
}
