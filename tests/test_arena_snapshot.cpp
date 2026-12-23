// Regression for task-90/task-91: ExpertCache::upload_one must use the validated
// ExpertArenaSource::arena_image_copy snapshot, never the raw arena_image pointer, and must keep
// the artifact fallback when the arena refuses (including the legacy default implementation).
#include "core/expert_cache.h"
#include "core/expert_file.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <span>
#include <utility>
#include <vector>

namespace {

using namespace ninfer;

int fail(const char* what) {
    std::fprintf(stderr, "arena snapshot test: %s\n", what);
    return 1;
}

struct MemoryReader final : ExpertBlobReader {
    const std::vector<std::vector<std::byte>>* images = nullptr;
    std::uint64_t image_bytes = 0;

    void read_entry(const ExpertFileEntry& entry,
                    std::span<std::byte> destination) const override {
        const std::uint64_t chunk_offset = entry.chunks.empty() ? 0 : entry.chunks.front().file_offset;
        const std::size_t expert = image_bytes == 0 ? 0 : static_cast<std::size_t>(chunk_offset / image_bytes);
        if (expert >= images->size()) { throw std::runtime_error("bad test artifact offset"); }
        std::memcpy(destination.data(), (*images)[expert].data(),
                    static_cast<std::size_t>(entry.image_bytes));
    }
};

// A source whose raw arena_image() exposes a poison buffer: if upload_one ever takes that pointer
// (instead of asking arena_image_copy for a private snapshot) the pool receives 0xEE bytes and
// validate_slot_bytes() fails. arena_image_copy snapshots the correct image, then immediately
// poisons the live buffer as a fill could after the copy returns.
struct SnapshotArena final : ExpertArenaSource {
    const std::vector<std::vector<std::byte>>* images = nullptr;
    std::uint64_t image_bytes = 0;
    bool refuse = false;
    mutable std::size_t raw_calls = 0;
    mutable std::size_t copy_calls = 0;
    mutable std::uint64_t last_capacity = 0;
    mutable std::vector<std::pair<std::uint32_t, std::uint32_t>> copies;
    mutable std::vector<std::byte> live;

    const std::byte* arena_image(std::uint32_t, std::uint32_t,
                                 std::uint64_t& bytes) const override {
        ++raw_calls;
        live.assign(static_cast<std::size_t>(image_bytes), std::byte{0xEE});
        bytes = image_bytes;
        return live.data();
    }

    bool arena_image_copy(std::uint32_t bank, std::uint32_t expert, std::byte* dst,
                          std::uint64_t capacity, std::uint64_t& bytes) const override {
        ++copy_calls;
        copies.emplace_back(bank, expert);
        last_capacity = capacity;
        bytes = 0;
        if (refuse || dst == nullptr || capacity < image_bytes ||
            expert >= images->size()) {
            return false;
        }
        std::memcpy(dst, (*images)[expert].data(), static_cast<std::size_t>(image_bytes));
        bytes = image_bytes;
        // Simulate a fill overwriting the arena slot immediately after the snapshot returns.
        live.assign(static_cast<std::size_t>(image_bytes), std::byte{0xEE});
        return true;
    }
};

// A source that predates arena_image_copy (uses the interface default). The default must refuse,
// upload_one must fall back to the artifact, and the raw arena_image() must never be consulted.
struct LegacyArena final : ExpertArenaSource {
    std::uint64_t image_bytes = 0;
    mutable std::size_t raw_calls = 0;
    mutable std::vector<std::byte> live;

    const std::byte* arena_image(std::uint32_t, std::uint32_t,
                                 std::uint64_t& bytes) const override {
        ++raw_calls;
        live.assign(static_cast<std::size_t>(image_bytes), std::byte{0xEE});
        bytes = image_bytes;
        return live.data();
    }
};

} // namespace

int main() {
    DeviceContext device(0);
    const std::uint64_t shape[] = {256, 256};
    const auto geometry = weight_geometry(QType::BF16, QuantLayout::Contiguous, shape);

    std::vector<WeightParent> detached(2);
    std::vector<const WeightParent*> detached_pointers(2);
    for (std::size_t i = 0; i < detached.size(); ++i) {
        detached[i].geometry = geometry;
        detached[i].data     = nullptr; // any Host-replica read would fail
        detached[i].device   = Device::cpu();
        detached_pointers[i] = &detached[i];
    }
    ExpertBankView detached_view{detached_pointers.data(), 2};
    ExpertBankPair detached_pair{detached_view, detached_view};
    ExpertBankSpec spec{{geometry}, {geometry}, 2, false};

    ExpertCacheConfig config;
    config.capacity_bytes = 1u << 20;
    const auto requirements = describe_expert_cache(std::span<const ExpertBankSpec>(&spec, 1), config);
    if (requirements.banks.size() != 1) { return fail("bank plan is wrong"); }
    const auto image_bytes = requirements.banks[0].entry_bytes;
    if (image_bytes < 1024) { return fail("unexpectedly small entry image"); }

    std::vector<std::vector<std::byte>> images(2, std::vector<std::byte>(image_bytes));
    for (std::size_t e = 0; e < images.size(); ++e) {
        for (std::size_t i = 0; i < images[e].size(); ++i) {
            images[e][i] = static_cast<std::byte>((e + 1) * 73 + (i * 17) % 251);
        }
    }
    MemoryReader reader;
    reader.images = &images;
    reader.image_bytes = image_bytes;

    ExpertFileBank file_bank;
    for (std::uint32_t e = 0; e < 2; ++e) {
        ExpertFileEntry entry;
        entry.image_bytes = image_bytes;
        entry.chunks.push_back({0, static_cast<std::uint64_t>(e) * image_bytes, image_bytes, 0});
        file_bank.experts.push_back(std::move(entry));
    }

    const ExpertCacheKey keys[] = {{0, 0}, {0, 1}};
    const auto specs = std::span<const ExpertBankSpec>(&spec, 1);
    const auto pairs = std::span<const ExpertBankPair>(&detached_pair, 1);
    const auto files = std::span<const ExpertFileBank>(&file_bank, 1);

    // 1. Snapshot path: both experts must come through arena_image_copy, the raw pointer must never
    // be asked for, and the device slots must match the artifact (the live arena is poison).
    SnapshotArena arena;
    arena.images = &images;
    arena.image_bytes = image_bytes;
    {
        ExpertCache cache(specs, requirements, device, pairs, files, &reader);
        cache.attach_arena(&arena);
        cache.prepare(keys);
        cache.wait_for_progress();
        if (cache.uploads() != 2) { return fail("snapshot path did not upload both experts"); }
        if (arena.copy_calls != 2 || arena.copies.size() != 2) {
            return fail("upload_one did not take both snapshots");
        }
        auto copies = arena.copies;
        std::sort(copies.begin(), copies.end());
        if (copies[0] != std::pair<std::uint32_t, std::uint32_t>{0, 0} ||
            copies[1] != std::pair<std::uint32_t, std::uint32_t>{0, 1}) {
            return fail("snapshot request carried the wrong (bank, expert) key");
        }
        if (arena.last_capacity < image_bytes) { return fail("snapshot capacity is too small"); }
        if (arena.raw_calls != 0) { return fail("upload_one asked for the raw arena pointer"); }
        const auto stats = cache.upload_sources();
        if (stats.arena_experts != 2 || stats.ram_bytes == 0) {
            return fail("snapshot uploads were not attributed to the arena/RAM source");
        }
        for (std::uint32_t e = 0; e < 2; ++e) {
            const auto slot = cache.expert_slot(0, e);
            if (!slot || !cache.validate_slot_bytes(0, e, *slot)) {
                return fail("snapshot bytes did not reach the device slot intact");
            }
        }
    }

    // 2. Refused snapshot: upload_one must fall back to the artifact reader and still be exact.
    SnapshotArena refused;
    refused.images = &images;
    refused.image_bytes = image_bytes;
    refused.refuse = true;
    {
        ExpertCache cache(specs, requirements, device, pairs, files, &reader);
        cache.attach_arena(&refused);
        cache.prepare(keys);
        cache.wait_for_progress();
        if (cache.uploads() != 2) { return fail("refused-snapshot fallback did not upload both"); }
        if (refused.copy_calls != 2) { return fail("refused snapshot was not attempted per key"); }
        if (refused.raw_calls != 0) { return fail("fallback consulted the raw arena pointer"); }
        const auto stats = cache.upload_sources();
        if (stats.arena_experts != 0 || stats.file_experts != 2) {
            return fail("refused snapshot did not take the artifact fallback");
        }
        for (std::uint32_t e = 0; e < 2; ++e) {
            const auto slot = cache.expert_slot(0, e);
            if (!slot || !cache.validate_slot_bytes(0, e, *slot)) {
                return fail("artifact fallback bytes are wrong");
            }
        }
    }

    // 3. Interface default: a legacy source that only implements arena_image() gets false from
    // arena_image_copy; upload_one must use the artifact and never read its raw pointer.
    LegacyArena legacy;
    legacy.image_bytes = image_bytes;
    {
        ExpertCache cache(specs, requirements, device, pairs, files, &reader);
        cache.attach_arena(&legacy);
        cache.prepare(keys);
        cache.wait_for_progress();
        if (cache.uploads() != 2) { return fail("legacy default fallback did not upload both"); }
        if (legacy.raw_calls != 0) { return fail("legacy default fell through to raw arena_image"); }
        if (cache.upload_sources().arena_experts != 0) {
            return fail("legacy default was attributed to an arena snapshot");
        }
        for (std::uint32_t e = 0; e < 2; ++e) {
            const auto slot = cache.expert_slot(0, e);
            if (!slot || !cache.validate_slot_bytes(0, e, *slot)) {
                return fail("legacy default artifact fallback bytes are wrong");
            }
        }
    }

    std::printf("arena snapshot test: snapshots=%zu raw_calls=0 fallback=ok legacy_default=ok\n",
                arena.copy_calls);
    return 0;
}
