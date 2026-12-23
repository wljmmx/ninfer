// task-94: ring feed arena leases. A synthetic two-layer, six-bank cache (NINFER_RING2) feeds a
// complement through a fake ExpertArenaSource; both the synchronous and the async/ahead
// (make_consumer_wait) paths must record completion evidence and release every taken lease token.
#include "core/expert_cache.h"
#include "core/expert_file.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <span>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

using namespace ninfer;

int fail(const char* what) {
    std::fprintf(stderr, "expert cache ring lease test: %s\n", what);
    return 1;
}

struct FakeLeaseArena final : ExpertArenaSource {
    std::uint64_t image_bytes = 0;
    mutable std::mutex mutex;
    mutable std::unordered_map<std::uint64_t, std::size_t> active;
    mutable std::size_t leased = 0;
    mutable std::size_t released = 0;
    mutable std::vector<std::pair<std::uint32_t, std::uint32_t>> tickets;
    mutable std::vector<std::byte> bytes;

    const std::byte* arena_image(std::uint32_t, std::uint32_t,
                                 std::uint64_t& bytes_out) const override {
        bytes_out = 0;
        return nullptr;
    }

    std::optional<ArenaLease> arena_lease_image(std::uint32_t bank, std::uint32_t expert,
                                                std::uint64_t owner_token) const override {
        std::lock_guard<std::mutex> guard(mutex);
        if (owner_token == 0 || image_bytes == 0) { return std::nullopt; }
        if (bytes.size() != image_bytes) {
            bytes.assign(static_cast<std::size_t>(image_bytes), std::byte{0x5a});
        }
        std::optional<ArenaLease> lease;
        lease.emplace();
        lease->bank = bank;
        lease->expert = expert;
        lease->slot = static_cast<std::uint32_t>(tickets.size());
        lease->generation = 1;
        lease->host_ptr = bytes.data();
        lease->bytes = image_bytes;
        lease->owner_token = owner_token;
        ++active[owner_token];
        ++leased;
        tickets.emplace_back(bank, expert);
        return lease;
    }

    void release_leases(std::uint64_t owner_token) override {
        std::lock_guard<std::mutex> guard(mutex);
        const auto found = active.find(owner_token);
        if (found == active.end()) { return; }
        released += found->second;
        active.erase(found);
    }

    std::size_t active_count() const {
        std::lock_guard<std::mutex> guard(mutex);
        std::size_t total = 0;
        for (const auto& entry : active) { total += entry.second; }
        return total;
    }
};

struct PatternReader final : ExpertBlobReader {
    std::uint64_t image_bytes = 0;
    void read_entry(const ExpertFileEntry& entry,
                    std::span<std::byte> destination) const override {
        std::memset(destination.data(), 0x33, static_cast<std::size_t>(entry.image_bytes));
    }
};

} // namespace

int main() {
#if defined(_WIN32)
    _putenv_s("NINFER_RING2", "1");
#else
    setenv("NINFER_RING2", "1", 1);
#endif

    DeviceContext device(0);
    constexpr std::uint32_t kBankCount = 6; // two layers x three banks
    constexpr std::uint32_t kPerBank = 8;
    const std::uint64_t shape[] = {256, 256};
    const auto geometry = weight_geometry(QType::BF16, QuantLayout::Contiguous, shape);

    ExpertCacheConfig config;
    config.capacity_bytes = 1u << 20;
    std::vector<ExpertBankSpec> specs;
    for (std::uint32_t b = 0; b < kBankCount; ++b) {
        specs.push_back({{geometry}, {geometry}, kPerBank, false});
    }
    auto requirements =
        describe_expert_cache(std::span<const ExpertBankSpec>(specs.data(), specs.size()), config);
    if (requirements.banks.size() != kBankCount) { return fail("describe_expert_cache"); }
    const auto entry_bytes = requirements.banks[0].entry_bytes;
    // One pool slot per bank: the ring complement is experts [6, 8) in each 8-expert run.
    config.capacity_bytes = static_cast<std::uint64_t>(kBankCount) * entry_bytes;
    requirements =
        describe_expert_cache(std::span<const ExpertBankSpec>(specs.data(), specs.size()), config);

    std::vector<WeightParent> parents(kBankCount * kPerBank * 2);
    std::vector<std::vector<const WeightParent*>> gate_ptrs(kBankCount);
    std::vector<std::vector<const WeightParent*>> down_ptrs(kBankCount);
    std::size_t parent_at = 0;
    for (std::uint32_t b = 0; b < kBankCount; ++b) {
        gate_ptrs[b].reserve(kPerBank);
        down_ptrs[b].reserve(kPerBank);
        for (std::uint32_t e = 0; e < kPerBank; ++e) {
            for (int matrix = 0; matrix < 2; ++matrix) {
                auto& parent = parents[parent_at];
                parent.geometry = geometry;
                parent.data = nullptr; // the fake arena is the only byte source
                parent.device = Device::cpu();
                (matrix == 0 ? gate_ptrs[b] : down_ptrs[b])
                    .push_back(&parents[parent_at]);
                ++parent_at;
            }
        }
    }
    std::vector<ExpertBankPair> pairs(kBankCount);
    for (std::uint32_t b = 0; b < kBankCount; ++b) {
        pairs[b] = ExpertBankPair{ExpertBankView{gate_ptrs[b].data(), kPerBank},
                                  ExpertBankView{down_ptrs[b].data(), kPerBank}};
    }

    std::vector<ExpertFileBank> file_banks(kBankCount);
    for (std::uint32_t b = 0; b < kBankCount; ++b) {
        for (std::uint32_t e = 0; e < kPerBank; ++e) {
            ExpertFileEntry entry;
            entry.image_bytes = entry_bytes;
            entry.chunks.push_back({b, static_cast<std::uint64_t>(e) * entry_bytes, entry_bytes, 0});
            file_banks[b].experts.push_back(std::move(entry));
        }
    }
    PatternReader reader;
    reader.image_bytes = entry_bytes;

    FakeLeaseArena arena;
    arena.image_bytes = entry_bytes;
    ExpertCache cache(std::span<const ExpertBankSpec>(specs.data(), specs.size()), requirements,
                      device, std::span<const ExpertBankPair>(pairs.data(), pairs.size()),
                      std::span<const ExpertFileBank>(file_banks.data(), file_banks.size()),
                      &reader);
    cache.attach_arena(&arena);
    if (!cache.ring_ready() || cache.ring_layers() != 2) {
        std::fprintf(stderr, "expert cache ring lease test: ring_ready=%d layers=%u\n",
                     cache.ring_ready() ? 1 : 0, cache.ring_layers());
        return fail("synthetic ring geometry did not allocate two layers");
    }

    // Sync feed layer 0, then the ahead/async feed layer 1. Both take arena leases; neither event
    // has been waited on by the host yet, so both tokens must still be live before the settle.
    cache.ring_feed_layer(0, std::span<const ExpertCacheKey>{}, nullptr, /*complement_only=*/true);
    cache.ring_wait_ready(0, nullptr);
    if (arena.active_count() == 0) { return fail("sync ring feed took no arena lease"); }
    cache.ring_feed_layer_async(1, nullptr);
    cache.ring_wait_ready(1, nullptr);
    if (arena.active_count() == 0) { return fail("async ring feed took no arena lease"); }

    // The completion events are on the copy stream; querying them through wait_for_progress must
    // release each token. (The old async branch set no pending bit, so the tokens were invisible.)
    for (int attempt = 0; attempt < 2000 && arena.active_count() != 0; ++attempt) {
        cache.wait_for_progress(nullptr);
        if (arena.active_count() == 0) { break; }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    if (arena.active_count() != 0) {
        return fail("ring lease token was not released after its completion event landed");
    }
    if (arena.leased == 0 || arena.released != arena.leased) {
        return fail("ring lease counts do not balance");
    }
    for (const auto& ticket : arena.tickets) {
        if (ticket.first >= kBankCount || ticket.second >= kPerBank) {
            return fail("ring lease ticket has an unexpected bank/expert");
        }
    }

    std::printf("expert cache ring lease test: leases=%zu released=%zu sync=ok async=ok\n",
                arena.leased, arena.released);
    return 0;
}
