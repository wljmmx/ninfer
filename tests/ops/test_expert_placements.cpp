// port (sm_89), P5.2: the batched placement expansion against an independent host implementation.
//
// The split layer publishes one placement word per expert for each of its three runs, and the Device
// derives the four tables the GEMM reads. This test states that derivation AGAIN, on the host, from
// the contract in include/ninfer/ops/moe.h - absent, host bit, slot; mask means "resolves to an
// address"; the pool offset carries the run's own stride and bias; a host slot is its tier's table
// when the tier publishes one and slot*stride otherwise - and compares every table bit for bit.
//
// The batch must be exactly the per-run expansion with the launch shared, so the same fixture is
// also run through the single-run entry point and the two results are compared to each other as well
// as to the oracle. Three runs with different strides, biases and pinned-tier legs make a run mix-up
// visible: a table written with its neighbour's stride would not match.
#include "ninfer/ops/moe.h"

#include "ops/op_tester.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <memory>
#include <random>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

// A model-shaped table is 256 or 512 experts, i.e. a whole number of the launcher's 256-thread
// blocks. 257 keeps a partial last block, so the grid tail is exercised on the batch's 771 rows.
constexpr int kExperts = 257;
constexpr int kRuns    = 3; // gate, up, down
constexpr std::uint8_t kSentinel = 0xa5;

struct RunFixture {
    std::vector<std::uint32_t> placements;
    std::uint64_t pool_slot_bytes = 0;
    std::uint64_t pool_bias_bytes = 0;
    std::uint64_t host_slot_bytes = 0;
    std::vector<std::uint64_t> host_table; // empty: the tier publishes no table
};

// Every expert is absent, host-tier or pool; one of each marker is pinned at a fixed index so a
// fixture edit cannot quietly drop a branch from the sample.
std::vector<std::uint32_t> make_placements(unsigned seed) {
    std::vector<std::uint32_t> placements(kExperts);
    std::mt19937 gen(seed);
    std::uniform_int_distribution<std::uint32_t> pick(0, 4095);
    for (int expert = 0; expert < kExperts; ++expert) {
        switch (pick(gen) % 3) {
            case 0: placements[expert] = ops::kExpertPlacementAbsent; break;
            case 1: placements[expert] = ops::kExpertPlacementHost | (pick(gen) % 37u); break;
            default: placements[expert] = pick(gen) % 53u; break;
        }
    }
    placements[0] = ops::kExpertPlacementAbsent;
    placements[1] = ops::kExpertPlacementHost | 5u;
    placements[2] = 7u;
    return placements;
}

std::vector<RunFixture> make_fixture() {
    std::vector<RunFixture> runs(kRuns);
    for (int run = 0; run < kRuns; ++run) {
        runs[run].placements      = make_placements(20261207u + static_cast<unsigned>(run));
        runs[run].pool_slot_bytes = 4096u + static_cast<std::uint64_t>(run) * 512u;
        runs[run].pool_bias_bytes = static_cast<std::uint64_t>(run) * 64u;
    }
    runs[0].host_slot_bytes = 0;    // gate: pool only
    runs[1].host_slot_bytes = 8192; // up: the pinned tier's own slot -> byte table
    runs[1].host_table.resize(64);
    for (std::size_t slot = 0; slot < runs[1].host_table.size(); ++slot) {
        runs[1].host_table[slot] = 0x10000u + static_cast<std::uint64_t>(slot) * 97u;
    }
    runs[2].host_slot_bytes = 8704; // down: no table, so the stride fallback carries the host leg
    return runs;
}

struct Tables {
    std::vector<std::uint64_t> pool_offsets;
    std::vector<std::int32_t> pool_mask;
    std::vector<std::uint64_t> host_offsets;
    std::vector<std::int32_t> host_flags;
};

// The rule as a host scan, straight from the documented contract - not a copy of the kernel's code.
Tables oracle(const RunFixture& run) {
    Tables tables;
    tables.pool_offsets.assign(kExperts, 0);
    tables.pool_mask.assign(kExperts, 0);
    tables.host_offsets.assign(kExperts, 0);
    tables.host_flags.assign(kExperts, 0);
    for (int expert = 0; expert < kExperts; ++expert) {
        const std::uint32_t placement = run.placements[static_cast<std::size_t>(expert)];
        const bool absent = placement == ops::kExpertPlacementAbsent;
        const bool host   = !absent && (placement & ops::kExpertPlacementHost) != 0;
        const std::uint32_t slot = placement & ~ops::kExpertPlacementHost;
        tables.pool_mask[expert]  = absent ? 0 : 1;
        tables.host_flags[expert] = host ? 1 : 0;
        tables.pool_offsets[expert] =
            (!absent && !host)
                ? static_cast<std::uint64_t>(slot) * run.pool_slot_bytes + run.pool_bias_bytes
                : 0;
        tables.host_offsets[expert] =
            !host ? 0
                  : (run.host_table.empty()
                         ? static_cast<std::uint64_t>(slot) * run.host_slot_bytes
                         : run.host_table[slot]);
    }
    return tables;
}

bool covers_every_branch(const std::vector<std::uint32_t>& placements) {
    int absent = 0, host = 0, pool = 0;
    for (const auto placement : placements) {
        if (placement == ops::kExpertPlacementAbsent) {
            ++absent;
        } else if ((placement & ops::kExpertPlacementHost) != 0) {
            ++host;
        } else {
            ++pool;
        }
    }
    return absent != 0 && host != 0 && pool != 0;
}

bool all_sentinel(const void* device, std::size_t bytes, std::uint8_t sentinel = kSentinel) {
    const auto got = from_device<std::uint8_t>(device, bytes);
    for (const auto value : got) {
        if (value != sentinel) { return false; }
    }
    return true;
}

// The three runs' Device state: placements in, all four tables out. Run 0 has no host leg, run 1
// publishes its tier table, run 2 relies on the stride fallback; null destinations are covered too.
struct DeviceFixture {
    std::array<DeviceBuffer, kRuns> placements;
    std::array<DeviceBuffer, kRuns> host_tables;
    std::array<DeviceBuffer, kRuns> pool_offsets;
    std::array<DeviceBuffer, kRuns> pool_mask;
    std::array<DeviceBuffer, kRuns> host_offsets;
    std::array<DeviceBuffer, kRuns> host_flags;

    void reset(std::uint8_t fill_byte = kSentinel) {
        for (int run = 0; run < kRuns; ++run) {
            pool_offsets[run].fill(fill_byte);
            pool_mask[run].fill(fill_byte);
            host_offsets[run].fill(fill_byte);
            host_flags[run].fill(fill_byte);
        }
    }
};

void upload(const std::vector<RunFixture>& fixtures, DeviceFixture& device) {
    for (int run = 0; run < kRuns; ++run) {
        const auto& fixture = fixtures[static_cast<std::size_t>(run)];
        device.placements[run] = to_device(fixture.placements);
        if (!fixture.host_table.empty()) {
            device.host_tables[run] = to_device(fixture.host_table);
        }
        device.pool_offsets[run] = DeviceBuffer(kExperts * sizeof(std::uint64_t));
        device.pool_mask[run]    = DeviceBuffer(kExperts * sizeof(std::int32_t));
        device.host_offsets[run] = DeviceBuffer(kExperts * sizeof(std::uint64_t));
        device.host_flags[run]   = DeviceBuffer(kExperts * sizeof(std::int32_t));
    }
    device.reset();
}

// Run 0: pool tables only. Run 1: all four. Run 2: host offsets but no host flags. A null destination
// is documented as "not written", and each null one is a sentinel-filled buffer here.
std::array<ops::ExpertPlacementRun, kRuns> run_args(const std::vector<RunFixture>& fixtures,
                                                    DeviceFixture& device) {
    std::array<ops::ExpertPlacementRun, kRuns> args{};
    for (int run = 0; run < kRuns; ++run) {
        const auto& fixture = fixtures[static_cast<std::size_t>(run)];
        auto& arg = args[static_cast<std::size_t>(run)];
        arg.placements   = static_cast<const std::uint32_t*>(device.placements[run].p);
        arg.pool_slot_bytes = fixture.pool_slot_bytes;
        arg.pool_bias_bytes = fixture.pool_bias_bytes;
        arg.host_slot_bytes = fixture.host_slot_bytes;
        arg.host_slot_offsets = fixture.host_table.empty()
                                    ? nullptr
                                    : static_cast<const std::uint64_t*>(device.host_tables[run].p);
        arg.pool_offsets = static_cast<std::uint64_t*>(device.pool_offsets[run].p);
        arg.pool_mask    = static_cast<std::int32_t*>(device.pool_mask[run].p);
        if (run != 0) {
            arg.host_offsets = static_cast<std::uint64_t*>(device.host_offsets[run].p);
        }
        if (run == 1) {
            arg.host_flags = static_cast<std::int32_t*>(device.host_flags[run].p);
        }
    }
    return args;
}

int compare_against_oracle(const std::vector<RunFixture>& fixtures, DeviceFixture& device) {
    int failures = 0;
    for (int run = 0; run < kRuns; ++run) {
        const auto expected = oracle(fixtures[static_cast<std::size_t>(run)]);
        const std::string prefix = "run " + std::to_string(run) + " ";
        failures += verify_exact((prefix + "pool offsets").c_str(),
                                 from_device<std::uint64_t>(device.pool_offsets[run], kExperts),
                                 expected.pool_offsets);
        failures += verify_exact((prefix + "pool mask").c_str(),
                                 from_device<std::int32_t>(device.pool_mask[run], kExperts),
                                 expected.pool_mask);
        if (run != 0) {
            failures += verify_exact((prefix + "host offsets").c_str(),
                                     from_device<std::uint64_t>(device.host_offsets[run], kExperts),
                                     expected.host_offsets);
        }
        if (run == 1) {
            failures += verify_exact((prefix + "host flags").c_str(),
                                     from_device<std::int32_t>(device.host_flags[run], kExperts),
                                     expected.host_flags);
        }
    }
    // The destinations that were not passed must be exactly as they were left.
    failures += verify_exact("run 0 host offsets untouched",
                             std::vector<std::int32_t>{
                                 all_sentinel(device.host_offsets[0].p, device.host_offsets[0].bytes)
                                     ? 1
                                     : 0},
                             std::vector<std::int32_t>{1});
    failures += verify_exact(
        "run 0 host flags untouched",
        std::vector<std::int32_t>{all_sentinel(device.host_flags[0].p, device.host_flags[0].bytes)
                                      ? 1
                                      : 0},
        std::vector<std::int32_t>{1});
    failures += verify_exact(
        "run 2 host flags untouched",
        std::vector<std::int32_t>{all_sentinel(device.host_flags[2].p, device.host_flags[2].bytes)
                                      ? 1
                                      : 0},
        std::vector<std::int32_t>{1});
    return failures;
}

// One batched launch for the three runs, against the host oracle.
int batch_against_oracle(cudaStream_t stream) {
    const auto fixtures = make_fixture();
    for (const auto& fixture : fixtures) {
        if (!covers_every_branch(fixture.placements)) {
            std::cerr << "fixture does not exercise every placement branch\n";
            return 1;
        }
    }
    DeviceFixture device;
    upload(fixtures, device);
    auto args = run_args(fixtures, device);
    ops::moe_expand_expert_placements_batch(args.data(), kRuns, kExperts, stream);
    cuda_check_last_launch("moe_expand_expert_placements_batch");
    cuda_synchronize(stream);
    return compare_against_oracle(fixtures, device);
}

// The single-run entry point on the same rows: its tables must agree with the batch bit for bit.
int batch_matches_single_run(cudaStream_t stream) {
    const auto fixtures = make_fixture();
    DeviceFixture device;
    upload(fixtures, device);
    auto args = run_args(fixtures, device);
    ops::moe_expand_expert_placements_batch(args.data(), kRuns, kExperts, stream);
    cuda_check_last_launch("moe_expand_expert_placements_batch");
    cuda_synchronize(stream);
    std::array<std::vector<std::uint64_t>, kRuns> batch_pool_offsets;
    std::array<std::vector<std::int32_t>, kRuns> batch_pool_mask;
    std::array<std::vector<std::uint64_t>, kRuns> batch_host_offsets;
    std::array<std::vector<std::int32_t>, kRuns> batch_host_flags;
    for (int run = 0; run < kRuns; ++run) {
        batch_pool_offsets[run] = from_device<std::uint64_t>(device.pool_offsets[run], kExperts);
        batch_pool_mask[run]    = from_device<std::int32_t>(device.pool_mask[run], kExperts);
        batch_host_offsets[run] = from_device<std::uint64_t>(device.host_offsets[run], kExperts);
        batch_host_flags[run]   = from_device<std::int32_t>(device.host_flags[run], kExperts);
    }
    device.reset();
    auto single = run_args(fixtures, device);
    for (int run = 0; run < kRuns; ++run) {
        const auto& arg = single[static_cast<std::size_t>(run)];
        ops::moe_expand_expert_placements(
            arg.placements, kExperts, arg.pool_slot_bytes, arg.pool_bias_bytes,
            arg.host_slot_bytes, arg.host_slot_offsets, arg.pool_offsets, arg.pool_mask,
            arg.host_offsets, arg.host_flags, stream);
        cuda_check_last_launch("moe_expand_expert_placements");
    }
    cuda_synchronize(stream);
    int failures = 0;
    for (int run = 0; run < kRuns; ++run) {
        const std::string prefix = "batch vs single run " + std::to_string(run) + " ";
        failures += verify_exact((prefix + "pool offsets").c_str(),
                                 from_device<std::uint64_t>(device.pool_offsets[run], kExperts),
                                 batch_pool_offsets[run]);
        failures += verify_exact((prefix + "pool mask").c_str(),
                                 from_device<std::int32_t>(device.pool_mask[run], kExperts),
                                 batch_pool_mask[run]);
        if (run != 0) {
            failures += verify_exact((prefix + "host offsets").c_str(),
                                     from_device<std::uint64_t>(device.host_offsets[run], kExperts),
                                     batch_host_offsets[run]);
        }
        if (run == 1) {
            failures += verify_exact((prefix + "host flags").c_str(),
                                     from_device<std::int32_t>(device.host_flags[run], kExperts),
                                     batch_host_flags[run]);
        }
    }
    return failures;
}

// Empty shapes must not launch or write; a run count above the cap keeps the first three runs.
int degenerate_shapes(cudaStream_t stream) {
    const auto fixtures = make_fixture();
    DeviceFixture device;
    upload(fixtures, device);
    auto args = run_args(fixtures, device);
    int failures = 0;

    ops::moe_expand_expert_placements_batch(args.data(), 0, kExperts, stream);
    cuda_check_last_launch("moe_expand_expert_placements_batch runs=0");
    cuda_synchronize(stream);
    failures += verify_exact("runs=0 leaves the pool table alone",
                             std::vector<std::int32_t>{all_sentinel(device.pool_offsets[0].p,
                                                                    device.pool_offsets[0].bytes)
                                                           ? 1
                                                           : 0},
                             std::vector<std::int32_t>{1});

    device.reset();
    ops::moe_expand_expert_placements_batch(args.data(), kRuns, 0, stream);
    cuda_check_last_launch("moe_expand_expert_placements_batch count=0");
    cuda_synchronize(stream);
    failures += verify_exact("count=0 leaves the pool table alone",
                             std::vector<std::int32_t>{all_sentinel(device.pool_offsets[0].p,
                                                                    device.pool_offsets[0].bytes)
                                                           ? 1
                                                           : 0},
                             std::vector<std::int32_t>{1});

    // More runs than the batch can hold: the first kRuns are derived, the rest are not touched.
    std::array<ops::ExpertPlacementRun, 5> five{};
    for (int run = 0; run < kRuns; ++run) { five[static_cast<std::size_t>(run)] = args[run]; }
    DeviceBuffer extra_offsets(kExperts * sizeof(std::uint64_t));
    DeviceBuffer extra_mask(kExperts * sizeof(std::int32_t));
    extra_offsets.fill(kSentinel);
    extra_mask.fill(kSentinel);
    five[3].placements   = args[0].placements;
    five[3].pool_offsets = static_cast<std::uint64_t*>(extra_offsets.p);
    five[3].pool_mask    = static_cast<std::int32_t*>(extra_mask.p);
    five[4] = five[3];
    device.reset();
    ops::moe_expand_expert_placements_batch(five.data(), 5, kExperts, stream);
    cuda_check_last_launch("moe_expand_expert_placements_batch runs=5");
    cuda_synchronize(stream);
    failures += verify_exact("run 3 above the cap was not written",
                             std::vector<std::int32_t>{all_sentinel(extra_offsets.p,
                                                                    extra_offsets.bytes)
                                                           ? 1
                                                           : 0},
                             std::vector<std::int32_t>{1});
    failures += verify_exact("run 4 above the cap was not written",
                             std::vector<std::int32_t>{all_sentinel(extra_mask.p, extra_mask.bytes)
                                                           ? 1
                                                           : 0},
                             std::vector<std::int32_t>{1});
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    cudaStream_t stream = nullptr;
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreate");

    int failures = 0;
    failures += batch_against_oracle(stream);
    failures += batch_matches_single_run(stream);
    failures += degenerate_shapes(stream);

    cuda_check(cudaStreamDestroy(stream), "cudaStreamDestroy");
    std::cout << (failures == 0 ? "OK" : "FAIL") << " batched placement expansion contract\n";
    return failures == 0 ? 0 : 1;
}
