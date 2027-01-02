// Model-derived default expert-pool budget (runtime/engine/expert_budget_default.h).
//
// Pure arithmetic over the two released Qwen4 routed-expert shapes, using the actual artifact
// byte counts measured on 2027-01-02:
//   * Qwen4-35B q4native: 40 layers x 256 experts, q4/q5 banks, 18,454,937,600 B (17600 MiB),
//     largest per-expert slot 688128 B -> one bank window 168 MiB;
//   * Qwen3.8-Flash-Next: 48 layers x 512 experts, IQ3_XXS/IQ2 banks, 42,912,972,800 B
//     (40925 MiB), largest per-expert slot 921600 B -> one bank window 450 MiB.
// No device, artifact file or clock is needed.

#include "runtime/engine/expert_budget_default.h"

#include <cstdint>
#include <cstdio>

namespace {

using namespace ninfer::runtime;

constexpr std::uint64_t kMib = 1024ULL * 1024ULL;
constexpr std::uint64_t kGib = 1024ULL * kMib;

int failures = 0;

void check(bool condition, const char* what) {
    if (condition) { return; }
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++failures;
}

void check_eq(std::uint64_t actual, std::uint64_t expected, const char* what) {
    if (actual == expected) { return; }
    std::fprintf(stderr, "FAIL: %s = %llu, want %llu\n", what,
                 static_cast<unsigned long long>(actual),
                 static_cast<unsigned long long>(expected));
    ++failures;
}

} // namespace

int main() {
    constexpr std::uint64_t kDevice = 24576ULL * kMib;
    constexpr std::uint64_t kHeadroom = 1024ULL * kMib;
    constexpr std::uint64_t kSteadyBand = 1300ULL * kMib;

    // Qwen4-35B q4native: the whole routed byte set fits beside the standards.
    const RoutedExpertBudgetFacts q4native{
        .expert_bytes      = 18454937600ULL,
        .slot_bytes        = 688128ULL,
        .experts_per_bank  = 256,
        .banks             = 120,
    };
    check_eq(expert_budget_window_bytes(q4native), 168ULL * kMib,
             "q4native bank window is 168 MiB");
    check(routed_experts_fit_device(q4native, kDevice, kHeadroom, kSteadyBand),
          "q4native routed set fits a 24 GiB device beside headroom and steady band");
    {
        const auto budget = all_experts_budget_bytes(q4native, kDevice, kHeadroom, kSteadyBand);
        check_eq(budget, 18432ULL * kMib,
                 "q4native budget is routed bytes rounded up to 18 GiB");
        check(budget <= 19000ULL * kMib, "q4native derived budget does not exceed the 19000 MiB baseline");
        check(budget >= q4native.expert_bytes, "q4native budget covers all routed bytes");
        check(budget < 20160ULL * kMib, "q4native budget does not inflate to the full slot-priced set");
    }
    // A smaller device caps the ask at what is left after headroom and the steady band.
    {
        constexpr std::uint64_t kSmaller = 22000ULL * kMib;
        check(routed_experts_fit_device(q4native, kSmaller, kHeadroom, kSteadyBand),
              "q4native still classifies as resident at 22000 MiB");
        check_eq(all_experts_budget_bytes(q4native, kSmaller, kHeadroom, kSteadyBand),
                 18432ULL * kMib, "q4native budget stays at the rounded expert size when the cap is higher");
    }

    // Qwen3.8-Flash-Next: routed bytes are larger than the device, so the ask is device-fit minus
    // the runtime margin (2 x 450 MiB = 900 MiB), not the absolute device-fit clamp.
    const RoutedExpertBudgetFacts flash{
        .expert_bytes      = 42912972800ULL,
        .slot_bytes        = 921600ULL,
        .experts_per_bank  = 512,
        .banks             = 144,
    };
    check_eq(expert_budget_window_bytes(flash), 450ULL * kMib,
             "Flash-Next bank window is 450 MiB");
    check(!routed_experts_fit_device(flash, kDevice, kHeadroom, kSteadyBand),
          "Flash-Next routed set does not fit a 24 GiB device");
    {
        // free after weights 19924 MiB, KV 3600 MiB, headroom 1024 MiB -> device-fit pool 15300 MiB.
        constexpr std::uint64_t kFree = 19924ULL * kMib;
        constexpr std::uint64_t kKv   = 3600ULL * kMib;
        constexpr std::uint64_t kFit  = kFree - kKv - kHeadroom;
        check_eq(kFit, 15300ULL * kMib, "fixture device-fit pool is 15300 MiB");
        const auto budget =
            runtime_capped_expert_budget_bytes(flash, kFree, kKv, kHeadroom);
        check_eq(budget, 14400ULL * kMib,
                 "Flash-Next budget is the 15300 MiB fit pool minus two 450 MiB windows");
        check_eq(budget, kFit - 2ULL * expert_budget_window_bytes(flash),
                 "Flash-Next margin is exactly two expert windows");
        check(budget < kFit, "Flash-Next default leaves the absolute fit cap below it");
    }
    // Tiny free counts stay non-negative and usable rather than underflowing the subtraction.
    {
        constexpr std::uint64_t kFree = 1800ULL * kMib;
        const auto budget = runtime_capped_expert_budget_bytes(flash, kFree, 0, 1024ULL * kMib);
        check_eq(budget, (1800ULL - 1024ULL) * kMib,
                 "below the margin the runtime ask returns the raw fit pool");
        check_eq(runtime_capped_expert_budget_bytes(flash, 4096ULL * kMib, 0,
                                                    1024ULL * kMib),
                 (4096ULL - 1024ULL - 900ULL) * kMib,
                 "a fit pool above the margin subtracts exactly 900 MiB");
        check_eq(runtime_capped_expert_budget_bytes(flash, 512ULL * kMib, 4096ULL * kMib,
                                                    1024ULL * kMib),
                 0, "free below KV + headroom yields zero rather than underflow");
        check_eq(runtime_capped_expert_budget_bytes(flash, 4096ULL * kMib,
                                                    4096ULL * kMib, 0),
                 0, "free equal to KV yields zero");
    }
    // The classification boundary includes one full expert window and rejects one byte less.
    {
        RoutedExpertBudgetFacts edge{
            .expert_bytes      = 17600ULL * kMib,
            .slot_bytes        = 688128ULL,
            .experts_per_bank  = 256,
            .banks             = 120,
        };
        const auto exact = edge.expert_bytes + kHeadroom + kSteadyBand +
                           expert_budget_window_bytes(edge);
        check(routed_experts_fit_device(edge, exact, kHeadroom, kSteadyBand),
              "exact byte fit is resident");
        check(!routed_experts_fit_device(edge, exact - 1, kHeadroom, kSteadyBand),
              "one byte short is not resident");
        check(!routed_experts_fit_device(edge, 0, kHeadroom, kSteadyBand),
              "zero device is not resident");
        RoutedExpertBudgetFacts empty{};
        check_eq(expert_budget_window_bytes(empty), 0, "empty facts have no window");
        check(!routed_experts_fit_device(empty, kDevice, kHeadroom, kSteadyBand),
              "empty facts never classify as resident");
        check_eq(all_experts_budget_bytes(empty, kDevice, kHeadroom, kSteadyBand), 0,
                 "empty facts publish no budget");
    }
    // Routed bytes round up to the next GiB, not down and not to a whole number of layers.
    {
        RoutedExpertBudgetFacts one_gib_plus{
            .expert_bytes      = kGib + 1,
            .slot_bytes        = 1,
            .experts_per_bank  = 1,
            .banks             = 1,
        };
        check_eq(all_experts_budget_bytes(one_gib_plus, 64ULL * kGib, 0, 0), 2ULL * kGib,
                 "one byte over a GiB rounds up to two GiB");
        RoutedExpertBudgetFacts exact_gib{
            .expert_bytes      = kGib,
            .slot_bytes        = 1,
            .experts_per_bank  = 1,
            .banks             = 1,
        };
        check_eq(all_experts_budget_bytes(exact_gib, 64ULL * kGib, 0, 0), kGib,
                 "an exact GiB does not round up");
    }

    if (failures == 0) {
        std::printf("expert budget default: ok\n");
        return 0;
    }
    std::fprintf(stderr, "expert budget default: %d failure(s)\n", failures);
    return 1;
}
