// task-77: host test pinning the prefill host staging arena retry/backoff and
// capacity/slack decisions behind the idle-budget-denied prefill regression.
//
// Live scene: the warmup arena was 200 MiB; after 8h idle a WDDM static-seat replan raised
// the per-layer worst case to 208 MiB. The old ensure() freed the 200 MiB arena first, then
// failed the free check (771 MiB < 208 + 978) and set arena.refused=true forever -> every
// later prefill ran on the host alias (2.3k instead of 3.68k tok/s). The policy tested here:
//   * 32 MiB slack sizes the startup arena to 232 MiB, so 208 MiB no longer forces a grow;
//   * a free-VRAM denial retries after a cooldown and logs at most once per cooldown;
//   * a replacement is budget-admitted against other arenas only;
//   * a free check that fails preserves the existing arena (decision is taken before any free).
#include "models/common/text_arch/execution/prefill_staging_policy.h"

#include <cstdint>
#include <cstdio>

namespace {

int failures = 0;

void expect(bool condition, const char* message) {
    if (condition) { return; }
    ++failures;
    std::fprintf(stderr, "FAIL: %s\n", message);
}

constexpr std::size_t MiB = std::size_t{1} << 20;

using namespace ninfer::prefill_staging;

} // namespace

int main() {
    // --- retry/backoff ---------------------------------------------------------------
    expect(retry_ready(1000, 0), "no cooldown armed => ready");
    const std::uint64_t retry_at = next_retry_at(1000, kDefaultRetryMs);
    expect(retry_at == 4000, "default retry delay is 3000 ms");
    expect(!retry_ready(1000, retry_at), "retry not ready immediately after denial");
    expect(!retry_ready(3999, retry_at), "retry not ready before cooldown expires");
    expect(retry_ready(4000, retry_at), "retry ready at cooldown boundary");
    expect(retry_ready(5000, retry_at), "retry stays ready after cooldown");

    // --- denied log throttling --------------------------------------------------------
    expect(denied_log_due(1000, 0, kDefaultRetryMs), "first denial logs");
    expect(!denied_log_due(1500, 1000, kDefaultRetryMs), "same denial state does not log spam");
    expect(!denied_log_due(3999, 1000, kDefaultRetryMs), "log suppressed within interval");
    expect(denied_log_due(4000, 1000, kDefaultRetryMs), "log allowed after interval");

    // --- capacity/slack sizing --------------------------------------------------------
    // Startup need 200 MiB + 32 MiB slack = 232 MiB -> later worst case 208 MiB fits.
    const std::size_t slack32 = slack_bytes(200 * MiB, kDefaultSlackMiB, 0);
    expect(slack32 == 32 * MiB, "default slack is 32 MiB");
    const std::size_t startup_cap = arena_capacity(200 * MiB, slack32, 384 * MiB);
    expect(startup_cap == 232 * MiB, "startup 200 MiB need is sized to 232 MiB");
    expect(startup_cap >= 208 * MiB, "slack-sized startup arena absorbs the 208 MiB worst case");

    expect(arena_capacity(208 * MiB, slack32, 384 * MiB) == 240 * MiB,
           "208 MiB need with 32 MiB slack sizes to 240 MiB");
    expect(arena_capacity(200 * MiB, 0, 384 * MiB) == 200 * MiB,
           "slack 0 reproduces the legacy exact 200 MiB sizing for A/B");
    expect(arena_capacity(200 * MiB + 1, 0, 0) == 208 * MiB,
           "unbounded budget still rounds up to the 8 MiB step");
    expect(arena_capacity(370 * MiB, slack32, 384 * MiB) == 384 * MiB,
           "slack is clamped to the 384 MiB process budget");
    expect(arena_capacity(390 * MiB, slack32, 384 * MiB) == 0,
           "need above the process budget signals sticky refusal (0)");
    expect(arena_capacity(0, slack32, 384 * MiB) == 0, "zero need returns 0");

    // Percent slack is mutually exclusive with the fixed MiB floor (max wins).
    expect(slack_bytes(200 * MiB, 0, 12) == 24 * MiB, "12% of 200 MiB is 24 MiB");
    expect(slack_bytes(200 * MiB, 32, 12) == 32 * MiB, "fixed 32 MiB floor wins over 12%");
    expect(slack_bytes(400 * MiB, 0, 12) == 48 * MiB, "12% of 400 MiB is 48 MiB");

    // --- process budget replacement check --------------------------------------------
    // One arena being replaced: 200/232 -> 272 (current reservation is subtracted).
    expect(budget_allows_replacement(232 * MiB, 232 * MiB, 272 * MiB, 384 * MiB),
           "growing the only arena 232 -> 272 is within the 384 budget");
    expect(budget_allows_replacement(232 * MiB, 232 * MiB, 400 * MiB, 384 * MiB) == false,
           "new capacity above budget is refused");
    expect(budget_allows_replacement(0, 0, 232 * MiB, 384 * MiB),
           "first allocation 232 MiB fits the 384 budget");
    expect(budget_allows_replacement(300 * MiB, 232 * MiB, 272 * MiB, 384 * MiB),
           "other arenas 68 MiB + new 272 MiB fit 384 MiB");
    expect(budget_allows_replacement(400 * MiB, 232 * MiB, 200 * MiB, 384 * MiB),
           "other arenas 168 MiB + new 200 MiB fit 384 MiB (368)");
    expect(budget_allows_replacement(400 * MiB, 232 * MiB, 232 * MiB, 384 * MiB) == false,
           "other arenas 168 MiB + new 232 MiB exceed 384 MiB (400)");
    expect(budget_allows_replacement(232 * MiB, 232 * MiB, 800 * MiB, 0),
           "budget 0 is unbounded");

    // --- free-VRAM admission (reserve default 978 MiB) --------------------------------
    const std::size_t reserve = 978 * MiB;
    expect(free_allows(771 * MiB, 232 * MiB, reserve) == false,
           "live denial point: 771 < 232 + 978 -> deny, keep old arena");
    expect(free_allows(1004 * MiB, 232 * MiB, reserve) == false,
           "armC denial point: 1004 < 232 + 978 -> deny");
    expect(free_allows(1210 * MiB, 232 * MiB, reserve), "232 + 978 boundary is admitted");
    expect(free_allows(1877 * MiB, 232 * MiB, reserve),
           "armA post-growth free 1877 MiB admits the arena");
    expect(free_allows(1178 * MiB, 200 * MiB, reserve), "legacy 200 + 978 boundary is admitted");
    expect(free_allows(1177 * MiB, 200 * MiB, reserve) == false,
           "legacy 200 + 978 one MiB short is denied");

    if (failures != 0) {
        std::fprintf(stderr, "prefill_staging_policy: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("prefill_staging_policy: ALL PASS\n");
    return 0;
}
