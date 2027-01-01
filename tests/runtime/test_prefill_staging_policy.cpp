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
#include "models/common/text_arch/execution/moe_split_policy.h"
#include "core/controller_mode.h"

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

    // --- task-83: state-profile QSA growth headroom guard -----------------------------
    // Keep = reserve + granted arena (not the process budget cap) + workspace margin.
    expect(prefill_keep_mib(978, 232, 384, 320) == 1530,
           "granted 232 MiB arena: keep = 978 + 232 + 320 = 1530 MiB");
    expect(prefill_keep_mib(978, 0, 384, 320) == 1682,
           "before staging observation the budget-cap fallback keeps 1682 MiB");
    expect(prefill_keep_mib(978, 200, 384, 320) == 1498,
           "slack 0 arena 200 MiB gives keep 1498 MiB");
    expect(prefill_keep_mib(978, 0, 0, 320) == 1682,
           "unbounded budget with no observation falls back to the 384 MiB cap");
    expect(prefill_keep_mib(978, 300, 256, 320) == 1554,
           "observed arena is clamped to the process budget cap");

    // Live v1.4.3 evidence: current 16384 -> 32768, unit 21760 B (2176 B * 10 layers).
    // 1682-era guard: need = 340 + 34 + 1682 = 2056 MiB = 2155872256 B (matches the refusal log).
    expect(qsa_growth_need_device_bytes(16384, 32768, 21760, 10, 1682) == 2155872256ULL,
           "1682-era live need = 2056 MiB matches the v1.4.3 refusal log");
    // Refined guard with the granted 232 MiB arena: need = 340 + 34 + 1530 = 1904 MiB.
    const std::uint64_t live_need = qsa_growth_need_device_bytes(16384, 32768, 21760, 10, 1530);
    expect(live_need == 1996488704ULL, "live 16384->32768 need = 1904 MiB (1996488704 B)");
    expect(live_need > 1509ULL * MiB,
           "live max refused free 1509.6 MiB is still below 1904 MiB (defers)");
    expect(live_need > 1436ULL * MiB, "live free 1436.2 MiB still defers");

    // armA (state=2, startup 4096/32768): 595 MiB slot delta + 8.5 MiB old layer + keep.
    const std::uint64_t armA_old = qsa_growth_need_device_bytes(4096, 32768, 21760, 10, 1682);
    expect(armA_old == 2396520448ULL, "1682-era armA need = 2285.5 MiB");
    expect(armA_old > 2170ULL * MiB,
           "1682-era guard blocks armA growth at free 2170.6 MiB (gap found in task-83)");
    const std::uint64_t armA_new = qsa_growth_need_device_bytes(4096, 32768, 21760, 10, 1530);
    expect(armA_new == 2237136896ULL, "refined armA need = 2133.5 MiB");
    expect(armA_new <= 2170ULL * MiB, "refined guard allows armA growth at free 2170.6 MiB");
    // Window-only target (no slot delta) needs no device headroom.
    expect(qsa_growth_need_device_bytes(32768, 32768, 21760, 10, 1530) == 0,
           "same-slots grow needs zero device bytes");

    // --- task-83: headroom-refusal retry backoff (reuses the state-profile ladder) ---
    expect(ninfer::qsa_state_profile_retry_delay_ms(1) == 5000, "refusal 1 -> 5 s");
    expect(ninfer::qsa_state_profile_retry_delay_ms(2) == 10000, "refusal 2 -> 10 s");
    expect(ninfer::qsa_state_profile_retry_delay_ms(3) == 20000, "refusal 3 -> 20 s");
    expect(ninfer::qsa_state_profile_retry_delay_ms(4) == 40000, "refusal 4 -> 40 s");
    expect(ninfer::qsa_state_profile_retry_delay_ms(5) == 60000, "refusal 5 -> 60 s");
    expect(ninfer::qsa_state_profile_retry_delay_ms(6) == 60000, "refusal 6 stays capped at 60 s");
    expect(ninfer::qsa_state_profile_retry_delay_ms(100) == 60000, "large count capped at 60 s");

    // --- task-84: staging-guard A/B modes (NINFER_STATE_PROFILE_QSA_STAGING_GUARD) ---
    using Guard = StateProfileStagingGuard;
    expect(parse_state_profile_staging_guard(nullptr) == kDefaultStateProfileStagingGuard,
           "unset guard follows the default constant");
    expect(parse_state_profile_staging_guard("auto") == kDefaultStateProfileStagingGuard,
           "auto guard follows the default constant");
    expect(parse_state_profile_staging_guard("") == kDefaultStateProfileStagingGuard,
           "empty guard follows the default constant");
    expect(parse_state_profile_staging_guard("1") == Guard::Full, "1 = full guard");
    expect(parse_state_profile_staging_guard("on") == Guard::Full, "on = full guard");
    expect(parse_state_profile_staging_guard("full") == Guard::Full, "full = full guard");
    expect(parse_state_profile_staging_guard("0") == Guard::Off, "0 = guard off (option a)");
    expect(parse_state_profile_staging_guard("off") == Guard::Off, "off = guard off (option a)");
    expect(parse_state_profile_staging_guard("granted") == Guard::ArenaCovered,
           "granted = arena-covered guard (option b)");
    expect(parse_state_profile_staging_guard("arena") == Guard::ArenaCovered,
           "arena alias = option b");
    expect(parse_state_profile_staging_guard("b") == Guard::ArenaCovered, "b = option b");
    expect(parse_state_profile_staging_guard("2") == Guard::ArenaCovered, "2 = option b");
    expect(parse_state_profile_staging_guard("bogus") == kDefaultStateProfileStagingGuard,
           "unknown guard falls back to the default");

    expect(state_profile_staging_arena_covers(232, 208, false), "232 MiB arena covers 208 MiB need");
    expect(state_profile_staging_arena_covers(216, 208, false), "216 MiB arena covers 208 MiB need");
    expect(!state_profile_staging_arena_covers(200, 208, false),
           "legacy 200 MiB arena does not cover 208 MiB need");
    expect(!state_profile_staging_arena_covers(0, 208, false), "ungranted arena does not cover");
    expect(!state_profile_staging_arena_covers(232, 300, false),
           "cover override 300 MiB is not met by the 232 MiB arena");
    expect(state_profile_staging_arena_covers(200, 0, false),
           "cover 0 means any granted arena covers");
    expect(!state_profile_staging_arena_covers(232, 0, true),
           "sticky refused staging never counts as covered");

    expect(state_profile_staging_keep_applies(Guard::Full, true), "full guard applies (covered)");
    expect(state_profile_staging_keep_applies(Guard::Full, false),
           "full guard applies (uncovered)");
    expect(!state_profile_staging_keep_applies(Guard::Off, true), "off never applies (covered)");
    expect(!state_profile_staging_keep_applies(Guard::Off, false), "off never applies (uncovered)");
    expect(!state_profile_staging_keep_applies(Guard::ArenaCovered, true),
           "option b: covered arena => no staging keep");
    expect(state_profile_staging_keep_applies(Guard::ArenaCovered, false),
           "option b: uncovered arena => full staging keep");

    // Relaxed grow (guard off / option-b covered): keep_mib = wddm_low(850)+margin(100) = 950.
    // Live 16384->32768 then needs delta 340 + old layer 34 + 950 = 1324 MiB (1388314624 B).
    expect(qsa_growth_need_device_bytes(16384, 32768, 21760, 10, 950) == 1388314624ULL,
           "relaxed live grow need = 1324 MiB (1388314624 B)");
    expect(1388314624ULL < 1373ULL * MiB,
           "relaxed need 1324 MiB is below the live free range 1373-1600 MiB");

    // --- task-93: MoE resident static-partition admission (round-12 null-stream regression) ---
    // Clean-env 35B q4native: experts fully device-resident -> moe.stream == nullptr. The decision
    // must be false without dereferencing the stream (the bug evaluated host_leg_decode first).
    using ninfer::models::text_arch::execution::moe_resident_static_partition;
    expect(!moe_resident_static_partition(false, false, nullptr, false, false, 1024),
           "null stream (q4native all-resident CLI) is never a static partition");
    expect(!moe_resident_static_partition(false, true, nullptr, false, false, 1024),
           "null stream stays false even if host_leg_decode were true");
    expect(!moe_resident_static_partition(false, true, "1", false, false, 1024),
           "null stream stays false even with NINFER_HOST_LEG_PREFILL set");
    // Stream present (E2/precision host-tier, serve, EC pool): original semantics preserved.
    expect(moe_resident_static_partition(true, true, "1", false, false, 1024),
           "host-leg stream + NINFER_HOST_LEG_PREFILL -> static partition");
    expect(moe_resident_static_partition(true, true, "", false, false, 1024),
           "env present but empty still counts as set (getenv != nullptr)");
    expect(moe_resident_static_partition(true, true, nullptr, true, true, 16),
           "host-leg stream + wide verify + verify_host_leg -> static partition");
    expect(!moe_resident_static_partition(true, true, nullptr, true, true, 1),
           "wide verify requires columns > 1");
    expect(!moe_resident_static_partition(true, true, nullptr, false, true, 16),
           "no verification pass -> no verify static partition");
    expect(!moe_resident_static_partition(true, true, nullptr, true, false, 16),
           "verify_host_leg disabled -> no verify static partition");
    expect(!moe_resident_static_partition(true, false, "1", true, true, 16),
           "host_leg_decode false -> no static partition even with env");
    expect(!moe_resident_static_partition(true, false, nullptr, false, false, 1024),
           "non-host-leg stream -> false");

    if (failures != 0) {
        std::fprintf(stderr, "prefill_staging_policy: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("prefill_staging_policy: ALL PASS\n");
    return 0;
}
