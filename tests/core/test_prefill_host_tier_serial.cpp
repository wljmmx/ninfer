// task-42: host checks for the QSA host-tier long-prefill serial fallback.
//
// Pure decision + simulated scheduling passes over the real Scheduler cursor. The scenario is the
// live geometry: max_concurrency=8, host window 32768 blocks x 4 tokens = 131072 tokens (auto mode,
// large geometry), 189k-token prompts, prefill chunk 4096. No device, model or worker is needed.
//
// Verified:
//   * C8 all-long, merge unavailable: exactly one long prefill lane runs at a time; the other
//     seven wait (held) and each finishes in request-id order -> no starvation, no deadlock;
//   * the owner stays the only long lane through its last window-sized tail (sticky), so the
//     next long lane does not start as soon as the owner drops under the window;
//   * decode-ready lanes keep their independent round membership while another lane prefills;
//   * short/medium lanes (remaining <= window) are never in the hold mask, a mixed C8 still runs
//     them while the long owner prefills, and an all-short C8 is never serialised;
//   * merge able to form, a single long lane, the operator opt-out, and a window that covers the
//     remaining prompts all leave the fallback inactive (dynamic, not always-serial);
//   * the scheduler progress owner (capacity handoff liveness turn) is never held.

#include "models/common/text_arch/execution/expert_path_control.h"
#include "runtime/engine/scheduler.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace execution = ninfer::models::text_arch::execution;
using execution::HostTierPrefillLane;
using execution::HostTierPrefillSerialPlan;
using execution::kHostTierPrefillNoLane;

namespace {

int failures = 0;

void check(bool condition, const char* what) {
    if (condition) { return; }
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++failures;
}

HostTierPrefillLane lane(std::uint32_t index, std::uint32_t remaining, std::uint64_t order,
                         bool dispatchable = true) {
    return HostTierPrefillLane{
        .lane = index,
        .remaining = remaining,
        .order = order,
        .prefilling = true,
        .dispatchable = dispatchable,
    };
}

HostTierPrefillSerialPlan decide(std::span<const HostTierPrefillLane> lanes,
                                 std::uint64_t window_tokens, std::uint32_t owner, bool merge,
                                 bool enabled = true) {
    return execution::plan_host_tier_prefill_serial(lanes, window_tokens, owner, merge, enabled);
}

// ---- pure policy ----------------------------------------------------------------------------

void test_window_signal_and_c8_all_long() {
    // The host window is the controller-owned block window x the stream layout's 4 tokens/block.
    check(execution::qsa_host_tier_window_tokens(32768) == 131072,
          "32768-block auto large-geometry window is 131072 tokens");
    check(execution::qsa_host_tier_window_tokens(131072) == 524288,
          "131072-block performance window is 524288 tokens");
    // The live prompt sizes that motivated the fallback: 189k is long, 128295 is not.
    check(189000 > execution::qsa_host_tier_window_tokens(32768), "189k prompt exceeds the window");
    check(128295 <= execution::qsa_host_tier_window_tokens(32768),
          "128295 prompt fits the window and is not long");

    std::array<HostTierPrefillLane, 8> lanes{};
    for (std::uint32_t i = 0; i < lanes.size(); ++i) {
        lanes[i] = lane(i, 189000, i + 1);
    }
    const auto plan = decide(lanes, 131072, kHostTierPrefillNoLane, false);
    check(plan.active, "C8 all-long is serialised when merge cannot form");
    check(plan.owner_lane == 0, "oldest long request owns the first serial turn");
    check(plan.long_lanes == 8, "all eight long lanes are counted");
    check(plan.held_lanes == 7, "seven long lanes are held");
    check(plan.hold_mask == 0xFEU, "hold mask names the seven lanes other than the owner");
    check(plan.window_tokens == 131072, "plan reports the window it was priced against");

    // Age order, not lane index, decides the owner.
    std::array<HostTierPrefillLane, 3> reversed{};
    reversed[0] = lane(5, 189000, 30);
    reversed[1] = lane(2, 189000, 10);
    reversed[2] = lane(7, 189000, 20);
    const auto by_age = decide(reversed, 131072, kHostTierPrefillNoLane, false);
    check(by_age.active && by_age.owner_lane == 2 && by_age.held_lanes == 2 &&
              by_age.hold_mask == ((1U << 5) | (1U << 7)),
          "oldest request id becomes owner, not the lowest lane index");
}

void test_dynamic_conditions_release_the_fallback() {
    std::array<HostTierPrefillLane, 8> lanes{};
    for (std::uint32_t i = 0; i < lanes.size(); ++i) {
        lanes[i] = lane(i, 189000, i + 1);
    }
    const auto active = decide(lanes, 131072, kHostTierPrefillNoLane, false);
    check(active.active, "baseline C8 all-long is active");

    check(!decide(lanes, 131072, kHostTierPrefillNoLane, true).active,
          "merge able to form disables the serial fallback");
    check(decide(lanes, 131072, kHostTierPrefillNoLane, true).hold_mask == 0,
          "merge able to form holds no lane");
    check(!decide(lanes, 131072, kHostTierPrefillNoLane, false, false).active,
          "operator opt-out disables the fallback");
    check(!decide(lanes, 0, kHostTierPrefillNoLane, false).active,
          "no QSA host tier (window 0) has no fallback");
    // Performance mode's 131072-block window (524288 tokens) covers 189k prompts.
    check(!decide(lanes, execution::qsa_host_tier_window_tokens(131072), kHostTierPrefillNoLane,
                  false)
               .active,
          "a host window that covers the prompt is not serialised");

    // One long lane is never held: there is nothing to serialise against.
    std::array<HostTierPrefillLane, 2> one_long{lane(0, 189000, 1), lane(1, 65536, 2)};
    const auto lone = decide(one_long, 131072, kHostTierPrefillNoLane, false);
    check(!lone.active && lone.hold_mask == 0, "a single long lane with a short neighbour is free");
    check(lone.long_lanes == 1, "the single long lane is still reported as long");

    // Exactly two long lanes: one owns, the other waits.
    std::array<HostTierPrefillLane, 2> two_long{lane(0, 189000, 1), lane(1, 189000, 2)};
    const auto pair = decide(two_long, 131072, kHostTierPrefillNoLane, false);
    check(pair.active && pair.owner_lane == 0 && pair.held_lanes == 1 &&
              pair.hold_mask == (1U << 1),
          "two long lanes serialise with the older as owner");

    // A pending merge must not keep an age-ordered fallback latched; the current owner stays owner
    // while merge is unavailable and only the shared condition is re-evaluated each pass.
    const auto sticky = decide(lanes, 131072, 4, false);
    check(sticky.active && sticky.owner_lane == 4 && sticky.held_lanes == 7 &&
              (sticky.hold_mask & (1U << 4)) == 0,
          "an existing owner is honoured on the next pass");
}

void test_short_medium_mixed_c8_is_not_serialised() {
    std::array<HostTierPrefillLane, 8> lanes{};
    lanes[0] = lane(0, 189000, 1);  // long
    lanes[1] = lane(1, 4096, 2);    // short
    lanes[2] = lane(2, 189000, 3);  // long
    lanes[3] = lane(3, 65536, 4);   // medium, fits
    lanes[4] = lane(4, 189000, 5);  // long
    lanes[5] = lane(5, 131072, 6);  // exactly at the window: not long
    lanes[6] = lane(6, 189000, 7);  // long
    lanes[7] = lane(7, 8192, 8);    // short
    const auto plan = decide(lanes, 131072, kHostTierPrefillNoLane, false);
    check(plan.active && plan.owner_lane == 0, "mixed C8 keeps the oldest long as owner");
    check(plan.long_lanes == 4, "only prompts strictly above the window count as long");
    check(plan.held_lanes == 3, "only the three other long lanes are held");
    check(plan.hold_mask == ((1U << 2) | (1U << 4) | (1U << 6)),
          "short and medium lanes are absent from the hold mask");
    for (const std::uint32_t short_lane : {1U, 3U, 5U, 7U}) {
        check((plan.hold_mask & (1U << short_lane)) == 0,
              "short/medium lane was wrongly included in the hold mask");
    }

    // All short/medium C8: nothing to serialise, the scheduler's normal round robin is untouched.
    std::array<HostTierPrefillLane, 8> short_lanes{};
    const std::array<std::uint32_t, 8> short_remaining{65536, 32768, 16384, 8192,
                                                       4096,  131072, 1024, 2048};
    for (std::uint32_t i = 0; i < short_lanes.size(); ++i) {
        short_lanes[i] = lane(i, short_remaining[i], i + 1);
    }
    const auto quiet = decide(short_lanes, 131072, kHostTierPrefillNoLane, false);
    check(!quiet.active && quiet.hold_mask == 0 && quiet.held_lanes == 0,
          "all short/medium C8 is never serialised");
}

void test_owner_stickiness_and_liveness_handoff() {
    // The owner crossed under the window but two long lanes still wait: it keeps the turn until it
    // finishes; the other long lanes stay held.
    std::array<HostTierPrefillLane, 3> tail{};
    tail[0] = lane(0, 100000, 1); // under the 131072 window, still prefilling
    tail[1] = lane(1, 189000, 2);
    tail[2] = lane(2, 189000, 3);
    const auto sticky = decide(tail, 131072, 0, false);
    check(sticky.active && sticky.owner_lane == 0 && sticky.held_lanes == 2 &&
              sticky.hold_mask == ((1U << 1) | (1U << 2)),
          "owner of a long prefill stays owner through its under-window tail");
    check(sticky.long_lanes == 2, "the tailing owner is no longer counted as long");

    // Once the owner has no prefill work, the oldest long waiter takes over.
    tail[0].remaining = 0;
    const auto handoff = decide(tail, 131072, 0, false);
    check(handoff.active && handoff.owner_lane == 1 && handoff.held_lanes == 1 &&
              handoff.hold_mask == (1U << 2),
          "completed owner hands the turn to the oldest remaining long waiter");

    // With no long waiter left the owner is released; a lone long lane is not serialised.
    tail[1].remaining = 0;
    const auto released = decide(tail, 131072, 1, false);
    check(!released.active && released.hold_mask == 0,
          "fallback releases when no second long lane is waiting");

    // A temporarily non-dispatchable owner (pause/capture) must not block every other long lane.
    std::array<HostTierPrefillLane, 3> paused{};
    paused[0] = lane(0, 189000, 1, /*dispatchable=*/false);
    paused[1] = lane(1, 189000, 2);
    paused[2] = lane(2, 189000, 3);
    const auto moved = decide(paused, 131072, 0, false);
    check(moved.active && moved.owner_lane == 1 && moved.held_lanes == 1 &&
              moved.hold_mask == (1U << 2),
          "non-dispatchable owner yields to the next oldest long lane without deadlock");
    // The old owner returning does not preempt the current owner mid-prefill.
    paused[0].dispatchable = true;
    const auto stuck = decide(paused, 131072, 1, false);
    check(stuck.active && stuck.owner_lane == 1 && (stuck.hold_mask & (1U << 0)) != 0,
          "returning older lane waits for the current owner, so nobody is starved");

    // A scheduler progress owner passed in as the current owner must never be held.
    std::array<HostTierPrefillLane, 8> progress_lanes{};
    for (std::uint32_t i = 0; i < progress_lanes.size(); ++i) {
        progress_lanes[i] = lane(i, 189000, i + 1);
    }
    const auto progress = decide(progress_lanes, 131072, 5, false);
    check(progress.active && progress.owner_lane == 5 && progress.held_lanes == 7 &&
              (progress.hold_mask & (1U << 5)) == 0,
          "progress-owner lane is the allowed long owner and never masked out");
}

// ---- simulated scheduler passes -------------------------------------------------------------

struct TestRequest {
    using SequenceHandle = std::uint64_t;
    enum class Phase { Waiting, Materializing, Prefill, Replay, Decode, Control, Finished };
    struct Budget {
        std::uint32_t tokens = 8;
        [[nodiscard]] std::uint32_t remaining() const noexcept { return tokens; }
    };
    struct Output {
        std::uint32_t model_tokens = 8;
        std::vector<ninfer::TokenId> control;
        [[nodiscard]] std::uint32_t model_token_budget_remaining(std::uint32_t total) const {
            return std::min(total, model_tokens);
        }
        [[nodiscard]] std::span<const ninfer::TokenId> pending_control_tokens() const {
            return control;
        }
    };
    [[nodiscard]] bool is_decode_ready() const { return phase == Phase::Decode; }
    [[nodiscard]] bool is_control_ready() const { return phase == Phase::Control; }
    [[nodiscard]] bool is_prefilling() const { return phase == Phase::Prefill; }
    [[nodiscard]] bool is_replaying() const { return phase == Phase::Replay; }
    [[nodiscard]] bool is_materializing() const { return phase == Phase::Materializing; }
    [[nodiscard]] bool is_model_finished() const { return phase == Phase::Finished; }
    std::uint64_t id                 = 0;
    std::uint32_t admission_bypasses = 0;
    Phase phase                      = Phase::Waiting;
    bool capture_pending             = false;
    bool recovery_pending            = false;
    std::optional<Budget> budget     = Budget{};
    std::optional<SequenceHandle> sequence;
    Output output;
};

using TestScheduler = ninfer::runtime::Scheduler<TestRequest>;
using Slots = std::array<std::shared_ptr<TestRequest>, ninfer::kMaximumConcurrency>;

struct SimOptions {
    std::array<std::uint32_t, ninfer::kMaximumConcurrency> initial{};
    std::uint64_t window_tokens = 131072;
    std::uint32_t chunk         = 4096;
    std::uint32_t quantum       = 1;
    bool merge_can_form         = false;
    bool enabled                = true;
};

struct SimStats {
    std::uint32_t passes = 0;
    std::array<std::uint32_t, ninfer::kMaximumConcurrency> dispatches{};
    std::array<std::uint32_t, ninfer::kMaximumConcurrency> first_dispatch{};
    std::array<std::uint32_t, ninfer::kMaximumConcurrency> last_dispatch{};
    std::array<std::uint32_t, ninfer::kMaximumConcurrency> finish_pass{};
    bool held_a_short_lane       = false;
    bool held_a_decode_lane      = false;
    bool dispatched_a_held_lane  = false;
    bool non_owner_long_dispatched = false;
    bool owner_mismatch          = false;
    bool merge_allowed_held      = false;
    bool decode_membership_lost  = false;
    bool no_prefill_candidate    = false;
    std::uint32_t active_passes = 0;
    std::uint32_t sticky_tail_passes = 0;
    std::uint32_t max_decode_ready = 0;
    std::uint64_t decode_lane_passes = 0;
    std::uint64_t decode_prefill_overlap_passes = 0;
    std::uint32_t distinct_prefill_lanes_before_first_finish = 0;
    bool short_dispatched_while_long_waits = false;
};

SimStats simulate(const SimOptions& options) {
    _putenv_s("NINFER_PREFILL_LANE_QUANTUM", std::to_string(options.quantum).c_str());
    SimStats stats;
    stats.first_dispatch.fill(UINT32_MAX);
    stats.last_dispatch.fill(0);
    stats.finish_pass.fill(UINT32_MAX);
    TestScheduler scheduler;
    Slots slots{};
    std::array<std::uint32_t, ninfer::kMaximumConcurrency> remaining = options.initial;
    std::array<bool, ninfer::kMaximumConcurrency> finished{};
    for (std::uint32_t lane = 0; lane < slots.size(); ++lane) {
        auto request       = std::make_shared<TestRequest>();
        request->id        = lane + 1; // lane 0 is the oldest request
        request->phase     = remaining[lane] > 0 ? TestRequest::Phase::Prefill
                                                 : TestRequest::Phase::Decode;
        request->sequence  = request->id;
        slots[lane]        = std::move(request);
        finished[lane]     = remaining[lane] == 0;
    }

    std::uint32_t owner = kHostTierPrefillNoLane;
    constexpr std::uint32_t kPassLimit = 4096;
    std::uint32_t first_finish      = UINT32_MAX;
    std::uint32_t lanes_before_finish = 0;
    std::array<bool, ninfer::kMaximumConcurrency> seen_dispatch{};
    for (std::uint32_t pass = 0; pass < kPassLimit; ++pass) {
        const bool any_prefill =
            std::any_of(remaining.begin(), remaining.end(), [](auto value) { return value > 0; });
        if (!any_prefill) { break; }
        stats.passes = pass + 1;

        std::array<HostTierPrefillLane, ninfer::kMaximumConcurrency> lanes{};
        std::size_t count = 0;
        for (std::uint32_t lane = 0; lane < slots.size(); ++lane) {
            if (remaining[lane] == 0) { continue; }
            lanes[count++] = HostTierPrefillLane{
                .lane = lane,
                .remaining = remaining[lane],
                .order = slots[lane]->id,
                .prefilling = slots[lane]->phase == TestRequest::Phase::Prefill,
                .dispatchable = !slots[lane]->capture_pending,
            };
        }
        const auto plan = execution::plan_host_tier_prefill_serial(
            std::span<const HostTierPrefillLane>(lanes.data(), count), options.window_tokens, owner,
            options.merge_can_form, options.enabled);
        if (plan.active) {
            ++stats.active_passes;
            if (plan.owner_lane == kHostTierPrefillNoLane) { stats.owner_mismatch = true; }
            if (options.merge_can_form) { stats.merge_allowed_held = true; }
        }
        owner = plan.active ? plan.owner_lane : kHostTierPrefillNoLane;

        // Short/medium and decode-ready lanes must never be in the hold mask.
        for (std::uint32_t lane = 0; lane < slots.size(); ++lane) {
            if ((plan.hold_mask & (1U << lane)) == 0) { continue; }
            if (remaining[lane] <= options.window_tokens) { stats.held_a_short_lane = true; }
            if (slots[lane]->phase == TestRequest::Phase::Decode) {
                stats.held_a_decode_lane = true;
            }
        }
        // The engine applies the mask to the prefill candidate view only. Decode membership below
        // is built from the unmasked slots and must keep every decode-ready lane.
        Slots view = slots;
        for (std::uint32_t lane = 0; lane < view.size(); ++lane) {
            if (plan.hold_mask & (1U << lane)) { view[lane].reset(); }
        }
        const auto picked = scheduler.next_prefill(view, ninfer::kMaximumConcurrency);
        if (!picked.has_value()) {
            stats.no_prefill_candidate = true;
            break;
        }
        if (plan.hold_mask & (1U << *picked)) { stats.dispatched_a_held_lane = true; }
        if (plan.active && *picked != plan.owner_lane) {
            // A short/medium lane may be selected while the owner waits for its cursor turn; a
            // long lane that is not the owner may not.
            if (remaining[*picked] > options.window_tokens) { stats.non_owner_long_dispatched = true; }
        } else if (plan.active && *picked == plan.owner_lane &&
                   remaining[*picked] <= options.window_tokens && remaining[*picked] > 0 &&
                   plan.held_lanes > 0) {
            ++stats.sticky_tail_passes;
        }

        // Decode stays a concurrent batch: every decode-ready lane is in the round membership even
        // while the fallback holds a prefill lane.
        std::uint32_t decode_ready = 0;
        for (const auto& request : slots) {
            if (request != nullptr && request->phase == TestRequest::Phase::Decode) {
                ++decode_ready;
            }
        }
        const auto round = scheduler.build_round_membership(slots, ninfer::kMaximumConcurrency);
        if (round.size != decode_ready) { stats.decode_membership_lost = true; }
        stats.max_decode_ready = std::max(stats.max_decode_ready, decode_ready);
        stats.decode_lane_passes += decode_ready;
        // Once a lane has finished prefilling it is decode-ready for every later pass; the
        // simulation keeps running the other lane's prefill in those same passes (no lock).
        if (decode_ready > 0 && remaining[*picked] > 0) {
            ++stats.decode_prefill_overlap_passes;
        }

        // A long lane waiting behind the owner while a short lane runs proves the mixed C8 does
        // not serialise the short work behind the long owner.
        bool another_long_waiting = false;
        for (std::uint32_t lane = 0; lane < slots.size(); ++lane) {
            if (lane != *picked && remaining[lane] > options.window_tokens) {
                another_long_waiting = true;
                break;
            }
        }
        if (remaining[*picked] <= options.window_tokens && another_long_waiting) {
            stats.short_dispatched_while_long_waits = true;
        }

        if (first_finish == UINT32_MAX && !seen_dispatch[*picked]) {
            ++lanes_before_finish;
        }
        seen_dispatch[*picked] = true;

        const std::uint32_t lane = *picked;
        if (stats.first_dispatch[lane] == UINT32_MAX) { stats.first_dispatch[lane] = pass; }
        stats.last_dispatch[lane] = pass;
        ++stats.dispatches[lane];
        remaining[lane] =
            remaining[lane] > options.chunk ? remaining[lane] - options.chunk : 0U;
        if (remaining[lane] == 0) {
            slots[lane]->phase = TestRequest::Phase::Decode;
            stats.finish_pass[lane] = pass;
            finished[lane]          = true;
            if (first_finish == UINT32_MAX) {
                first_finish = pass;
                stats.distinct_prefill_lanes_before_first_finish = lanes_before_finish;
            }
        }
        scheduler.prefill_executed(lane, ninfer::kMaximumConcurrency);
    }
    for (std::uint32_t lane = 0; lane < slots.size(); ++lane) {
        if (options.initial[lane] > 0 && !finished[lane]) {
            std::fprintf(stderr, "FAIL: lane %u did not finish (deadlock/starvation)\n", lane);
            ++failures;
        }
        const std::uint32_t expected =
            options.initial[lane] == 0
                ? 0U
                : (options.initial[lane] + options.chunk - 1U) / options.chunk;
        if (stats.dispatches[lane] != expected) {
            std::fprintf(stderr, "FAIL: lane %u dispatches=%u expected=%u\n", lane,
                         stats.dispatches[lane], expected);
            ++failures;
        }
    }
    if (stats.passes >= kPassLimit) {
        std::fprintf(stderr, "FAIL: simulation hit the pass limit (livelock)\n");
        ++failures;
    }
    return stats;
}

void test_c8_all_long_serial_simulation() {
    for (const std::uint32_t quantum : {1U, 8U}) {
        SimOptions options;
        options.initial      = {189000, 189000, 189000, 189000, 189000, 189000, 189000, 189000};
        options.window_tokens = 131072;
        options.chunk         = 4096;
        options.quantum       = quantum;
        options.merge_can_form = false;
        const auto stats      = simulate(options);

        check(!stats.no_prefill_candidate, "C8 serial fallback never runs out of a prefill candidate");
        check(!stats.held_a_short_lane, "C8 serial fallback never holds a short/medium lane");
        check(!stats.held_a_decode_lane, "C8 serial fallback never holds a decode-ready lane");
        check(!stats.dispatched_a_held_lane, "a held lane is never dispatched");
        check(!stats.owner_mismatch, "an active serial pass always has an owner");
        check(!stats.merge_allowed_held, "an active serial pass never coincides with merge");
        check(!stats.decode_membership_lost, "decode membership keeps every decode-ready lane");
        check(!stats.non_owner_long_dispatched,
              "C8 serial fallback dispatches only the owner among long lanes");
        check(stats.active_passes > 0, "C8 all-long exercised the active fallback");
        check(stats.sticky_tail_passes > 0,
              "owner stayed the single long lane through its under-window tail");

        // Every lane finishes, in arrival order, with no long lane overlapping the next one.
        const std::uint32_t chunks = (189000U + 4095U) / 4096U;
        for (std::uint32_t lane = 0; lane < 8; ++lane) {
            check(stats.dispatches[lane] == chunks, "C8 long lane made exactly its chunk count");
            if (lane > 0) {
                check(stats.first_dispatch[lane] == stats.finish_pass[lane - 1] + 1,
                      "next long lane starts only after the previous one finished its prefill");
                check(stats.finish_pass[lane - 1] < stats.finish_pass[lane],
                      "long lanes finish in arrival order (no starvation)");
            }
        }
        check(stats.finish_pass[7] < stats.passes, "C8 all-long drained before the pass limit");
        // Decode-ready lanes accumulated while later lanes were still prefilling.
        check(stats.max_decode_ready >= 7,
              "C8 long prefills left up to seven decode-ready lanes concurrently resident");
        check(stats.decode_prefill_overlap_passes > 0,
              "decode-ready lanes ran in the same passes as the serial prefill owner");
    }
}

void test_c8_mixed_short_medium_not_serialised() {
    for (const std::uint32_t quantum : {1U, 8U}) {
        SimOptions options;
        options.initial = {189000, 4096, 189000, 65536, 189000, 131072, 189000, 8192};
        options.window_tokens  = 131072;
        options.chunk          = 4096;
        options.quantum        = quantum;
        options.merge_can_form = false;
        const auto stats       = simulate(options);

        check(!stats.no_prefill_candidate, "mixed C8 never stalls");
        check(!stats.held_a_short_lane, "short/medium lanes are never held in mixed C8");
        check(!stats.held_a_decode_lane, "decode-ready lanes are never held in mixed C8");
        check(!stats.dispatched_a_held_lane, "mixed C8 never dispatches a held lane");
        check(!stats.non_owner_long_dispatched,
              "mixed C8 dispatches only the owner among the long lanes");
        check(stats.active_passes > 0, "mixed C8 engaged the fallback for its long lanes");
        check(stats.short_dispatched_while_long_waits,
              "a short/medium lane ran while a long lane was waiting (not wrongly serialised)");
        // Long lanes (lanes 0, 2, 4, 6) finish in arrival order and only one is ever active.
        for (const std::uint32_t lane : {0U, 2U, 4U, 6U}) {
            if (lane == 0) { continue; }
            const std::uint32_t previous = lane - 2;
            check(stats.first_dispatch[lane] == stats.finish_pass[previous] + 1,
                  "mixed C8 next long lane starts after the previous long lane finished");
            check(stats.finish_pass[previous] < stats.finish_pass[lane],
                  "mixed C8 long lanes finish in arrival order");
        }
        // All lanes, including every short/medium one, drain.
        for (std::uint32_t lane = 0; lane < 8; ++lane) {
            check(stats.finish_pass[lane] < stats.passes, "mixed C8 lane drained");
        }
        check(stats.max_decode_ready >= 1, "mixed C8 decode stayed available alongside prefill");
    }
}

void test_c8_all_short_is_not_serialised() {
    for (const std::uint32_t quantum : {1U, 8U}) {
        SimOptions options;
        options.initial = {65536, 32768, 16384, 8192, 4096, 131072, 1024, 2048};
        options.window_tokens  = 131072;
        options.chunk          = 4096;
        options.quantum        = quantum;
        options.merge_can_form = false;
        const auto stats       = simulate(options);
        check(stats.active_passes == 0, "all-short C8 never activates the serial fallback");
        check(!stats.held_a_short_lane, "all-short C8 has no hold mask");
        check(!stats.no_prefill_candidate, "all-short C8 never stalls");
        check(stats.distinct_prefill_lanes_before_first_finish >= 2,
              "all-short C8 keeps normal multi-lane prefill progress (not serialised)");
        for (std::uint32_t lane = 0; lane < 8; ++lane) {
            check(stats.finish_pass[lane] < stats.passes, "all-short C8 lane drained");
        }
    }
}

void test_c8_merge_available_and_large_window_stay_concurrent() {
    for (const bool merge : {true, false}) {
        SimOptions options;
        options.initial = {189000, 189000, 189000, 189000, 189000, 189000, 189000, 189000};
        // Merge available: merge path carries the batch, fallback off. Otherwise a host window
        // large enough for 189k prompts (performance 131072 blocks = 524288 tokens): fallback off.
        options.window_tokens  = merge ? 131072 : execution::qsa_host_tier_window_tokens(131072);
        options.chunk          = 4096;
        options.quantum        = 1;
        options.merge_can_form = merge;
        const auto stats       = simulate(options);
        check(stats.active_passes == 0,
              merge ? "merge able to form leaves the C8 fallback inactive"
                    : "a covering host window leaves the C8 fallback inactive");
        check(stats.distinct_prefill_lanes_before_first_finish >= 2,
              "C8 without active fallback keeps normal multi-lane prefill progress");
        check(!stats.no_prefill_candidate, "C8 concurrent arm never stalls");
    }
}

void test_operator_opt_out_keeps_c8_concurrent() {
    SimOptions options;
    options.initial = {189000, 189000, 189000, 189000, 189000, 189000, 189000, 189000};
    options.window_tokens  = 131072;
    options.chunk          = 4096;
    options.quantum        = 1;
    options.merge_can_form = false;
    options.enabled        = false;
    const auto stats       = simulate(options);
    check(stats.active_passes == 0, "operator opt-out leaves the fallback inactive");
    check(stats.distinct_prefill_lanes_before_first_finish >= 2,
          "operator opt-out keeps C8 prefill round robin concurrent");
}

} // namespace

int main() {
    test_window_signal_and_c8_all_long();
    test_dynamic_conditions_release_the_fallback();
    test_short_medium_mixed_c8_is_not_serialised();
    test_owner_stickiness_and_liveness_handoff();
    test_c8_all_long_serial_simulation();
    test_c8_mixed_short_medium_not_serialised();
    test_c8_all_short_is_not_serialised();
    test_c8_merge_available_and_large_window_stay_concurrent();
    test_operator_opt_out_keeps_c8_concurrent();
    if (failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    std::printf("prefill host-tier serial: C8 policy and scheduler simulation OK\n");
    return 0;
}
