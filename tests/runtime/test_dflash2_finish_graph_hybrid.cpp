// Host checks for task-74 DFlash2 hybrid Finish graph capture (round 10 defaults):
//   * NINFER_DFLASH2_FINISH_GRAPH_HYBRID / _MAX_FRONTIER env parsing and defaults;
//   * round 10 default: hybrid OFF (T=1 eager, as round 9); explicit HYBRID=1 with threshold 2047;
//   * frontier/envelope eligibility boundary (default 2047, 8191, 32767, 0, disabled);
//   * the captured profile subset produced from dflash_graph_profiles(..., 262144, 12), so the
//     capacity-wide 262K bucket is not captured when the threshold excludes it.
// Pure host logic: no device, model, worker or GPU is needed.

#include "models/common/text_arch/program/planning/graph_profiles.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

using ninfer::models::text_arch::GraphExecutionProfile;

int failures = 0;

void check(bool condition, const char* what) {
    if (condition) { return; }
    std::fprintf(stderr, "FAILED: %s\n", what);
    ++failures;
}

void set_env(const char* name, const char* value) {
#if defined(_WIN32)
    (void)_putenv_s(name, value == nullptr ? "" : value);
#else
    if (value == nullptr) {
        unsetenv(name);
    } else {
        setenv(name, value, 1);
    }
#endif
}

void clear_finish_env() {
    set_env("NINFER_DFLASH2_FINISH_GRAPH_HYBRID", nullptr);
    set_env("NINFER_DFLASH2_FINISH_GRAPH_MAX_FRONTIER", nullptr);
    set_env("NINFER_DFLASH2_FINISH_GRAPH_FORCE_EAGER", nullptr);
}

const GraphExecutionProfile* profile_for(const std::vector<GraphExecutionProfile>& profiles,
                                         std::uint32_t frontier) {
    for (const auto& profile : profiles) {
        if (profile.min <= frontier && frontier <= profile.max) { return &profile; }
    }
    return nullptr;
}

std::vector<GraphExecutionProfile> hybrid_captured_profiles(
    const std::vector<GraphExecutionProfile>& full) {
    using namespace ninfer::models::text_arch::detail;
    std::vector<GraphExecutionProfile> out;
    for (const auto& profile : full) {
        if (dflash2_finish_graph_frontier_allowed(profile.max)) { out.push_back(profile); }
    }
    return out;
}

} // namespace

int main() {
    using namespace ninfer::models::text_arch::detail;
    using ninfer::SpeculativeBackend;

    // Defaults (round 10): hybrid off -> T=1 eager (round 9), no T1 full-KV graph request; the
    // opt-in threshold default is 2047 (short buckets only; 7K/64K stay eager).
    clear_finish_env();
    check(!dflash2_finish_graph_hybrid_enabled(),
          "hybrid is off by default (T=1 stays eager, as round 9)");
    check(dflash2_finish_graph_max_frontier() == kDflash2FinishGraphDefaultMaxFrontier &&
              kDflash2FinishGraphDefaultMaxFrontier == 2047,
          "default opt-in max frontier is 2047");
    check(!dflash2_finish_graph_capture_requested(),
          "default does not request the T1 full-KV graph plan");
    check(!dflash2_finish_graph_replay_forced_eager(),
          "task-80 FORCE_EAGER replay diagnostic is off by default");
    check(dflash2_finish_graph_frontier_allowed(0) &&
              dflash2_finish_graph_frontier_allowed(2047) &&
              dflash2_finish_graph_frontier_allowed(262143),
          "hybrid off leaves every frontier on the legacy path");

    // Explicit off values (including empty) keep the eager default; hybrid off never requests the
    // T1 full-KV plan.
    for (const char* off : {"0", "false", "FALSE", "off", "Off", "no", "NO", ""}) {
        clear_finish_env();
        set_env("NINFER_DFLASH2_FINISH_GRAPH_HYBRID", off);
        check(!dflash2_finish_graph_hybrid_enabled(), "falsy/empty NINFER_DFLASH2_FINISH_GRAPH_HYBRID disables hybrid");
        check(dflash2_finish_graph_frontier_allowed(262143),
              "hybrid off allows the capacity-wide frontier");
        check(!dflash2_finish_graph_capture_requested(),
              "hybrid off does not request the T1 full-KV graph plan");
    }
    // Truthy opt-in: T1 full-KV graph requested; default threshold 2047 -> only the short buckets.
    for (const char* on : {"1", "true", "on", "yes"}) {
        clear_finish_env();
        set_env("NINFER_DFLASH2_FINISH_GRAPH_HYBRID", on);
        check(dflash2_finish_graph_hybrid_enabled(), "truthy NINFER_DFLASH2_FINISH_GRAPH_HYBRID enables hybrid");
        check(dflash2_finish_graph_capture_requested(),
              "hybrid opt-in requests the T1 full-KV graph plan");
        check(dflash2_finish_graph_max_frontier() == 2047,
              "hybrid opt-in default threshold is 2047");
        check(dflash2_finish_graph_frontier_allowed(0) &&
                  dflash2_finish_graph_frontier_allowed(2047) &&
                  !dflash2_finish_graph_frontier_allowed(2048) &&
                  !dflash2_finish_graph_frontier_allowed(8191) &&
                  !dflash2_finish_graph_frontier_allowed(262143),
              "hybrid opt-in default allows only frontiers up to 2047");
    }
    // task-80: the replay-only force-eager diagnostic parses independently of the hybrid gate; it
    // leaves capture/memory untouched and only turns the runtime Finish selection eager.
    for (const char* off : {"0", "false", "FALSE", "off", "no", ""}) {
        clear_finish_env();
        set_env("NINFER_DFLASH2_FINISH_GRAPH_FORCE_EAGER", off);
        check(!dflash2_finish_graph_replay_forced_eager(),
              "falsy/empty NINFER_DFLASH2_FINISH_GRAPH_FORCE_EAGER keeps captured replay");
    }
    for (const char* on : {"1", "true", "on", "yes"}) {
        clear_finish_env();
        set_env("NINFER_DFLASH2_FINISH_GRAPH_FORCE_EAGER", on);
        check(dflash2_finish_graph_replay_forced_eager(),
              "truthy NINFER_DFLASH2_FINISH_GRAPH_FORCE_EAGER forces eager Finish replay");
        check(!dflash2_finish_graph_hybrid_enabled(),
              "FORCE_EAGER alone does not enable the hybrid full-KV capture plan");
    }

    // Threshold parsing and boundary matrix (hybrid enabled).
    set_env("NINFER_DFLASH2_FINISH_GRAPH_HYBRID", "1");
    set_env("NINFER_DFLASH2_FINISH_GRAPH_MAX_FRONTIER", "0");
    check(dflash2_finish_graph_max_frontier() == 0, "threshold 0 parses");
    check(!dflash2_finish_graph_capture_requested(),
          "threshold 0 does not request the T1 full-KV graph plan");
    check(!dflash2_finish_graph_frontier_allowed(0) &&
              !dflash2_finish_graph_frontier_allowed(262143),
          "threshold 0 leaves every frontier eager");

    clear_finish_env();
    set_env("NINFER_DFLASH2_FINISH_GRAPH_HYBRID", "1");
    set_env("NINFER_DFLASH2_FINISH_GRAPH_MAX_FRONTIER", "32767");
    check(dflash2_finish_graph_max_frontier() == 32767, "threshold 32767 parses");
    check(dflash2_finish_graph_frontier_allowed(32767) &&
              !dflash2_finish_graph_frontier_allowed(32768) &&
              !dflash2_finish_graph_frontier_allowed(262143),
          "threshold 32767 keeps the 32K bucket and rejects wider envelopes");

    clear_finish_env();
    set_env("NINFER_DFLASH2_FINISH_GRAPH_HYBRID", "1");
    set_env("NINFER_DFLASH2_FINISH_GRAPH_MAX_FRONTIER", "262143");
    check(dflash2_finish_graph_frontier_allowed(262143),
          "threshold >= capacity-1 allows the capacity-wide bucket");
    check(dflash2_finish_graph_capture_requested(),
          "positive threshold requests the T1 full-KV graph plan");

    clear_finish_env();
    set_env("NINFER_DFLASH2_FINISH_GRAPH_HYBRID", "1");
    set_env("NINFER_DFLASH2_FINISH_GRAPH_MAX_FRONTIER", "");
    check(dflash2_finish_graph_max_frontier() == 2047, "empty threshold falls back to 2047");
    set_env("NINFER_DFLASH2_FINISH_GRAPH_MAX_FRONTIER", "-1");
    check(dflash2_finish_graph_max_frontier() == 2047, "negative threshold falls back to 2047");
    set_env("NINFER_DFLASH2_FINISH_GRAPH_MAX_FRONTIER", "bogus");
    check(dflash2_finish_graph_max_frontier() == 2047, "invalid threshold falls back to 2047");
    set_env("NINFER_DFLASH2_FINISH_GRAPH_MAX_FRONTIER", "4294967296");
    check(dflash2_finish_graph_max_frontier() == std::numeric_limits<std::uint32_t>::max(),
          "oversized threshold clamps to uint32 max");

    // Capture profile subset for the real 262K DFlash2 bucket list:
    // [0,96] [97,511] [512,2047] [2048,8191] [8192,32767] [32768,262143].
    const auto full = dflash_graph_profiles(SpeculativeBackend::DFlash2, 262144, 12);
    check(full.size() == 6 && full.front().min == 0 && full.back().max == 262143,
          "262K DFlash2 profile list shape");
    if (full.size() == 6) {
        check(full[0].max == 96 && full[1].max == 511 && full[2].max == 2047 &&
                  full[3].max == 8191 && full[4].max == 32767 && full[5].max == 262143,
              "262K DFlash2 profile bucket endpoints");

        clear_finish_env();
        set_env("NINFER_DFLASH2_FINISH_GRAPH_HYBRID", "1");
        const auto default_kept = hybrid_captured_profiles(full);
        check(default_kept.size() == 3 && default_kept.back().max == 2047,
              "opt-in default hybrid captures only buckets up to 2047");
        check(default_kept.size() == 3 && profile_for(default_kept, 1500) != nullptr &&
                  profile_for(default_kept, 7129) == nullptr &&
                  profile_for(default_kept, 64555) == nullptr,
              "opt-in default captures short frontiers and leaves 7K/64K eager");

        // 8191 was the first opt-in default; round 10 GPU A/B showed the [2048,8191] bucket
        // capturing a 7K frontier slowed decode 74.9 -> 29.2 tok/s and accept 17.9% -> 6.4%, so it
        // remains only as an explicit experimental threshold.
        set_env("NINFER_DFLASH2_FINISH_GRAPH_MAX_FRONTIER", "8191");
        const auto kept8k = hybrid_captured_profiles(full);
        check(kept8k.size() == 4 && kept8k.back().max == 8191,
              "threshold 8191 captures buckets up to the 8K bucket");

        set_env("NINFER_DFLASH2_FINISH_GRAPH_MAX_FRONTIER", "32767");
        const auto kept32k = hybrid_captured_profiles(full);
        check(kept32k.size() == 5 && kept32k.back().max == 32767,
              "threshold 32767 captures the 8K-32K bucket but not the 262K bucket");
        check(profile_for(kept32k, 20000) != nullptr && profile_for(kept32k, 40000) == nullptr,
              "threshold 32767 captures a 20K frontier and leaves 40K eager");

        set_env("NINFER_DFLASH2_FINISH_GRAPH_MAX_FRONTIER", "0");
        check(hybrid_captured_profiles(full).empty(),
              "threshold 0 captures no Finish profile");

        clear_finish_env();
        set_env("NINFER_DFLASH2_FINISH_GRAPH_HYBRID", "0");
        check(hybrid_captured_profiles(full).size() == 6,
              "hybrid off captures every profile including the capacity-wide bucket");

        // Threshold inside the 8K..32K bucket: the bucket max (32767) is above the threshold, so
        // the profile is not captured/replayed; 7K still falls in the 8191 bucket and is allowed.
        clear_finish_env();
        set_env("NINFER_DFLASH2_FINISH_GRAPH_HYBRID", "1");
        set_env("NINFER_DFLASH2_FINISH_GRAPH_MAX_FRONTIER", "16383");
        const auto kept16k = hybrid_captured_profiles(full);
        check(kept16k.size() == 4 && kept16k.back().max == 8191,
              "threshold 16383 keeps only buckets whose envelope max is <= 16383");
        check(profile_for(kept16k, 7129) != nullptr && profile_for(kept16k, 20000) == nullptr,
              "threshold 16383 captures 7K and leaves the 32K bucket eager");
    }

    clear_finish_env();
    if (failures == 0) {
        std::printf("dflash2 finish graph hybrid: ok\n");
        return 0;
    }
    std::fprintf(stderr, "dflash2 finish graph hybrid: %d failure(s)\n", failures);
    return 1;
}
