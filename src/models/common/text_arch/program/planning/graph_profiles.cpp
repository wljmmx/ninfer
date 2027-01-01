#include "models/common/text_arch/program/planning/graph_profiles.h"
#include "models/common/text_arch/program/execution_context.h"
#include <algorithm>
#include <array>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::models::text_arch::detail {
namespace {
// Resource tiers bound inactive attention work. They are not kernel/topology boundaries.
constexpr std::array<std::uint32_t, 7> kCausalVisibleTiers{128,  512,   2048, 4096,
                                                           8192, 16384, 32768};

std::vector<GraphExecutionProfile>
graph_profiles_through(std::uint32_t max_frontier,
                       const std::vector<std::uint32_t>& preferred_ends) {
    std::vector<GraphExecutionProfile> out;
    std::uint32_t begin = 0;
    for (const std::uint32_t preferred_end : preferred_ends) {
        if (begin > max_frontier) { break; }
        const std::uint32_t end = std::min(preferred_end, max_frontier);
        out.push_back({begin, end});
        if (end == max_frontier) { return out; }
        begin = end + 1;
    }
    if (begin <= max_frontier) { out.push_back({begin, max_frontier}); }
    return out;
}

std::vector<GraphExecutionProfile> causal_resource_profiles(std::uint32_t capacity,
                                                            std::uint32_t visible_offset) {
    std::vector<std::uint32_t> ends;
    for (const auto visible : kCausalVisibleTiers)
        if (visible >= visible_offset) ends.push_back(visible - visible_offset);
    return graph_profiles_through(capacity - 1, ends);
}

} // namespace

std::vector<GraphExecutionProfile> ordinary_graph_profiles(std::uint32_t capacity) {
    // E+1 is the one-token visible window; all tiers share one topology per exact B.
    return causal_resource_profiles(capacity, 1);
}

std::vector<GraphExecutionProfile> mtp_graph_profiles(std::uint32_t capacity,
                                                      std::uint32_t draft_window) {
    if (draft_window == 0 || capacity == 0) { return {}; }
    // The final AR call can see E+2K. Target verify and MTP attention are update-compatible
    // across all resource tiers, independently of the selected KV representation.
    return causal_resource_profiles(capacity, 2 * draft_window);
}

std::vector<GraphExecutionProfile> dflash_graph_profiles(SpeculativeBackend backend,
                                                         std::uint32_t capacity,
                                                         std::uint32_t draft_window) {
    if (capacity == 0 || draft_window == 0 || draft_window > 15) {
        throw std::invalid_argument("invalid masked draft graph dimensions");
    }
    if (backend == SpeculativeBackend::DFlash2) {
        auto profiles = graph_profiles_through(capacity - 1, {96, 511, 2047, 8191, 32767});
        for (std::size_t i = 0; i < profiles.size(); ++i) {
            profiles[i].topology_class = static_cast<std::uint32_t>(i);
        }
        return profiles;
    }
    // Retain the draft's resource and topology profiles. Target causal attention contributes
    // no context-dependent topology class.
    auto profiles = graph_profiles_through(
        capacity - 1, {96, 127, 511, 1023, 2047, 4095, 8191, 16383, 32767, 65536, 131072, 196608});
    for (GraphExecutionProfile& profile : profiles) {
        profile.topology_class = profile.max > 96U ? 1U : 0U;
    }
    return profiles;
}

std::uint32_t dflash2_finish_batch_limit(std::uint32_t max_concurrency) {
    if (max_concurrency == 0) { return 0; }
    const char* const text = std::getenv("NINFER_DFLASH2_FINISH_BATCH_MAX");
    if (text == nullptr || *text == '\0') { return 1U; }
    char* end = nullptr;
    const long parsed = std::strtol(text, &end, 10);
    if (end == text || *end != '\0' || parsed < 0) {
        static bool warned = false;
        if (!warned) {
            warned = true;
            std::fprintf(stderr,
                         "[graph] NINFER_DFLASH2_FINISH_BATCH_MAX=%s is invalid; using batch 1\n",
                         text);
            std::fflush(stderr);
        }
        return 1U;
    }
    if (parsed == 0) { return max_concurrency; }
    return static_cast<std::uint32_t>(
        std::min<long>(parsed, static_cast<long>(max_concurrency)));
}

namespace {

bool dflash2_finish_graph_hybrid_env_on() {
    const char* const text = std::getenv("NINFER_DFLASH2_FINISH_GRAPH_HYBRID");
    // Round 10 GPU A/B (262K/C8/rk4v4, DFlash2 d12): on T=1 the captured Finish graph replayed
    // slower than eager in every captured bucket (7K captured 29.2/27.6 tok/s and 6.4% accept vs
    // eager 74.9 tok/s / 17.9%; short chain 62.4 vs 117.4 tok/s), and forcing the full-KV graph
    // path also costs the EC trim (12224 vs 12800) on short Tree-16 rounds. Default therefore
    // stays eager (round-9 behavior); the hybrid capability is opt-in via
    // NINFER_DFLASH2_FINISH_GRAPH_HYBRID=1 and replays only frontier <= max_frontier (default
    // 2047), with wider frontiers on the exact eager path.
    if (text == nullptr || *text == '\0') { return false; }
    std::string lowered(text);
    for (char& ch : lowered) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return !(lowered == "0" || lowered == "false" || lowered == "off" || lowered == "no");
}

} // namespace

bool dflash2_finish_graph_hybrid_enabled() { return dflash2_finish_graph_hybrid_env_on(); }

std::uint32_t dflash2_finish_graph_max_frontier() {
    const char* const text = std::getenv("NINFER_DFLASH2_FINISH_GRAPH_MAX_FRONTIER");
    if (text == nullptr || *text == '\0') { return kDflash2FinishGraphDefaultMaxFrontier; }
    char* end = nullptr;
    const long long parsed = std::strtoll(text, &end, 10);
    if (end == text || *end != '\0' || parsed < 0) {
        static bool warned = false;
        if (!warned) {
            warned = true;
            std::fprintf(stderr,
                         "[spec-finish] NINFER_DFLASH2_FINISH_GRAPH_MAX_FRONTIER=%s is invalid; "
                         "using %u\n",
                         text, kDflash2FinishGraphDefaultMaxFrontier);
            std::fflush(stderr);
        }
        return kDflash2FinishGraphDefaultMaxFrontier;
    }
    if (parsed > static_cast<long long>(std::numeric_limits<std::uint32_t>::max())) {
        return std::numeric_limits<std::uint32_t>::max();
    }
    return static_cast<std::uint32_t>(parsed);
}

bool dflash2_finish_graph_frontier_allowed(std::uint32_t frontier) {
    if (!dflash2_finish_graph_hybrid_enabled()) { return true; }
    const std::uint32_t max_frontier = dflash2_finish_graph_max_frontier();
    return max_frontier > 0 && frontier <= max_frontier;
}

bool dflash2_finish_graph_capture_requested() {
    return dflash2_finish_graph_hybrid_enabled() && dflash2_finish_graph_max_frontier() > 0;
}

bool dflash2_finish_graph_replay_forced_eager() {
    const char* const text = std::getenv("NINFER_DFLASH2_FINISH_GRAPH_FORCE_EAGER");
    if (text == nullptr || *text == '\0') { return false; }
    std::string lowered(text);
    for (char& ch : lowered) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return !(lowered == "0" || lowered == "false" || lowered == "off" || lowered == "no");
}

execution::MtpCausalAttentionEnvelopes mtp_causal_attention_envelopes(std::uint32_t max_frontier,
                                                                      std::uint32_t k,
                                                                      std::uint32_t capacity) {
    const auto visible = [capacity](std::uint64_t value) {
        return static_cast<std::uint32_t>(std::min<std::uint64_t>(capacity, value));
    };
    execution::MtpCausalAttentionEnvelopes out;
    out.target_verify = {1, visible(static_cast<std::uint64_t>(max_frontier) + k + 1ULL)};
    out.batch         = out.target_verify;
    for (std::uint32_t step = 0; step + 1 < k; ++step) {
        out.ar[step] = {1, visible(static_cast<std::uint64_t>(max_frontier) + k + step + 2ULL)};
    }
    return out;
}

execution::DFlashEnvelopes dflash_envelopes(std::uint32_t max_frontier, std::uint32_t k) {
    return execution::DFlashEnvelopes{
        .local  = {0, max_frontier},
        .full   = {0, max_frontier},
        .append = {0, k + 1},
    };
}

} // namespace ninfer::models::text_arch::detail
