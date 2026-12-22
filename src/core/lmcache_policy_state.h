#pragma once

// Task-35 L0/L1: observable LMCache controller policy state. This is filled by the serve-side
// auto/attach path and exposed in /control/state.recipe.lmcache. Final policy is controller auto
// (no user env required); env remains explicit override / opt-out / debug only.

#include <mutex>
#include <string>

namespace ninfer {

struct LmcachePolicyState {
    bool compiled = false;
    std::string policy = "auto";            // auto | forced | off
    // auto_detect means the policy is the automatic mode (not a forced env attach); observed
    // outcome is available/attached/selection_reason.
    bool auto_detect = true;
    bool available = false;
    bool attached = false;
    std::string endpoint = "tcp://127.0.0.1:6555";
    std::string mode = "local";             // local | attached
    std::string selection_reason = "not_probed";
    std::string last_error;
    std::string fallback = "local";
    // Kept for schema compatibility: this records the effective PLE request after recipe
    // defaults (same truth as tier_ple_effective=="on"), not the pre-recipe raw env sample.
    bool tier_ple_requested = false;
    std::string tier_ple_effective = "off"; // off | on | unsupported (L2 auto policy later)
    std::string tier_ple_basis = "unset";   // recipe | env | unset
    bool t2_supported = false;
    std::string t2_support = "unknown_l2_pending";
    std::string cache_salt;
};

namespace lmcache_policy_detail {
inline std::mutex& mutex() {
    static std::mutex value;
    return value;
}
inline LmcachePolicyState& state() {
    static LmcachePolicyState value;
    return value;
}
} // namespace lmcache_policy_detail

inline LmcachePolicyState lmcache_policy_state_get() {
    std::lock_guard lock(lmcache_policy_detail::mutex());
    return lmcache_policy_detail::state();
}

inline void lmcache_policy_state_update(const LmcachePolicyState& value) {
    std::lock_guard lock(lmcache_policy_detail::mutex());
    lmcache_policy_detail::state() = value;
}

} // namespace ninfer
