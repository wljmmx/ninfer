#pragma once

// Controller-managed task-11 route-profile selection. The route distribution of Qwen4-35B changes
// with the active context window and KV dtype (moe-decode-kernel measurements), so the expert hot
// set is a policy decision, not one fixed file. Pure helpers live here so the control plane and the
// model loader agree on the key; the actual seat re-plan/repivot is idle-only in ModelInstance /
// EngineCore (see docs section 238).

#include "ninfer/types.h"

#include <algorithm>
#include <cstdint>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer {

struct ExpertProfileSelection {
    std::string policy;      // auto | fixed-env | fixed-file | legacy | off | not-applicable
    std::string variant;     // q4native | precision | e2 | unknown
    std::string bucket;      // 4k | 32k | 262k
    std::string kv_dtype;    // bf16 | int8 | fp8 | ...
    std::string mode;        // auto | performance | stable
    std::string profile;     // path actually selected (empty when disabled/not found)
    std::string key;         // policy key: variant/bucket/kv/mode/profile
    std::string reason;      // e.g. profile bucket match, legacy fallback, explicit env
    bool fallback = false;   // selected legacy/default after a missing bucket profile
    bool adaptive = false;   // runtime route-count adaptive policy enabled
    std::string phase;       // bootstrap | learning | profiled | fallback_dynamic | fixed | off
    double coverage = 0.0;   // latest measured/predicted route coverage of the active seat set
    double baseline_coverage = 0.0; // coverage when the current profile was installed
    double confidence = 0.0; // last evaluation confidence (candidate coverage)
    std::uint32_t low_windows = 0;
    std::uint64_t generation = 0; // bumped on every selection / runtime re-seat
    std::uint64_t switches = 0;
    std::uint64_t route_samples = 0;
    std::uint64_t last_switch_ms = 0;
};

namespace expert_profile_policy_detail {
inline std::mutex& mutex() {
    static std::mutex value;
    return value;
}
inline ExpertProfileSelection& state() {
    static ExpertProfileSelection value;
    return value;
}
} // namespace expert_profile_policy_detail

inline void note_expert_profile_selection(const ExpertProfileSelection& selection) {
    std::lock_guard<std::mutex> guard(expert_profile_policy_detail::mutex());
    static_cast<void>(guard);
    expert_profile_policy_detail::state() = selection;
    ++expert_profile_policy_detail::state().generation;
}

inline ExpertProfileSelection expert_profile_selection() {
    std::lock_guard<std::mutex> guard(expert_profile_policy_detail::mutex());
    static_cast<void>(guard);
    return expert_profile_policy_detail::state();
}

// Record a runtime adaptive re-seat without discarding the startup key/policy metadata.
inline void note_expert_profile_runtime_seat(const std::string& profile,
                                             std::uint64_t route_samples,
                                             std::uint64_t last_switch_ms,
                                             const std::string& bucket = {},
                                             const std::string& phase = {},
                                             double coverage = -1.0,
                                             double baseline_coverage = -1.0,
                                             double confidence = -1.0) {
    std::lock_guard<std::mutex> guard(expert_profile_policy_detail::mutex());
    static_cast<void>(guard);
    auto& value = expert_profile_policy_detail::state();
    if (!bucket.empty()) { value.bucket = bucket; }
    value.profile = profile;
    value.route_samples = route_samples;
    value.last_switch_ms = last_switch_ms;
    if (!phase.empty()) { value.phase = phase; }
    if (coverage >= 0.0) { value.coverage = coverage; }
    if (baseline_coverage >= 0.0) { value.baseline_coverage = baseline_coverage; }
    if (confidence >= 0.0) { value.confidence = confidence; }
    ++value.generation;
    ++value.switches;
    value.key = value.variant + "/" + value.bucket + "/" + value.kv_dtype + "/" +
                value.mode + "/" + profile;
}

// Observation-only state machine update (no layout change, no generation bump).
inline void note_expert_profile_metrics(const std::string& phase, double coverage,
                                        double baseline_coverage, double confidence,
                                        std::uint32_t low_windows,
                                        const std::string& reason) {
    std::lock_guard<std::mutex> guard(expert_profile_policy_detail::mutex());
    static_cast<void>(guard);
    auto& value = expert_profile_policy_detail::state();
    if (!phase.empty()) value.phase = phase;
    value.coverage = coverage;
    if (baseline_coverage >= 0.0) value.baseline_coverage = baseline_coverage;
    value.confidence = confidence;
    value.low_windows = low_windows;
    if (!reason.empty()) value.reason = reason;
}

[[nodiscard]] inline std::string_view expert_profile_bucket_name(
    std::uint32_t context_tokens) noexcept {
    // 4k / 32k / 262k measurement buckets (context boundary is inclusive of the upper bound).
    if (context_tokens <= 8192U) return "4k";
    if (context_tokens <= 32768U) return "32k";
    return "262k";
}

[[nodiscard]] inline std::string expert_profile_kv_name(KvCacheStorage storage) {
    switch (storage) {
    case KvCacheStorage::BFloat16: return "bf16";
    case KvCacheStorage::Int8Group64: return "int8";
    case KvCacheStorage::Fp8E4M3Row256: return "fp8";
    case KvCacheStorage::Nvfp4Group16: return "nvfp4";
    case KvCacheStorage::Fp8KeyNvfp4Value: return "fp8nvfp4";
    case KvCacheStorage::RotatedInt8KeyInt4ValueGroup64: return "rk4v4";
    case KvCacheStorage::RotatedInt4KeyInt4ValueGroup64: return "rk4v4";
    case KvCacheStorage::RK4V4E8: return "rk4v4";
    case KvCacheStorage::RK4V2E8: return "rk4v2";
    case KvCacheStorage::RK2V4E8: return "rk2v4";
    default: return "kv" + std::to_string(static_cast<unsigned>(storage));
    }
}

// Ordered candidates inside NINFER_EXPERT_PROFILE_DIR (or <artifact>/profiles). More specific
// keys come first. Measurements found routing depends on context/KV, not controller mode, so all
// three modes use the same bucket+KV profile (a -stable file, if later measured, still wins).
[[nodiscard]] inline std::vector<std::string> expert_profile_candidates(
    const std::string& bucket, const std::string& kv, const std::string& mode) {
    const std::string base = "expert-profile";
    std::vector<std::string> out;
    const auto add = [&out](std::string value) { out.push_back(std::move(value)); };
    add(base + "-" + bucket + "-" + kv + "-" + mode + ".bin");
    add(base + "-" + bucket + "-" + kv + ".bin");
    add(base + "-" + bucket + "-" + mode + ".bin");
    add(base + "-" + bucket + ".bin");
    add(base + "-" + kv + "-" + mode + ".bin");
    add(base + "-" + kv + ".bin");
    add(base + "-" + mode + ".bin");
    if (bucket != "4k") {
        add(base + "-4k-" + kv + ".bin"); // measured small-context fallback until a bucket hist ships
        add(base + "-4k.bin");
    }
    add(base + "-legacy.bin");
    add(base + ".bin");
    return out;
}

} // namespace ninfer
