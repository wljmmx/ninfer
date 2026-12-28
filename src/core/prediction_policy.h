#pragma once

// Controller-owned prediction / prefetch / ring decisions.
//
// The prediction region, prediction hand-off ring and expert ring used to be reachable only by
// explicit environment switches. The controller now makes the decision from the model geometry,
// the active seat profile's estimated cold share, and the current dynamic StateImage lane count;
// environment variables remain as explicit override / opt-out for experiments.
//
// Hot paths read lock-free atomics; the detailed decision strings are diagnostic only and are
// copied by /control/state.

#include <atomic>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <numeric>
#include <string>
#include <vector>

namespace ninfer {

// Estimated cold share of the active seat profile: 1 - (average per-bank coverage of the top
// `held` profile rows). Returns -1 when the file is missing/malformed or geometry does not divide.
[[nodiscard]] inline double estimate_profile_cold_share(const std::string& path,
                                                         std::uint32_t banks,
                                                         std::uint32_t held_per_bank) {
    if (path.empty() || banks == 0 || held_per_bank == 0) return -1.0;
    std::FILE* file = std::fopen(path.c_str(), "rb");
    if (file == nullptr) return -1.0;
    std::fseek(file, 0, SEEK_END);
    const auto bytes = static_cast<std::size_t>(std::ftell(file));
    std::fseek(file, 0, SEEK_SET);
    std::vector<float> rows(bytes / sizeof(float));
    const bool ok = !rows.empty() &&
                    std::fread(rows.data(), sizeof(float), rows.size(), file) == rows.size();
    std::fclose(file);
    if (!ok || rows.size() % banks != 0) return -1.0;
    const std::size_t experts = rows.size() / banks;
    if (experts == 0 || held_per_bank > experts) return -1.0;
    double covered = 0.0;
    for (std::uint32_t b = 0; b < banks; ++b) {
        const float* row = rows.data() + static_cast<std::size_t>(b) * experts;
        double all = 0.0;
        std::vector<float> sorted(experts);
        for (std::size_t e = 0; e < experts; ++e) {
            all += static_cast<double>(row[e]);
            sorted[e] = row[e];
        }
        if (!(all > 0.0)) { covered += 1.0; continue; }
        std::partial_sort(sorted.begin(), sorted.begin() + held_per_bank, sorted.end(),
                          std::greater<float>());
        double hit = 0.0;
        for (std::uint32_t i = 0; i < held_per_bank; ++i) hit += static_cast<double>(sorted[i]);
        covered += hit / all;
    }
    return std::clamp(1.0 - covered / static_cast<double>(banks), 0.0, 1.0);
}

// Controller's automatic prefetch-region admission threshold. A region is a slice of the pool's
// routed seats, so it is only considered when the seat profile leaves a real cold share; an unknown
// cold share (no profile) is not evidence and therefore stays off.
inline constexpr double kAutoPrefetchMinColdShare = 0.05;

struct PredictionPolicyObservation {
    // Prefetch prediction region.
    bool prefetch_region_enabled = false;
    std::uint32_t prefetch_region_slots = 0;
    double cold_share_estimate = -1.0;
    std::uint32_t active_lanes = 0;
    std::string prefetch_decision = "pending"; // auto-on | auto-off | env-override
    std::string prefetch_reason = "controller decision pending";
    // Prediction source (prev history = no kernel, residual = router kernel).
    std::string source = "off"; // prev | residual | off
    std::string source_decision = "auto-off";
    std::string source_reason = "controller decision pending";
    // Runtime plan (recomputed every layer from the current dynamic StateImage lanes and the
    // measured/estimated cold share). The attach-time `prefetch_*` fields above are the carve
    // decision; these fields say whether that carved region is actually armed right now.
    bool plan_armed = false;
    int plan_slots_per_bank = 0;
    int plan_cutoff_layers = 0;
    int plan_delta_per_layer = 0;
    int plan_lanes = 0;
    std::string plan_reason = "not evaluated (no region carved)";
    // Prediction hand-off ring.
    bool pred_ring_enabled = false;
    std::string pred_ring_decision = "auto-off";
    std::string pred_ring_reason = "no prediction region/source selected";
    // Spill/expert rings that remain explicitly gated by their own correctness evidence.
    bool expert_ring_enabled = false;
    std::string expert_ring_decision = "auto-off";
    std::string expert_ring_reason =
        "inactive: 35B expert ring needs the opt-in grouped-H2048 path; H2048 geometry fix verified "
        "in A/B (outputs equal), performance not qualified; env NINFER_EXPERT_RING=1 + "
        "NINFER_GGML_GROUPED_H2048=1 is the explicit override";
    bool device_admit_ring_enabled = false;
    std::string device_admit_ring_decision = "auto-off";
    std::string device_admit_ring_reason =
        "inactive: experimental device-admit ring; no measured net win on this scene";
    bool ring2_enabled = false;
    std::string ring2_decision = "auto-off";
    std::string ring2_reason =
        "inactive: experimental two-layer VRAM ring; needs pinned host complement and heavy VRAM; "
        "no measured net win on this scene; env NINFER_RING2=1 is the explicit experiment";
};

namespace prediction_policy_detail {
inline std::mutex& mutex() {
    static std::mutex value;
    return value;
}
inline PredictionPolicyObservation& state() {
    static PredictionPolicyObservation value;
    return value;
}
inline std::atomic<bool>& history_auto() {
    static std::atomic<bool> value{false};
    return value;
}
inline std::atomic<bool>& residual_auto() {
    static std::atomic<bool> value{false};
    return value;
}
inline std::atomic<bool>& pred_ring_auto() {
    static std::atomic<bool> value{false};
    return value;
}
inline std::atomic<bool>& expert_ring_auto() {
    static std::atomic<bool> value{false};
    return value;
}
inline std::atomic<bool>& device_admit_ring_auto() {
    static std::atomic<bool> value{false};
    return value;
}
inline std::atomic<bool>& ring2_auto() {
    static std::atomic<bool> value{false};
    return value;
}
inline std::atomic<double>& cold_prior() {
    static std::atomic<double> value{-1.0};
    return value;
}
} // namespace prediction_policy_detail

inline PredictionPolicyObservation prediction_policy_observation() {
    std::lock_guard<std::mutex> guard(prediction_policy_detail::mutex());
    return prediction_policy_detail::state();
}

inline void mutate_prediction_policy_observation(
    const std::function<void(PredictionPolicyObservation&)>& mutate) {
    std::lock_guard<std::mutex> guard(prediction_policy_detail::mutex());
    mutate(prediction_policy_detail::state());
}

inline bool prediction_history_auto() noexcept {
    return prediction_policy_detail::history_auto().load(std::memory_order_acquire);
}
inline bool prediction_residual_auto() noexcept {
    return prediction_policy_detail::residual_auto().load(std::memory_order_acquire);
}
inline bool prediction_pred_ring_auto() noexcept {
    return prediction_policy_detail::pred_ring_auto().load(std::memory_order_acquire);
}
inline bool prediction_expert_ring_auto() noexcept {
    return prediction_policy_detail::expert_ring_auto().load(std::memory_order_acquire);
}
inline bool prediction_device_admit_ring_auto() noexcept {
    return prediction_policy_detail::device_admit_ring_auto().load(std::memory_order_acquire);
}
inline bool prediction_ring2_auto() noexcept {
    return prediction_policy_detail::ring2_auto().load(std::memory_order_acquire);
}

// Estimated cold share of the active seat profile as recorded at attach time. The runtime prefetch
// plan uses it as the prior when the static-seat path has not measured a residency rate.
inline void note_prediction_cold_prior(double cold_share) noexcept {
    prediction_policy_detail::cold_prior().store(cold_share, std::memory_order_release);
}
inline double prediction_cold_prior() noexcept {
    return prediction_policy_detail::cold_prior().load(std::memory_order_acquire);
}

// Env override wins over the controller decision (unset = controller; explicit 0/off = force off;
// nonzero = force on).
inline bool prediction_ring2_selected() noexcept {
    const char* v = std::getenv("NINFER_RING2");
    if (v != nullptr && *v != '\0') { return std::strcmp(v, "0") != 0 && std::strcmp(v, "off") != 0; }
    return prediction_ring2_auto();
}
inline bool prediction_device_admit_ring_selected() noexcept {
    const char* v = std::getenv("NINFER_RING_DEVICE_ADMIT");
    if (v != nullptr && *v != '\0') { return std::strtol(v, nullptr, 10) != 0; }
    return prediction_device_admit_ring_auto();
}

inline void note_prediction_auto_flags(bool history, bool residual, bool pred_ring,
                                       bool expert_ring = false,
                                       bool device_admit_ring = false, bool ring2 = false) noexcept {
    prediction_policy_detail::history_auto().store(history, std::memory_order_release);
    prediction_policy_detail::residual_auto().store(residual, std::memory_order_release);
    prediction_policy_detail::pred_ring_auto().store(pred_ring, std::memory_order_release);
    prediction_policy_detail::expert_ring_auto().store(expert_ring, std::memory_order_release);
    prediction_policy_detail::device_admit_ring_auto().store(device_admit_ring,
                                                             std::memory_order_release);
    prediction_policy_detail::ring2_auto().store(ring2, std::memory_order_release);
}

} // namespace ninfer
