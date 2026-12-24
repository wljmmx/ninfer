#pragma once

// QSA prepare's norm weight convention. The Qwen3.8-era indexed text layers carry folded
// gain-1 weights, so their effective RMSNorm gain is 1 + weight. Qwen4's MTP sidecar carries raw
// checkpoint gammas and its other MTP norms already run with unit_norm=false. Keeping the
// convention in one host/device-callable helper lets the prepare kernel serve both without
// duplicating weights.
#if defined(__CUDACC__)
#define NINFER_QSA_NORM_GAIN_HD __host__ __device__
#else
#define NINFER_QSA_NORM_GAIN_HD
#endif

namespace ninfer::ops::detail::qsa {

[[nodiscard]] NINFER_QSA_NORM_GAIN_HD constexpr float qsa_norm_gain(float weight,
                                                                  bool unit_offset) noexcept {
    return unit_offset ? 1.0F + weight : weight;
}

} // namespace ninfer::ops::detail::qsa

#undef NINFER_QSA_NORM_GAIN_HD
