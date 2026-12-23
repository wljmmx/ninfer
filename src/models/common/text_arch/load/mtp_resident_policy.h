#pragma once

#include <cstdint>
#include <string_view>

namespace ninfer::models::text_arch::loading {

// Task-72 experimental MTP expert residency modes:
//   Off        - original shared-pool expert streams (default)
//   Q8G32      - Host bind + Q8_0->q8_g32 transcode + Device promotion (q8_q8 policy)
//   RawGGMLQ8  - bind the expert block Device directly, preserving GGML Q8_0 arithmetic
enum class MtpResidentExpertMode : std::uint8_t { Off = 0, Q8G32 = 1, RawGgmlQ8 = 2 };

inline MtpResidentExpertMode parse_mtp_resident_expert_mode(std::string_view value) noexcept {
    if (value == "1") { return MtpResidentExpertMode::Q8G32; }
    if (value == "2") { return MtpResidentExpertMode::RawGgmlQ8; }
    return MtpResidentExpertMode::Off;
}

[[nodiscard]] MtpResidentExpertMode mtp_resident_expert_mode() noexcept;

} // namespace ninfer::models::text_arch::loading
