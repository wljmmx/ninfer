#pragma once

#include <cstdint>

// task-93: pure host policy for split_moe_ffn's resident static-partition fast path.
//
// RoutedMoeParameters::stream is null when the experts are already fully device-resident
// (for example the 35B q4native clean-env CLI with ec_req=0 / Host=0 B, where the weights hold
// every expert). Such a resident layer must never dereference the stream: the pre-round-12
// expression checked NINFER_HOST_LEG_PREFILL first and short-circuited before calling
// moe.stream->host_leg_decode(columns); round 12 reordered it and broke the null-stream path
// with an access violation on the first MoE layer.
//
// The decision is kept pure so the host test can pin every combination without CUDA:
//   * no stream -> false (never call host_leg_decode on a null stream);
//   * no host-leg decode -> false;
//   * stream + host-leg + NINFER_HOST_LEG_PREFILL present (even empty, matching getenv) -> true;
//   * stream + host-leg + wide verification with NINFER_VERIFY_HOST_LEG -> true.
namespace ninfer::models::text_arch::execution {

[[nodiscard]] inline constexpr bool moe_resident_static_partition(
    bool stream_present, bool host_leg_decode, const char* host_leg_prefill_env,
    bool verification_pass, bool verify_host_leg_enabled, int columns) noexcept {
    if (!stream_present || !host_leg_decode) { return false; }
    if (host_leg_prefill_env != nullptr) { return true; }
    return verification_pass && columns > 1 && verify_host_leg_enabled;
}

} // namespace ninfer::models::text_arch::execution
