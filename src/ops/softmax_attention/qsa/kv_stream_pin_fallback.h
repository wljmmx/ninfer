#pragma once

// task-22: port of Strata 71d0c1038 A7 part 3 (#10942) - when the OS/driver refuses to pin the
// host-RAM copy of the streamed KV, retry with the KV fully resident in device slots instead of
// aborting startup. Strata's retry lives at the session_init call site (v0.2.47
// engine/src/program/generate.cpp:10776-10803: on failure with kv_resident > 0 and no shared-KV
// arena, clear kv_resident, qsa_set_kv_resident(0) and redo session_bytes/session_init with the
// KV all in VRAM).
//
// ninfer mapping: the streamed QSA runtime (QsaStreamRuntime, qsa_stream_runtime.cpp) is the
// session-init analogue. Its host authority is either the full mapped-pinned `KvStreamHostPool`
// (non-tiered) or the bounded mapped-pinned window + slot table of `KvStreamHostTier` (tiered);
// both, and the mapped resolver control block of `KvStreamDeviceState`, pin host memory. A
// refusal there used to throw and abort the load. The fallback mode keeps every 4-token block in
// its own device slot (`n_slots = n_blocks`, identity residency map), with no host pool, no host
// tier and no pinned control block; qsa_layer's prepare/attention paths write and read the slots
// directly.
//
// Operator env precedence ("explicit env wins, default unchanged"):
//   * NINFER_QSA_DEVICE_RESIDENT=1   forces the device-resident mode from the start (explicit
//                                    operator override; also the way to exercise the mode).
//   * NINFER_QSA_DEVICE_RESIDENT=0   forbids the automatic device-resident retry (pageable /
//                                    error path only; forced=1 is the explicit opposite).
//   * NINFER_QSA_HOST_PIN_FALLBACK=0 disables the automatic retry after a refused host pin.
//                                    Unset keeps it enabled; the retry only ever runs on a
//                                    failure, so the normal host-tiered path is unchanged.
//   * NINFER_QSA_STREAM_SLOTS / NINFER_QSA_HOST_TIER_WINDOW present: the operator pinned the
//                                    slot count or the pinned window; the automatic retry does
//                                    not silently replace that geometry with n_slots = n_blocks.
//                                    (NINFER_QSA_DEVICE_RESIDENT=1 still overrides, since it is
//                                    the explicit request for the device-resident mode.)

#include <cstdint>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::ops::detail::qsa {

// Thrown by the streamed-KV host allocations when the OS/driver refuses a pinned host copy
// (cudaHostAllocMapped / cudaHostGetDevicePointer of the host pool, the host-tier window or its
// mapped slot table, or the mapped resolver control block). Derived from std::runtime_error with
// the original message so existing catch sites keep their behavior; QsaStreamRuntime's
// construction catches this type to retry with the KV fully resident in device slots.
class KvStreamHostPinRefused : public std::runtime_error {
public:
    explicit KvStreamHostPinRefused(const std::string& what) : std::runtime_error(what) {}
};

// Case-insensitive explicit "off" values: empty, 0, no, n, false, f, off.
[[nodiscard]] inline bool kv_stream_env_off_value(const char* value) noexcept {
    if (value == nullptr || *value == '\0') return true;
    const auto equals = [](const char* a, const char* b) noexcept {
        for (; *a != '\0' && *b != '\0'; ++a, ++b) {
            char ca = *a;
            char cb = *b;
            if (ca >= 'A' && ca <= 'Z') ca = static_cast<char>(ca - 'A' + 'a');
            if (cb >= 'A' && cb <= 'Z') cb = static_cast<char>(cb - 'A' + 'a');
            if (ca != cb) return false;
        }
        return *a == '\0' && *b == '\0';
    };
    return equals(value, "0") || equals(value, "no") || equals(value, "n") ||
           equals(value, "false") || equals(value, "off") || equals(value, "f");
}

// Strata-style flag parse extended with the usual off spellings: present, non-empty, and not an
// explicit off value. Any other value ("1", "true", "on", "force", ...) enables the flag.
[[nodiscard]] inline bool kv_stream_env_flag_on(const char* name) noexcept {
    const char* value = std::getenv(name);
    if (value == nullptr || *value == '\0') return false;
    return !kv_stream_env_off_value(value);
}

[[nodiscard]] inline bool kv_stream_env_present(const char* name) noexcept {
    const char* value = std::getenv(name);
    return value != nullptr && *value != '\0';
}

struct KvStreamResidencyPolicy {
    bool device_resident_forced = false;  // NINFER_QSA_DEVICE_RESIDENT
    bool device_resident_disabled = false; // NINFER_QSA_DEVICE_RESIDENT=0/false/off/no
    bool pin_fallback_allowed   = true;   // NINFER_QSA_HOST_PIN_FALLBACK (default on)
    bool explicit_geometry      = false;  // NINFER_QSA_STREAM_SLOTS / _HOST_TIER_WINDOW present

    // Automatic retry after a refused host pin: allowed unless explicitly disabled or the
    // operator pinned the geometry.
    [[nodiscard]] bool allow_pin_fallback() const noexcept {
        return pin_fallback_allowed && !explicit_geometry;
    }
    [[nodiscard]] bool use_device_resident_from_start() const noexcept {
        return device_resident_forced;
    }
};

[[nodiscard]] inline KvStreamResidencyPolicy kv_stream_residency_policy_from_env() noexcept {
    KvStreamResidencyPolicy policy;
    {
        const char* dr = std::getenv("NINFER_QSA_DEVICE_RESIDENT");
        const bool present = dr != nullptr && *dr != '\0';
        policy.device_resident_forced = present && !kv_stream_env_off_value(dr);
        policy.device_resident_disabled = present && kv_stream_env_off_value(dr);
    }
    const char* fallback = std::getenv("NINFER_QSA_HOST_PIN_FALLBACK");
    // Unset / empty keeps the automatic retry enabled; an explicit off value disables it.
    policy.pin_fallback_allowed =
        (fallback == nullptr || *fallback == '\0') ? true : !kv_stream_env_off_value(fallback);
    policy.explicit_geometry = kv_stream_env_present("NINFER_QSA_STREAM_SLOTS") ||
                               kv_stream_env_present("NINFER_QSA_HOST_TIER_WINDOW");
    return policy;
}

// Bytes one layer's device-resident slot pool needs: every 4-token block owns its own slot.
// Zero on overflow / degenerate geometry (the caller then reports the allocation failure).
[[nodiscard]] inline std::uint64_t kv_stream_device_resident_layer_bytes(
    std::uint64_t n_blocks, std::uint64_t block_bytes) noexcept {
    constexpr std::uint64_t kMax = std::numeric_limits<std::uint64_t>::max();
    if (n_blocks == 0 || block_bytes == 0 || n_blocks > kMax / block_bytes) return 0;
    return n_blocks * block_bytes;
}

[[nodiscard]] inline std::uint64_t kv_stream_device_resident_bytes(
    std::uint64_t n_blocks, std::uint64_t block_bytes, std::uint64_t layers) noexcept {
    constexpr std::uint64_t kMax = std::numeric_limits<std::uint64_t>::max();
    const std::uint64_t layer = kv_stream_device_resident_layer_bytes(n_blocks, block_bytes);
    if (layer == 0 || layers == 0 || layers > kMax / layer) return 0;
    return layer * layers;
}

} // namespace ninfer::ops::detail::qsa
