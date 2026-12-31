// Host-only gate for the streamed-KV host-pin fallback policy (task-22, Strata 71d0c1038 A7
// part 3): NINFER_QSA_DEVICE_RESIDENT / NINFER_QSA_HOST_PIN_FALLBACK precedence against the
// explicit operator geometry envs, plus the device-resident slot-bytes arithmetic that decides
// whether a retry is even plausible.

#include "ops/softmax_attention/qsa/kv_stream_pin_fallback.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

#if defined(_WIN32)
#include <cstdlib>
#endif

using namespace ninfer::ops::detail::qsa;

namespace {

int failures = 0;

void check(bool condition, const std::string& label) {
    if (!condition) {
        std::fprintf(stderr, "qsa kv stream pin fallback: %s failed\n", label.c_str());
        ++failures;
    }
}

void set_env(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value == nullptr ? "" : value);
#else
    if (value == nullptr)
        unsetenv(name);
    else
        setenv(name, value, 1);
#endif
}

void clear_env() {
    set_env("NINFER_QSA_DEVICE_RESIDENT", nullptr);
    set_env("NINFER_QSA_HOST_PIN_FALLBACK", nullptr);
    set_env("NINFER_QSA_STREAM_SLOTS", nullptr);
    set_env("NINFER_QSA_HOST_TIER_WINDOW", nullptr);
    set_env("NINFER_QSA_HOST_TIER_PAGEABLE", nullptr);
    set_env("NINFER_QSA_STREAMED", nullptr);
    set_env("NINFER_QSA_STREAM_SLOTS_DEFAULTED", nullptr);
    set_env("NINFER_QSA_TEST_FORCE_REPLAN", nullptr);
}

void policy_defaults() {
    clear_env();
    const auto p = kv_stream_residency_policy_from_env();
    check(!p.device_resident_forced, "default: device-resident not forced");
    check(p.pin_fallback_allowed, "default: pin fallback allowed");
    check(!p.explicit_geometry, "default: no explicit geometry");
    check(p.allow_pin_fallback(), "default: automatic pin fallback enabled");
    check(!p.use_device_resident_from_start(), "default: host path tried first");
}

void fallback_switch() {
    clear_env();
    for (const char* off : {"0", "false", "False", "no", "off", "n"}) {
        set_env("NINFER_QSA_HOST_PIN_FALLBACK", off);
        const auto p = kv_stream_residency_policy_from_env();
        check(!p.pin_fallback_allowed, std::string("fallback off value ") + off);
        check(!p.allow_pin_fallback(), std::string("fallback denied value ") + off);
    }
    for (const char* on : {"1", "true", "yes", "on", "2"}) {
        set_env("NINFER_QSA_HOST_PIN_FALLBACK", on);
        const auto p = kv_stream_residency_policy_from_env();
        check(p.pin_fallback_allowed && p.allow_pin_fallback(),
              std::string("fallback on value ") + on);
    }
    clear_env();
}

void explicit_geometry_wins() {
    clear_env();
    // Explicit operator geometry envs pin the slot count / window; the automatic retry must not
    // silently replace them with n_slots = n_blocks.
    set_env("NINFER_QSA_STREAM_SLOTS", "32768");
    {
        const auto p = kv_stream_residency_policy_from_env();
        check(p.explicit_geometry, "stream slots set -> explicit geometry");
        check(p.pin_fallback_allowed && !p.allow_pin_fallback(),
              "explicit stream slots suppress the automatic fallback");
    }
    set_env("NINFER_QSA_STREAM_SLOTS", nullptr);
    set_env("NINFER_QSA_HOST_TIER_WINDOW", "131072");
    {
        const auto p = kv_stream_residency_policy_from_env();
        check(p.explicit_geometry, "host tier window set -> explicit geometry");
        check(!p.allow_pin_fallback(), "explicit window suppresses the automatic fallback");
    }
    // An explicit device-resident request still wins over the explicit geometry envs.
    set_env("NINFER_QSA_DEVICE_RESIDENT", "1");
    {
        const auto p = kv_stream_residency_policy_from_env();
        check(p.device_resident_forced, "device-resident forced with window set");
        check(p.use_device_resident_from_start(), "forced device-resident starts in that mode");
    }
    clear_env();
}

void device_resident_switch() {
    clear_env();
    for (const char* off : {"0", "false", "off", "no"}) {
        set_env("NINFER_QSA_DEVICE_RESIDENT", off);
        const auto p = kv_stream_residency_policy_from_env();
        check(!p.device_resident_forced,
              std::string("device-resident off value ") + off);
        check(p.device_resident_disabled,
              std::string("device-resident explicitly disabled by ") + off);
    }
    for (const char* on : {"1", "true", "on", "force"}) {
        set_env("NINFER_QSA_DEVICE_RESIDENT", on);
        const auto p = kv_stream_residency_policy_from_env();
        check(p.device_resident_forced && p.use_device_resident_from_start(),
              std::string("device-resident on value ") + on);
        check(!p.device_resident_disabled,
              std::string("device-resident not disabled by ") + on);
    }
    set_env("NINFER_QSA_DEVICE_RESIDENT", nullptr);
    check(!kv_stream_residency_policy_from_env().device_resident_disabled,
          "device-resident unset is not explicitly disabled");
    clear_env();
}

void resident_bytes() {
    // Per-layer slot pool: every 4-token block owns its slot.
    check(kv_stream_device_resident_layer_bytes(512, 2176) == 512ULL * 2176ULL,
          "layer bytes = n_blocks * block_bytes");
    check(kv_stream_device_resident_bytes(512, 2176, 10) == 512ULL * 2176ULL * 10ULL,
          "runtime bytes = layers * n_blocks * block_bytes");
    check(kv_stream_device_resident_layer_bytes(0, 2176) == 0, "zero blocks -> zero");
    check(kv_stream_device_resident_layer_bytes(512, 0) == 0, "zero block bytes -> zero");
    check(kv_stream_device_resident_bytes(512, 2176, 0) == 0, "zero layers -> zero");
    // Overflow returns zero instead of a wrapped byte count.
    check(kv_stream_device_resident_layer_bytes(UINT64_MAX, 2176) == 0, "overflow -> zero");
    // Documented geometry sizes (rk4v4 block_bytes=2176, 10 QSA layers):
    //  * C1-like 262K/2 table rows: 131072 blocks -> ~2.72 GiB (may fit a 24 GB card without a
    //    large expert cache);
    //  * C8-like 262K/16 table rows: 1048576 blocks -> ~20.8 GiB (does not fit the live 4090
    //    scene: the retry fails and the original pin-refusal error is reported).
    const std::uint64_t c1 = kv_stream_device_resident_bytes(131072ULL, 2176ULL, 10);
    const std::uint64_t c8 = kv_stream_device_resident_bytes(1048576ULL, 2176ULL, 10);
    check(c1 == 131072ULL * 2176ULL * 10ULL, "C1 262K resident bytes");
    check(c8 == 1048576ULL * 2176ULL * 10ULL, "C8 262K resident bytes");
    check(c1 < c8, "C8 needs more device KV than C1");
}

void pageable_policy() {
    clear_env();
    {
        const auto p = kv_stream_pageable_policy_from_env();
        const auto r = kv_stream_residency_policy_from_env();
        check(!p.forced && !p.disabled, "pageable default: not forced, not disabled");
        check(p.auto_fallback_allowed(r),
              "pageable default: automatic fallback allowed after the pinned ladder");
    }
    for (const char* on : {"1", "true", "on", "force"}) {
        set_env("NINFER_QSA_HOST_TIER_PAGEABLE", on);
        const auto p = kv_stream_pageable_policy_from_env();
        check(p.forced && !p.disabled, std::string("pageable forced by ") + on);
    }
    set_env("NINFER_QSA_HOST_TIER_PAGEABLE", "1");
    {
        const auto p = kv_stream_pageable_policy_from_env();
        const auto r = kv_stream_residency_policy_from_env();
        check(!p.auto_fallback_allowed(r),
              "explicit pageable request is not an automatic fallback");
    }
    for (const char* off : {"0", "false", "off", "no", "n"}) {
        set_env("NINFER_QSA_HOST_TIER_PAGEABLE", off);
        const auto p = kv_stream_pageable_policy_from_env();
        const auto r = kv_stream_residency_policy_from_env();
        check(!p.forced && p.disabled, std::string("pageable disabled by ") + off);
        check(!p.auto_fallback_allowed(r),
              std::string("pageable disabled suppresses the automatic fallback: ") + off);
    }
    // Operator pin-fallback opt-out and explicit geometry suppress the automatic pageable retry.
    set_env("NINFER_QSA_HOST_TIER_PAGEABLE", nullptr);
    set_env("NINFER_QSA_HOST_PIN_FALLBACK", "0");
    {
        const auto p = kv_stream_pageable_policy_from_env();
        const auto r = kv_stream_residency_policy_from_env();
        check(!p.auto_fallback_allowed(r),
              "HOST_PIN_FALLBACK=0 suppresses the automatic pageable fallback");
    }
    set_env("NINFER_QSA_HOST_PIN_FALLBACK", nullptr);
    set_env("NINFER_QSA_STREAM_SLOTS", "32768");
    {
        const auto p = kv_stream_pageable_policy_from_env();
        const auto r = kv_stream_residency_policy_from_env();
        // Pageable keeps n_slots and the current window: it does not replace the explicit
        // geometry (unlike the device-resident retry), so it stays available.
        check(p.auto_fallback_allowed(r),
              "explicit STREAM_SLOTS keeps the automatic pageable fallback (geometry preserved)");
    }
    set_env("NINFER_QSA_STREAM_SLOTS", nullptr);
    // Device-resident=0 only disables the all-VRAM retry, not the pageable Layer-2 retry.
    set_env("NINFER_QSA_DEVICE_RESIDENT", "0");
    {
        const auto p = kv_stream_pageable_policy_from_env();
        const auto r = kv_stream_residency_policy_from_env();
        check(p.auto_fallback_allowed(r),
              "DEVICE_RESIDENT=0 leaves the pageable fallback allowed");
    }
    clear_env();
}

void auto_replan_policy() {
    clear_env();
    check(qsa_stream_auto_replan_allowed_from_env(),
          "replan default: automatic non-streamed probe allowed");
    struct Case {
        const char* name;
        const char* value;
        bool expected;
        bool defaulted = false;
    };
    const Case cases[] = {
        {"NINFER_QSA_STREAMED", "1", false},
        {"NINFER_QSA_STREAMED", "0", false},
        {"NINFER_QSA_DEVICE_RESIDENT", "1", false},
        {"NINFER_QSA_DEVICE_RESIDENT", "on", false},
        {"NINFER_QSA_DEVICE_RESIDENT", "0", true},
        {"NINFER_QSA_DEVICE_RESIDENT", "off", true},
        {"NINFER_QSA_HOST_TIER_PAGEABLE", "1", false},
        {"NINFER_QSA_HOST_TIER_PAGEABLE", "0", false},
        {"NINFER_QSA_HOST_PIN_FALLBACK", "0", false},
        {"NINFER_QSA_HOST_PIN_FALLBACK", "1", true},
        {"NINFER_QSA_STREAM_SLOTS", "32768", false},
        {"NINFER_QSA_STREAM_SLOTS", "32768", true, true},
        {"NINFER_QSA_HOST_TIER_WINDOW", "8192", false},
    };
    for (const auto& c : cases) {
        clear_env();
        set_env(c.name, c.value);
        if (c.defaulted) set_env("NINFER_QSA_STREAM_SLOTS_DEFAULTED", "1");
        check(qsa_stream_auto_replan_allowed_from_env() == c.expected,
              std::string("auto replan policy ") + c.name + "=" + c.value);
    }
    // A profile-defaulted STREAM_SLOTS (set_env_default + marker) is not operator geometry.
    clear_env();
    set_env("NINFER_QSA_STREAM_SLOTS", "8192");
    set_env("NINFER_QSA_STREAM_SLOTS_DEFAULTED", "1");
    {
        const auto r = kv_stream_residency_policy_from_env();
        check(!r.explicit_geometry,
              "defaulted STREAM_SLOTS (marker) is not explicit operator geometry");
        check(r.allow_pin_fallback(),
              "defaulted STREAM_SLOTS does not suppress the automatic fallback");
    }
    clear_env();
}

// task-45 (A7 Layer 3 deterministic test hook): NINFER_QSA_TEST_FORCE_REPLAN=1/true/on/force
// enables the QsaStreamRuntime construction hook that throws
// QsaStreamTierUnavailable(replan_allowed=true) after every runtime fallback succeeded; unset and
// the explicit off spellings keep it disabled. It is independent of the operator storage/fallback
// envs (the hook is an explicit test override, so the runtime passes replan_allowed=true).
void force_replan_hook() {
    clear_env();
    check(!kv_stream_test_force_replan_from_env(), "force-replan hook: off by default");
    for (const char* on : {"1", "true", "on", "force", "yes", "2"}) {
        set_env("NINFER_QSA_TEST_FORCE_REPLAN", on);
        check(kv_stream_test_force_replan_from_env(),
              std::string("force-replan hook on value ") + on);
    }
    for (const char* off : {"0", "false", "False", "off", "no", "n"}) {
        set_env("NINFER_QSA_TEST_FORCE_REPLAN", off);
        check(!kv_stream_test_force_replan_from_env(),
              std::string("force-replan hook off value ") + off);
    }
    set_env("NINFER_QSA_TEST_FORCE_REPLAN", "1");
    // The hook is parsed independently of the auto-replan env gate: even when the normal gate
    // would refuse a replan (explicit STREAMED/PAGEABLE/geometry), turning the test hook on is
    // what the runtime uses to pass replan_allowed=true. The gate helper itself stays unchanged.
    set_env("NINFER_QSA_STREAMED", "1");
    check(qsa_stream_auto_replan_allowed_from_env() == false,
          "auto-replan env gate unchanged by the test hook");
    check(kv_stream_test_force_replan_from_env(),
          "test hook stays enabled with explicit operator env");
    clear_env();
    check(!kv_stream_test_force_replan_from_env(),
          "force-replan hook: unset after clear is off");
}

} // namespace

int main() {
    policy_defaults();
    fallback_switch();
    explicit_geometry_wins();
    device_resident_switch();
    resident_bytes();
    pageable_policy();
    auto_replan_policy();
    force_replan_hook();
    clear_env();
    if (failures != 0) {
        std::fprintf(stderr, "qsa kv stream pin fallback: FAIL (%d checks)\n", failures);
        return 1;
    }
    std::printf(
        "OK qsa_kv_stream_pin_fallback (default on failure only; explicit STREAM_SLOTS / "
        "HOST_TIER_WINDOW suppress device-resident, not pageable; DEVICE_RESIDENT forces; "
        "PAGEABLE auto after ladder / forced=1 / off=0; auto-replan env gate; "
        "TEST_FORCE_REPLAN hook parse; "
        "C1 262K=%.1f MiB C8 262K=%.1f MiB)\n",
        static_cast<double>(kv_stream_device_resident_bytes(131072ULL, 2176ULL, 10)) / 1048576.0,
        static_cast<double>(kv_stream_device_resident_bytes(1048576ULL, 2176ULL, 10)) / 1048576.0);
    return 0;
}
