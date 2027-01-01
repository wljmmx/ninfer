// task-85 host checks for the opt-in wide-verification host-leg switch
// (NINFER_VERIFY_HOST_LEG). Pure inline env parser from expert_stream.h; no device/model needed.

#include "models/common/text_arch/execution/expert_stream.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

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

} // namespace

int main() {
    using ninfer::models::text_arch::execution::verify_host_leg_enabled;

    set_env("NINFER_VERIFY_HOST_LEG", nullptr);
    check(!verify_host_leg_enabled(),
          "NINFER_VERIFY_HOST_LEG unset keeps the default wide-verify path (off)");

    for (const char* off : {"", "0", "false", "FALSE", "off", "Off", "no", "NO"}) {
        set_env("NINFER_VERIFY_HOST_LEG", off);
        check(!verify_host_leg_enabled(),
              "falsy/empty NINFER_VERIFY_HOST_LEG keeps wide-verify host-leg off");
    }
    for (const char* on : {"1", "true", "on", "yes", "2"}) {
        set_env("NINFER_VERIFY_HOST_LEG", on);
        check(verify_host_leg_enabled(),
              "truthy NINFER_VERIFY_HOST_LEG opts wide verification into host-leg");
    }

    set_env("NINFER_VERIFY_HOST_LEG", nullptr);
    if (failures == 0) {
        std::printf("verify host leg switch: ok\n");
        return 0;
    }
    std::fprintf(stderr, "verify host leg switch: %d failure(s)\n", failures);
    return 1;
}
