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
    using ninfer::models::text_arch::execution::ensure_split_adaptive_note_weight;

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
    // task-108: the split form's adaptive route count has one scan in ensure_split; the ffn
    // caller passes weight 2 to reproduce the previous ffn(1)+ensure_split(1) totals, while a
    // host-leg/pinned early return applies weight 1 (the previous ffn-only total). Every other
    // caller keeps weight 0 -> ensure-side weight 1 and no early-return count.
    check(ensure_split_adaptive_note_weight(false, 0) == 1 &&
              ensure_split_adaptive_note_weight(true, 0) == 0,
          "default caller weight 0 keeps ensure weight 1 and adds no early-return count");
    check(ensure_split_adaptive_note_weight(false, 2) == 2,
          "caller weight 2 keeps the normal-path two-note total in one ensure scan");
    check(ensure_split_adaptive_note_weight(true, 2) == 1,
          "caller weight 2 keeps the early-return one-note total");
    check(ensure_split_adaptive_note_weight(false, 1) == 1 &&
              ensure_split_adaptive_note_weight(true, 1) == 1,
          "caller weight 1 stays one note on both paths");
    if (failures == 0) {
        std::printf("verify host leg switch: ok\n");
        return 0;
    }
    std::fprintf(stderr, "verify host leg switch: %d failure(s)\n", failures);
    return 1;
}
