// task-30: graph capabilities are engine defaults, not env opt-ins. Pure host policy checks.
#include "models/common/text_arch/execution/layer_capture.h"

#include <cstdio>
#include <cstdlib>

#if defined(_WIN32)
static void set_env(const char* name, const char* value) { _putenv_s(name, value); }
#else
static void set_env(const char* name, const char* value) { setenv(name, value, 1); }
#endif

int main() {
    // A missing variable must mean enabled; an explicit "0" is the opt-out experiment switch.
    set_env("NINFER_TEST_GRAPH_CAPABILITY", "");
#if defined(_WIN32)
    _putenv_s("NINFER_TEST_GRAPH_CAPABILITY", "");
#else
    unsetenv("NINFER_TEST_GRAPH_CAPABILITY");
#endif
    if (!graph_feature_enabled("NINFER_TEST_GRAPH_CAPABILITY")) {
        std::fprintf(stderr, "FAIL: absent graph capability is not default-on\n");
        return 1;
    }
    set_env("NINFER_TEST_GRAPH_CAPABILITY", "1");
    if (!graph_feature_enabled("NINFER_TEST_GRAPH_CAPABILITY")) {
        std::fprintf(stderr, "FAIL: explicit 1 must stay enabled\n");
        return 1;
    }
    set_env("NINFER_TEST_GRAPH_CAPABILITY", "0");
    if (graph_feature_enabled("NINFER_TEST_GRAPH_CAPABILITY")) {
        std::fprintf(stderr, "FAIL: explicit 0 must opt out\n");
        return 1;
    }

    // The six device-only placement features and merged MTP Round continue to depend on explicit
    // opt-outs, but no longer on a console/recipe enable list.
    const char* const service[] = {"NINFER_SPEC_GRAPH", "NINFER_CPU_DOORBELL",
                                   "NINFER_CPU_DOORBELL_GRAPH", "NINFER_POOL_ADMIT",
                                   "NINFER_POOL_SEAT", "NINFER_POOL_UPLOAD"};
    for (const char* name : service) {
#if defined(_WIN32)
        _putenv_s(name, "");
#else
        unsetenv(name);
#endif
    }
#if defined(_WIN32)
    _putenv_s("NINFER_MTP_GRAPH_ROUND", "");
#else
    unsetenv("NINFER_MTP_GRAPH_ROUND");
#endif
    if (!spec_verify_device_env_ready()) {
        std::fprintf(stderr, "FAIL: verify placement service is not default-on\n");
        return 1;
    }
    if (!ninfer::models::text_arch::execution::mtp_round_graph_enabled()) {
        std::fprintf(stderr, "FAIL: MTP Round graph is not default-on\n");
        return 1;
    }
    std::printf("layer capture defaults: ok\n");
    return 0;
}
