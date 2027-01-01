// Host gate for T16 task-78: NINFER_DF2_TREE16_SINK opt-in switch and the log_z_tail plumbing
// contract shared by PackDrafter::select_tree16 and ops::linear_topk (task-79).
//
// Pure host code, no GPU/model: the runtime tail-sink numerical effect is covered by GPU A/B
// (NINFER_DF2_TREE16_SINK=0 vs 1, NINFER_DF2_TREE16_PROBE=1). This test pins:
//   * the switch defaults to OFF and only explicit truthy values enable it (0/false/off/no and
//     unset/empty stay off), so the default behavior is exactly the pre-task-78 p_in_top=1 path;
//   * PackDrafter::select_tree16's trailing parameter is `const float* log_z_tail` (default
//     nullptr, old calls unchanged), i.e. the selector receives an FP32 [k] tail partition in the
//     same column order as unary_scores;
//   * both ops::linear_topk overloads accept an optional trailing `Tensor* log_z_tail = nullptr`
//     (the producer side added by task-79).
//
// Build and run from the repository root:
//   g++ -std=c++20 -O2 -Wall -Wextra -I include -I src -I src/ops/dflash2 \
//       -I "%CUDA_PATH%/include" tests/ops/dflash2/test_tree16_tail_sink.cpp \
//       -o tree16_tail_sink_test
//   ./tree16_tail_sink_test
#include "ninfer/ops/linear_topk.h"
#include "ops/dflash2/pack_drafter.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <type_traits>

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}

using SelectTree16Fn = bool (ninfer::dflash2::PackDrafter::*)(
    const float*, const std::int32_t*, int, const std::int32_t*, int, cudaStream_t, std::string&,
    bool, strata::spec::Df2Tree16CalParams, const float*);
static_assert(std::is_same_v<decltype(&ninfer::dflash2::PackDrafter::select_tree16),
                             SelectTree16Fn>,
              "PackDrafter::select_tree16 must end with const float* log_z_tail");

using LinearTopkFullFn = void (*)(const ninfer::Tensor&, const ninfer::Weight&, std::int32_t,
                                  ninfer::Tensor&, ninfer::Tensor&, ninfer::WorkspaceArena&,
                                  cudaStream_t, ninfer::Tensor*);
using LinearTopkMappedFn = void (*)(const ninfer::Tensor&, const ninfer::Weight&,
                                    const ninfer::Tensor&, ninfer::Tensor&, ninfer::Tensor&,
                                    ninfer::WorkspaceArena&, cudaStream_t, ninfer::Tensor*);
static_assert(
    std::is_same_v<decltype(static_cast<LinearTopkFullFn>(&ninfer::ops::linear_topk)),
                   LinearTopkFullFn>,
    "ops::linear_topk(full head) must end with Tensor* log_z_tail = nullptr");
static_assert(
    std::is_same_v<decltype(static_cast<LinearTopkMappedFn>(&ninfer::ops::linear_topk)),
                   LinearTopkMappedFn>,
    "ops::linear_topk(mapped head) must end with Tensor* log_z_tail = nullptr");

void set_env(const char* value) {
#if defined(_WIN32)
    _putenv_s("NINFER_DF2_TREE16_SINK", value == nullptr ? "" : value);
#else
    if (value == nullptr || *value == '\0') {
        unsetenv("NINFER_DF2_TREE16_SINK");
    } else {
        setenv("NINFER_DF2_TREE16_SINK", value, 1);
    }
#endif
}

void test_value_parsing() {
    using ninfer::dflash2::tree16_tail_sink_value_enabled;
    check(!tree16_tail_sink_value_enabled(nullptr), "unset/null -> off");
    check(!tree16_tail_sink_value_enabled(""), "empty -> off");
    check(!tree16_tail_sink_value_enabled("0"), "0 -> off");
    check(!tree16_tail_sink_value_enabled("false"), "false -> off");
    check(!tree16_tail_sink_value_enabled("FALSE"), "FALSE -> off");
    check(!tree16_tail_sink_value_enabled("off"), "off -> off");
    check(!tree16_tail_sink_value_enabled("Off"), "Off -> off");
    check(!tree16_tail_sink_value_enabled("no"), "no -> off");
    check(!tree16_tail_sink_value_enabled("NO"), "NO -> off");
    check(tree16_tail_sink_value_enabled("1"), "1 -> on");
    check(tree16_tail_sink_value_enabled("true"), "true -> on");
    check(tree16_tail_sink_value_enabled("on"), "on -> on");
    check(tree16_tail_sink_value_enabled("yes"), "yes -> on");
}

void test_env_lookup() {
    using ninfer::dflash2::tree16_tail_sink_env_enabled;
    set_env("");
    check(!tree16_tail_sink_env_enabled(), "env unset/empty -> off (default)");
    set_env("1");
    check(tree16_tail_sink_env_enabled(), "env=1 -> on");
    set_env("0");
    check(!tree16_tail_sink_env_enabled(), "env=0 -> off");
    set_env("off");
    check(!tree16_tail_sink_env_enabled(), "env=off -> off");
    set_env("");
}

} // namespace

int main() {
    test_value_parsing();
    test_env_lookup();
    if (failures != 0) {
        std::fprintf(stderr, "tree16_tail_sink_test: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("tree16_tail_sink_test: OK (env switch default-off + select_tree16/linear_topk "
                "log_z_tail plumbing types)\n");
    return 0;
}
