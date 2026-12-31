// Host integration test for task-69: LOOP auto-discovery / explicit adapter env defaults for the
// QSA index planes. The stock auto-loaded adapter starts in T=1 bypass, so the unified recipe's
// Device leaf-index default must survive discovery; only an explicit T>=2 startup requests the
// mapped-host leaf/coarse planes that pay for the full-KV graph plan.
//
// Calls the real normalize_engine_options() with a fake artifact directory. NINFER_CONTROLLER_RECIPE=0
// returns from the recipe before any CUDA query and an explicit host_capacity_bytes keeps the
// Host-budget derivation out of the path, so no Device is touched.

#include "runtime/engine/model_instance.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool condition, const char* what) {
    if (condition) { return; }
    std::fprintf(stderr, "FAILED: %s\n", what);
    ++failures;
}

std::optional<std::string> read_env(const char* name) {
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)
#endif
    const char* value = std::getenv(name);
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
    if (value == nullptr || *value == '\0') { return std::nullopt; }
    return std::string(value);
}

void write_env(const char* name, const char* value) {
#if defined(_WIN32)
    (void)_putenv_s(name, value);
#else
    (void)setenv(name, value, 1);
#endif
}

void clear_env(const char* name) {
#if defined(_WIN32)
    (void)_putenv_s(name, "");
#else
    (void)unsetenv(name);
#endif
}

const char* kEnvNames[] = {
    "NINFER_CONTROLLER_RECIPE", "NINFER_LOOP_ADAPTER", "NINFER_LOOP_BYPASS",
    "NINFER_LOOP_PASSES", "NINFER_LOOP_DEFAULT_PASSES", "NINFER_LOOP_MAX_PASSES",
    "NINFER_LOOP_AUTOLOAD", "NINFER_QSA_INDEX_LEAF_HOST", "NINFER_QSA_INDEX_COARSE_HOST",
};

void reset_env() {
    for (const char* name : kEnvNames) { clear_env(name); }
    write_env("NINFER_CONTROLLER_RECIPE", "0");
}

bool env_is(const char* name, const char* expected) {
    const auto value = read_env(name);
    return value.has_value() && *value == expected;
}

bool env_unset(const char* name) {
    return !read_env(name).has_value();
}

struct LoopFixture {
    std::filesystem::path root;
    std::filesystem::path artifact_file;
    std::filesystem::path loop_file;

    LoopFixture() {
        root = std::filesystem::temp_directory_path() / "ninfer_task69_loop_index_placement";
        std::error_code ec;
        std::filesystem::remove_all(root, ec);
        const auto artifact_dir = root / "qwen4_35b_a3b_q4native";
        std::filesystem::create_directories(artifact_dir / "looped");
        artifact_file = artifact_dir / "model.safetensors";
        loop_file = artifact_dir / "looped" / "qwen4_35b_a3b_looped.safetensors";
        std::ofstream(loop_file.string(), std::ios::binary).close();
    }
    ~LoopFixture() {
        std::error_code ec;
        std::filesystem::remove_all(root, ec);
    }
};

ninfer::EngineOptions base_options(const LoopFixture& fixture) {
    ninfer::EngineOptions options;
    options.artifact_path = fixture.artifact_file;
    options.purpose = ninfer::EnginePurpose::Generation;
    options.max_concurrency = 1;
    options.max_context = 4096;
    options.context_cache.host_capacity_bytes = std::size_t{0};
    return options;
}

} // namespace

int main() {
    const LoopFixture fixture;

    // 1. Auto-discovered adapter, stock startup: BYPASS=1 / DEFAULT_PASSES=1 resolves to T=1, so
    // discovery must not move the QSA index planes to host.
    reset_env();
    (void)ninfer::runtime::normalize_engine_options(base_options(fixture));
    check(!read_env("NINFER_LOOP_ADAPTER").value_or("").empty(),
          "auto-discovery finds the sibling looped artifact");
    check(env_is("NINFER_LOOP_BYPASS", "1"), "auto-discovery defaults to stock T=1 bypass");
    check(env_is("NINFER_LOOP_DEFAULT_PASSES", "1"), "auto-discovery defaults the depth to T=1");
    check(env_unset("NINFER_QSA_INDEX_LEAF_HOST"),
          "stock T=1 auto-discovery leaves the leaf index placement to the recipe (device)");
    check(env_unset("NINFER_QSA_INDEX_COARSE_HOST"),
          "stock T=1 auto-discovery leaves the coarse index placement at device");

    // 2. Operator explicitly asks for a looped startup: mapped-host leaf+coarse as the T>=2
    // full-KV graph plan expects.
    reset_env();
    write_env("NINFER_LOOP_BYPASS", "0");
    write_env("NINFER_LOOP_DEFAULT_PASSES", "2");
    (void)ninfer::runtime::normalize_engine_options(base_options(fixture));
    check(env_is("NINFER_LOOP_BYPASS", "0") && env_is("NINFER_LOOP_DEFAULT_PASSES", "2"),
          "explicit T>=2 loop depth survives auto-discovery");
    check(env_is("NINFER_QSA_INDEX_LEAF_HOST", "1") &&
              env_is("NINFER_QSA_INDEX_COARSE_HOST", "1"),
          "explicit T>=2 auto-discovered startup requests mapped-host index planes");

    // 3. An explicit operator index placement wins over the T>=2 host default.
    reset_env();
    write_env("NINFER_LOOP_BYPASS", "0");
    write_env("NINFER_LOOP_DEFAULT_PASSES", "2");
    write_env("NINFER_QSA_INDEX_LEAF_HOST", "0");
    (void)ninfer::runtime::normalize_engine_options(base_options(fixture));
    check(env_is("NINFER_QSA_INDEX_LEAF_HOST", "0"),
          "explicit NINFER_QSA_INDEX_LEAF_HOST=0 wins over the T>=2 host default");
    check(env_is("NINFER_QSA_INDEX_COARSE_HOST", "1"),
          "the coarse host default is still applied at T>=2 when unset");

    // 4. Explicit adapter (no discovery): the startup depth defaults to NINFER_LOOP_PASSES (>=2)
    // with no bypass, so it requests the mapped-host index planes.
    reset_env();
    write_env("NINFER_LOOP_ADAPTER", fixture.loop_file.string().c_str());
    (void)ninfer::runtime::normalize_engine_options(base_options(fixture));
    check(env_is("NINFER_LOOP_ADAPTER", fixture.loop_file.string().c_str()),
          "explicit adapter env is preserved");
    check(env_unset("NINFER_LOOP_BYPASS"),
          "explicit adapter without BYPASS does not get the auto-discovery bypass default");
    check(env_is("NINFER_QSA_INDEX_LEAF_HOST", "1") &&
              env_is("NINFER_QSA_INDEX_COARSE_HOST", "1"),
          "explicit looped adapter startup requests mapped-host index planes");

    // 5. Explicit adapter pinned to stock T=1 by bypass: keep the recipe's device index.
    reset_env();
    write_env("NINFER_LOOP_ADAPTER", fixture.loop_file.string().c_str());
    write_env("NINFER_LOOP_BYPASS", "1");
    (void)ninfer::runtime::normalize_engine_options(base_options(fixture));
    check(env_unset("NINFER_QSA_INDEX_LEAF_HOST") &&
              env_unset("NINFER_QSA_INDEX_COARSE_HOST"),
          "explicit adapter in T=1 bypass does not request mapped-host index planes");

    // 6. Explicit adapter with DEFAULT_PASSES=1 (no bypass): still T=1, device index.
    reset_env();
    write_env("NINFER_LOOP_ADAPTER", fixture.loop_file.string().c_str());
    write_env("NINFER_LOOP_DEFAULT_PASSES", "1");
    (void)ninfer::runtime::normalize_engine_options(base_options(fixture));
    check(env_unset("NINFER_QSA_INDEX_LEAF_HOST") &&
              env_unset("NINFER_QSA_INDEX_COARSE_HOST"),
          "explicit adapter with DEFAULT_PASSES=1 does not request mapped-host index planes");

    // 7. Auto-load disabled: no adapter, no host index request.
    reset_env();
    write_env("NINFER_LOOP_AUTOLOAD", "0");
    (void)ninfer::runtime::normalize_engine_options(base_options(fixture));
    check(env_unset("NINFER_LOOP_ADAPTER"), "NINFER_LOOP_AUTOLOAD=0 skips discovery");
    check(env_unset("NINFER_QSA_INDEX_LEAF_HOST") &&
              env_unset("NINFER_QSA_INDEX_COARSE_HOST"),
          "NINFER_LOOP_AUTOLOAD=0 does not request mapped-host index planes");

    if (failures == 0) {
        std::printf("loop index placement: ok\n");
        return 0;
    }
    std::fprintf(stderr, "loop index placement: %d failure(s)\n", failures);
    return 1;
}
