// Host-only checks for GET /control/state.runtime's JSON shape and slot arithmetic. The live
// handler fills RuntimeControlObservation from the Engine; this test pins the contract without
// loading a model or touching a Device.

#include "serve/control.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

using namespace ninfer::serve;

namespace {

int failures = 0;

void check(bool pass, const char* message) {
    if (!pass) {
        std::cerr << message << '\n';
        ++failures;
    }
}

const std::vector<std::string> kRuntimeKeys{
    "configured_concurrency",       "running_requests",
    "prefilling_requests",          "decode_ready_requests",
    "waiting_requests",             "available_concurrency_slots",
    "state_image_active_base_slots", "state_image_max_base_slots",
    "expert_pool_mib",              "qsa_stream_enabled",
    "qsa_stream_slots",             "qsa_stream_window_blocks",
    "free_mib",                     "wddm_active",
};

void check_numeric(const nlohmann::json& state, const char* key) {
    check(state.contains(key) && state.at(key).is_number(),
          "runtime gauge must be a JSON number with the exact expected name");
}

void check_boolean(const nlohmann::json& state, const char* key) {
    check(state.contains(key) && state.at(key).is_boolean(),
          "runtime flag must be a JSON boolean with the exact expected name");
}

void check_exact_keys(const nlohmann::json& state) {
    check(state.is_object() && state.size() == kRuntimeKeys.size(),
          "runtime must be an object with exactly the documented fields");
    std::vector<std::string> keys;
    keys.reserve(state.size());
    for (const auto& item : state.items()) { keys.push_back(item.key()); }
    std::sort(keys.begin(), keys.end());
    std::vector<std::string> expected = kRuntimeKeys;
    std::sort(expected.begin(), expected.end());
    check(keys == expected, "runtime JSON field names changed");
}

void test_populated_state() {
    RuntimeControlObservation observation;
    observation.configured_concurrency         = 4;
    observation.running_requests               = 2;
    observation.prefilling_requests            = 1;
    observation.decode_ready_requests          = 1;
    observation.waiting_requests               = 7;
    observation.state_image_active_base_slots  = 2;
    observation.state_image_max_base_slots     = 4;
    observation.expert_pool_capacity_bytes     = 14000ULL * 1048576ULL;
    observation.qsa_stream_enabled             = true;
    observation.qsa_stream_slots               = 96;
    observation.qsa_stream_window_blocks       = 2048;
    observation.wddm_free_mib                  = 8123.5;
    observation.wddm_active                    = true;

    const nlohmann::json state = runtime_control_json(observation);
    check_exact_keys(state);
    for (const char* key : {"configured_concurrency", "running_requests", "prefilling_requests",
                            "decode_ready_requests", "waiting_requests",
                            "available_concurrency_slots", "state_image_active_base_slots",
                            "state_image_max_base_slots", "expert_pool_mib", "qsa_stream_slots",
                            "qsa_stream_window_blocks", "free_mib"}) {
        check_numeric(state, key);
    }
    check_boolean(state, "qsa_stream_enabled");
    check_boolean(state, "wddm_active");

    check(state.at("configured_concurrency") == 4, "configured concurrency must be the max C");
    check(state.at("running_requests") == 2 && state.at("prefilling_requests") == 1 &&
              state.at("decode_ready_requests") == 1 && state.at("waiting_requests") == 7,
          "runtime counters must carry the RuntimeStats values unchanged");
    check(state.at("available_concurrency_slots") == 2,
          "available slots must be configured minus running; waiting is reported separately");
    check(state.at("state_image_active_base_slots") == 2 &&
              state.at("state_image_max_base_slots") == 4,
          "state image base slots must carry the active and max values");
    check(state.at("expert_pool_mib").get<double>() == 14000.0,
          "expert pool must convert capacity bytes to MiB");
    check(state.at("qsa_stream_enabled") == true && state.at("qsa_stream_slots") == 96 &&
              state.at("qsa_stream_window_blocks") == 2048,
          "QSA stream gauges must carry the live capacity view");
    check(state.at("free_mib").get<double>() == 8123.5 && state.at("wddm_active") == true,
          "WDDM gauges must be exposed alongside the concurrency counters");
}

void test_available_slots() {
    RuntimeControlObservation observation;
    observation.configured_concurrency = 4;

    observation.running_requests = 0;
    observation.waiting_requests = 100;
    check(runtime_control_json(observation).at("available_concurrency_slots") == 4,
          "waiting requests must not consume available running slots");

    observation.running_requests = 4;
    observation.waiting_requests = 0;
    check(runtime_control_json(observation).at("available_concurrency_slots") == 0,
          "a fully occupied lane budget has no available slots");

    observation.running_requests = 9;
    check(runtime_control_json(observation).at("available_concurrency_slots") == 0,
          "over-subscribed gauges must clamp available slots to zero");
}

void test_disabled_and_empty_state() {
    const nlohmann::json state = runtime_control_json(RuntimeControlObservation{});
    check_exact_keys(state);
    for (const char* key : {"configured_concurrency", "running_requests", "prefilling_requests",
                            "decode_ready_requests", "waiting_requests",
                            "available_concurrency_slots", "state_image_active_base_slots",
                            "state_image_max_base_slots", "expert_pool_mib", "qsa_stream_slots",
                            "qsa_stream_window_blocks", "free_mib"}) {
        check_numeric(state, key);
    }
    check_boolean(state, "qsa_stream_enabled");
    check_boolean(state, "wddm_active");
    check(state.at("configured_concurrency") == 0 && state.at("available_concurrency_slots") == 0,
          "an empty observation must not invent slots");
    check(state.at("expert_pool_mib").get<double>() == 0.0,
          "a model without an expert pool reports zero MiB");
    check(state.at("free_mib").get<double>() == -1.0 && state.at("wddm_active") == false,
          "an unsampled WDDM governor uses the existing -1.0 sentinel and inactive flag");
    check(state.at("qsa_stream_enabled") == false && state.at("qsa_stream_slots") == 0 &&
              state.at("qsa_stream_window_blocks") == 0,
          "a disabled QSA stream reports zero capacities");
}

void test_fractional_pool_size() {
    RuntimeControlObservation observation;
    observation.expert_pool_capacity_bytes = 3ULL * 1048576ULL / 2ULL;
    check(runtime_control_json(observation).at("expert_pool_mib").get<double>() == 1.5,
          "expert pool MiB must keep fractional capacity");
}

} // namespace

int main() {
    test_populated_state();
    test_available_slots();
    test_disabled_and_empty_state();
    test_fractional_pool_size();
    if (failures == 0) { std::cout << "ok\n"; }
    return failures == 0 ? 0 : 1;
}
