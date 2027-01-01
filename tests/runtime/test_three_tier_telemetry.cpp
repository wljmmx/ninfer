// Host-only checks for the three-tier telemetry surface:
//   * GET /control/state.tiers JSON shape (serve/control.h tier_state_json)
//   * request_done JSONL additive fields: speculative.draft_ms, memory.kv_in_vram_bytes,
//     memory.copies_declined, cpu_experts, tier_fallback (serve/request_log.cpp)
// No Device, no engine, no pretty-log change is exercised.

#include "serve/control.h"
#include "serve/request_events.h"
#include "serve/request_log.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <cstdio>
#include <string>

namespace {

using Json = nlohmann::json;

int failures = 0;

void check(bool condition, const char* what) {
    if (condition) { return; }
    std::fprintf(stderr, "FAILED: %s\n", what);
    ++failures;
}

bool unobserved_contains(const Json& tiers, const std::string& path) {
    for (const auto& item : tiers.at("unobserved")) {
        if (item.is_string() && item.get<std::string>() == path) { return true; }
    }
    return false;
}

void test_tier_state_shape_and_nulls() {
    const ninfer::serve::TierStateObservation observation;
    const Json tiers = ninfer::serve::tier_state_json(observation);
    for (const char* key : {"vram", "ram", "ssd", "policy", "counters"}) {
        check(tiers.contains(key) && tiers.at(key).is_object(), "tiers section missing");
    }
    check(tiers.contains("unobserved") && tiers.at("unobserved").is_array(),
          "tiers unobserved list missing");
    // Unpublished gauges are JSON null, never a fabricated zero.
    check(tiers.at("vram").at("used_mib").is_null() && tiers.at("vram").at("free_mib").is_null(),
          "vram gauges without an engine source must be null");
    check(tiers.at("ram").at("expert_arena_mib").is_null(),
          "host expert arena without an engine getter must be null");
    check(tiers.at("ssd").at("dir").is_null() && tiers.at("ssd").at("qsa_capacity_mib").is_null(),
          "SSD fields without an engine getter must be null");
    check(tiers.at("counters").at("qsa_slot_misses").is_null(),
          "QSA counters without an engine getter must be null");
    check(unobserved_contains(tiers, "vram.used_mib") && unobserved_contains(tiers, "ssd.dir") &&
              unobserved_contains(tiers, "counters.qsa_slot_misses"),
          "unobserved paths must name the null fields");
    check(tiers.at("vram").at("target_free_mib").is_null() &&
              tiers.at("ram").at("expert_arena_mib").is_null() &&
              tiers.at("counters").at("checkpoint_replica_dropped").is_null(),
          "task-39 fields without an observed source stay null");
    check(tiers.at("vram").at("reserve_mib").is_null() &&
              tiers.at("ram").at("expert_pinned_mib").is_null() &&
              tiers.at("ram").at("expert_pageable_mib").is_null() &&
              tiers.at("counters").at("kv_spill_need").is_null(),
          "task-43 fields without an observed source stay null");
    check(tiers.at("policy").at("mode") == "auto" &&
              tiers.at("policy").at("source") == "controller" &&
              tiers.at("policy").at("repeatable") == false &&
              tiers.at("policy").at("fallbacks").is_array() &&
              tiers.at("policy").at("explicit").is_array(),
          "tiers policy defaults");
    check(tiers.at("policy").at("fallbacks").empty(),
          "no observed fallback event publishes an empty policy.fallbacks array");
}

void test_tier_state_populated() {
    ninfer::serve::TierStateObservation observation;
    observation.vram_free_mib      = 1300.5;
    observation.vram_used_mib      = 20480.0;
    observation.vram_target_free_mib = 1300.0;
    observation.vram_reserve_mib   = 700.0;
    observation.expert_arena_mib   = 19000.0;
    observation.expert_pinned_mib  = 16000.0;
    observation.expert_pageable_mib = 3000.0;
    observation.qsa_slot_table_mib = 80.0;
    observation.qsa_index_host_mib = 3300.0;
    observation.expert_pool_mib    = 12224.0;
    observation.kv_device_mib      = 592.0;
    observation.qsa_slots          = 16384;
    observation.qsa_slot_mib       = 34.0;
    observation.state_images_mib   = 1152.0;
    observation.state_images_logical_mib = 571.0;
    observation.qsa_index_mib      = 1650.0;
    observation.qsa_index_device_mib = 1320.0;
    observation.qsa_table_rows     = 16;
    observation.qsa_active_table_rows = 2;
    observation.workspace_mib      = 512.0;
    observation.graphs_mib         = 256.0;
    observation.host_kv_mib        = 23373.0;
    observation.host_kv_used_mib   = 1024.0;
    observation.qsa_window_mib     = 680.0;
    observation.state_host_mib     = 64.0;
    observation.staging_mib        = 216.0;
    observation.policy_mode        = "stable";
    observation.policy_source      = "repeatable";
    observation.policy_repeatable  = true;
    observation.policy_explicit    = {"NINFER_HEAT_POLICY", "NINFER_PREFETCH"};
    observation.policy_fallbacks   = {"ec_reduced", "kv_device_lowered"};
    observation.kv_restored        = 3;
    observation.kv_fetched_pages   = 3;
    observation.kv_spilled_pages   = 2;
    observation.kv_fetched_bytes   = 196608;
    observation.kv_spilled_bytes   = 131072;
    observation.qsa_slot_misses    = 0;
    observation.qsa_window_hits    = 5;
    observation.qsa_backing_reads  = 7;
    observation.kv_spill_need      = 4;
    observation.kv_spill_freed     = 4096;
    observation.checkpoint_replica_dropped = 2;
    observation.ssd_dir            = "R:/cache";
    observation.ssd_free_mib       = 100000.0;
    observation.ssd_headroom_mib   = 2048.0;

    const Json tiers = ninfer::serve::tier_state_json(observation);
    check(tiers.at("vram").at("free_mib").get<double>() == 1300.5, "vram free mib");
    check(tiers.at("vram").at("used_mib").get<double>() == 20480.0, "vram used mib");
    check(tiers.at("vram").at("target_free_mib").get<double>() == 1300.0,
          "vram target free mib");
    check(tiers.at("vram").at("reserve_mib").get<double>() == 700.0, "vram reserve mib");
    check(tiers.at("vram").at("expert_pool_mib").get<double>() == 12224.0, "expert pool mib");
    check(tiers.at("vram").at("qsa_slots").is_number_integer() &&
              tiers.at("vram").at("qsa_slots").get<std::int64_t>() == 16384,
          "qsa slots integer");
    check(tiers.at("vram").at("state_images_mib").get<double>() == 1152.0 &&
              tiers.at("vram").at("state_images_logical_mib").get<double>() == 571.0,
          "task-102/R3: state_images_mib is mapped (1152) and logical stays separate (571)");
    check(tiers.at("vram").at("qsa_index_mib").get<double>() == 1650.0 &&
              tiers.at("vram").at("qsa_index_device_mib").get<double>() == 1320.0 &&
              tiers.at("vram").at("qsa_table_rows").get<std::int64_t>() == 16 &&
              tiers.at("vram").at("qsa_active_table_rows").get<std::int64_t>() == 2,
          "task-102/R3: qsa index bytes and full/active row counts published");
    check(tiers.at("ram").at("host_kv_mib").get<double>() == 23373.0 &&
              tiers.at("ram").at("expert_arena_mib").get<double>() == 19000.0 &&
              tiers.at("ram").at("expert_pinned_mib").get<double>() == 16000.0 &&
              tiers.at("ram").at("expert_pageable_mib").get<double>() == 3000.0 &&
              tiers.at("ram").at("qsa_slot_table_mib").get<double>() == 80.0 &&
              tiers.at("ram").at("qsa_index_host_mib").get<double>() == 3300.0 &&
              tiers.at("ram").at("qsa_window_mib").get<double>() == 680.0 &&
              tiers.at("ram").at("staging_mib").get<double>() == 216.0,
          "ram gauges");
    check(tiers.at("ssd").at("dir") == "R:/cache" &&
              tiers.at("ssd").at("headroom_mib").get<double>() == 2048.0,
          "ssd gauges");
    check(tiers.at("policy").at("mode") == "stable" &&
              tiers.at("policy").at("source") == "repeatable" &&
              tiers.at("policy").at("repeatable") == true &&
              tiers.at("policy").at("explicit").size() == 2 &&
              tiers.at("policy").at("explicit").at(0) == "NINFER_HEAT_POLICY",
          "policy section");
    check(tiers.at("policy").at("fallbacks").size() == 2 &&
              tiers.at("policy").at("fallbacks").at(0) == "ec_reduced" &&
              tiers.at("policy").at("fallbacks").at(1) == "kv_device_lowered",
          "policy.fallbacks publishes the offered fallback tokens in order");
    check(tiers.at("counters").at("kv_restored").get<std::int64_t>() == 3 &&
              tiers.at("counters").at("kv_fetched_pages").get<std::int64_t>() == 3 &&
              tiers.at("counters").at("kv_spilled_pages").get<std::int64_t>() == 2 &&
              tiers.at("counters").at("kv_fetched_bytes").get<std::int64_t>() == 196608 &&
              tiers.at("counters").at("kv_spilled_bytes").get<std::int64_t>() == 131072,
          "kv counters");
    check(tiers.at("counters").at("qsa_slot_misses").is_number_integer() &&
              tiers.at("counters").at("qsa_slot_misses").get<std::int64_t>() == 0 &&
              tiers.at("counters").at("qsa_window_hits").get<std::int64_t>() == 5 &&
              tiers.at("counters").at("qsa_backing_reads").get<std::int64_t>() == 7 &&
              tiers.at("counters").at("kv_spill_freed").get<std::int64_t>() == 4096 &&
              tiers.at("counters").at("checkpoint_replica_dropped").get<std::int64_t>() == 2,
          "task-39 counters: measured zero and counts");
    check(tiers.at("counters").at("kv_spill_need").get<std::int64_t>() == 4 &&
              tiers.at("counters").at("kv_spill_freed").get<std::int64_t>() == 4096,
          "task-43 counters: spill need events and spilled bytes");
    check(!unobserved_contains(tiers, "vram.free_mib") &&
              !unobserved_contains(tiers, "ram.qsa_window_mib") &&
              !unobserved_contains(tiers, "ssd.dir") &&
              !unobserved_contains(tiers, "ram.expert_arena_mib") &&
              !unobserved_contains(tiers, "counters.qsa_backing_reads") &&
              !unobserved_contains(tiers, "counters.checkpoint_replica_dropped") &&
              !unobserved_contains(tiers, "vram.used_mib") &&
              !unobserved_contains(tiers, "vram.reserve_mib") &&
              !unobserved_contains(tiers, "ram.expert_pinned_mib") &&
              !unobserved_contains(tiers, "ram.expert_pageable_mib") &&
              !unobserved_contains(tiers, "counters.kv_spill_need"),
          "observed fields leave the unobserved list");
    check(unobserved_contains(tiers, "ssd.qsa_capacity_mib") &&
              unobserved_contains(tiers, "ssd.spill_written_mib"),
          "fields with no populated value stay listed as unobserved");
}

void test_request_done_three_tier_fields() {
    ninfer::serve::RequestLogContext context;
    context.id         = 42;
    context.protocol   = "openai-chat";
    context.model      = "test-model";

    ninfer::serve::GenerationOutcome outcome;
    outcome.prompt_tokens     = 128;
    outcome.completion_tokens = 16;
    outcome.finish_reason     = ninfer::FinishReason::OutputLimit;
    outcome.metrics.speculative_backend     = ninfer::SpeculativeBackend::Mtp;
    outcome.metrics.speculative_draft_window = 3;
    outcome.metrics.speculative_rounds       = 10;
    outcome.metrics.speculative_draft_ms     = 12.5;
    outcome.metrics.kv_in_vram_bytes         = 4194304;
    outcome.metrics.copies_declined          = 7;
    outcome.metrics.cpu_experts              = 0;
    outcome.metrics.tier_fallback            = "snapshot_restore";

    const Json done = Json::parse(
        ninfer::serve::format_request_done_json("server-test", 1234, context, outcome));
    check(done.at("schema_version") == ninfer::serve::kRequestLogSchemaVersion &&
              ninfer::serve::kRequestLogSchemaVersion == 27,
          "request log schema version bumped for the additive three-tier fields");
    check(done.at("speculative").at("draft_window") == 3 &&
              done.at("speculative").at("rounds") == 10 &&
              done.at("speculative").at("draft_ms").is_number() &&
              done.at("speculative").at("draft_ms").get<double>() == 12.5,
          "speculative.draft_ms present next to the existing speculative fields");
    check(done.at("memory").at("kv_in_vram_bytes").get<std::uint64_t>() == 4194304 &&
              done.at("memory").at("copies_declined").get<std::uint64_t>() == 7,
          "memory.kv_in_vram_bytes and memory.copies_declined");
    check(done.at("cpu_experts").is_number_integer() &&
              done.at("cpu_experts").get<std::int64_t>() == 0,
          "cpu_experts zero is a real value, not null");
    check(done.at("tier_fallback") == "snapshot_restore", "tier_fallback string");

    // Defaults: unmeasured optional fields stay JSON null; kv_in_vram_bytes is 0 (observed zero
    // when no device KV payload exists); tier_fallback is the "none" token.
    ninfer::serve::GenerationOutcome plain;
    plain.finish_reason = ninfer::FinishReason::OutputLimit;
    const Json plain_done = Json::parse(
        ninfer::serve::format_request_done_json("server-test", 1235, context, plain));
    check(plain_done.at("speculative").at("draft_ms").is_null(),
          "unmeasured speculative.draft_ms is null");
    check(plain_done.at("memory").at("kv_in_vram_bytes").get<std::uint64_t>() == 0,
          "default kv_in_vram_bytes is zero");
    check(plain_done.at("memory").at("copies_declined").is_null(),
          "unmeasured copies_declined is null");
    check(plain_done.at("cpu_experts").is_null(), "unmeasured cpu_experts is null");
    check(plain_done.at("tier_fallback") == "none", "default tier_fallback is none");
}

}  // namespace

int main() {
    test_tier_state_shape_and_nulls();
    test_tier_state_populated();
    test_request_done_three_tier_fields();
    if (failures != 0) {
        std::fprintf(stderr, "test_three_tier_telemetry: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("test_three_tier_telemetry: all checks passed\n");
    return 0;
}
