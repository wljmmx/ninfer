#include "serve/http_server.h"

#include "serve/control.h"
#include "core/controller_recipe.h"
#include "core/expert_heat_policy.h"
#include "core/expert_profile_policy.h"
#include "core/prediction_policy.h"
#include "core/runtime_policy_observation.h"
#include "core/lmcache_policy_state.h"
#include "models/common/text_arch/ple/row_reader.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ninfer::serve {
namespace {
using Json = nlohmann::json;

Json identity(const ServiceObservations& observations) {
    return {{"server_instance_id", observations.instance_id()},
            {"timestamp_unix_ms", std::chrono::duration_cast<std::chrono::milliseconds>(
                                      std::chrono::system_clock::now().time_since_epoch())
                                      .count()}};
}

Json control_payload(const Engine::ControllerControlState& state) {
    return Json{{"ok", true}, {"controller", controller_control_json(state)}};
}

// The controller-owned recipe's live/startup split, visible next to /control/mode. "live" is what
// the worker actually follows now (the scheduler quantum, prefill/decode quota and freeze policy);
// "restart_required" names profile defaults that differ for the current mode but were read into
// startup layout/buffers and therefore have not changed. An operator-set env still wins over the
// profile, so these are profile defaults, not a claim about every env in the process.
std::string_view staging_env_mode() {
    const char* value = std::getenv("NINFER_PREFILL_HOST_STAGE");
    if (value == nullptr || *value == '\0') { return "off"; }
    if (std::string_view(value) == "auto") { return "auto"; }
    return value[0] == '0' ? "off" : "on";
}

// Strata R1/R2 heat-policy observation. The state machine lives on the engine worker and writes the
// process-wide observation at each idle round; this is a read-only snapshot. Fixed/env-locked
// profiles report mode=fixed-profile and enabled=false rather than hiding the panel.
Json strata_json() {
    using namespace ninfer;
    const auto selection = expert_profile_selection();
    const auto cfg = heat_policy::config_from_env();
    const auto obs = strata_heat_observation();
    const auto prediction = prediction_policy_observation();
    const bool enabled = selection.adaptive && cfg.enabled;
    std::string mode;
    std::string reason;
    if (!selection.adaptive) {
        mode = "fixed-profile";
        reason = selection.env_locked
                     ? "hot-set is locked by environment (" +
                           (selection.env_lock_reason.empty() ? std::string("explicit")
                                                              : selection.env_lock_reason) +
                           ")"
                     : "hot-set is fixed by an explicit profile/override";
    } else if (!cfg.enabled) {
        mode = "off";
        reason = "NINFER_HEAT_POLICY=0";
    } else {
        mode = "round-boundary";
        reason = obs.last_action.empty() || obs.last_action == "idle"
                     ? "awaiting first idle window"
                     : ("last_action=" + obs.last_action);
        if (selection.env_locked && selection.policy == "fixed-env") {
            reason = "profile-seeded; " + reason;
        }
    }
    Json out = Json::object();
    out["enabled"] = enabled;
    out["mode"] = mode;
    out["reason"] = reason;
    out["config"] = Json{{"admit_margin", cfg.admit_margin},
                         {"min_heat", cfg.min_heat},
                         {"cooldown_rounds", cfg.cooldown_rounds},
                         {"swap_budget", cfg.configured_swaps},
                         {"decay", cfg.decay},
                         {"prompt_weight", cfg.prompt_weight},
                         {"prompt_max_add", cfg.prompt_max_add}};
    out["round"] = obs.round;
    out["heat_cells"] = obs.heat_cells;
    out["heat_total"] = obs.heat_total;
    out["candidates"] = obs.candidates;
    out["victims"] = obs.victims;
    out["swaps_total"] = obs.swaps_total;
    out["swaps_last"] = obs.swaps_last;
    out["swap_budget_last"] = obs.swap_budget_last;
    out["deferred"] = obs.deferred;
    out["cooldown_protected"] = obs.cooldown_protected;
    out["saturated"] = obs.saturated;
    out["state_lanes"] = obs.state_lanes;
    out["running_peak"] = obs.running_peak;
    out["lanes_source"] = obs.lanes_source;
    out["prompt_warm"] = Json{{"enabled", cfg.prompt_warm},
                              {"samples", obs.prompt_samples},
                              {"layers", obs.prompt_layers},
                              {"applied", obs.prompt_applied}};
    const std::uint64_t region_slots =
        obs.prefetch_region_slots_per_bank != 0
            ? obs.prefetch_region_slots_per_bank
            : static_cast<std::uint64_t>(prediction.prefetch_region_slots);
    out["prefetch"] = Json{{"region_slots_per_bank", region_slots},
                           {"lanes", obs.prefetch_lanes != 0 ? obs.prefetch_lanes
                                                             : prediction.active_lanes},
                           {"decision", prediction.prefetch_decision},
                           {"reason", prediction.prefetch_reason},
                           {"cold_share_estimate", prediction.cold_share_estimate},
                           {"source", prediction.source},
                           {"source_decision", prediction.source_decision},
                           {"source_reason", prediction.source_reason},
                           {"plan_armed", prediction.plan_armed},
                           {"plan_slots_per_bank", prediction.plan_slots_per_bank},
                           {"plan_cutoff_layers", prediction.plan_cutoff_layers},
                           {"plan_delta_per_layer", prediction.plan_delta_per_layer},
                           {"plan_lanes", prediction.plan_lanes},
                           {"plan_reason", prediction.plan_reason},
                           {"routes", obs.prefetch_routes},
                           {"hits", obs.prefetch_hits},
                           {"hit_rate", obs.prefetch_hit_rate}};
    out["ring"] = Json{{"pred_ring_armed", obs.pred_ring_armed},
                       {"ring_slots", obs.ring_slots},
                       {"depth", obs.ring_depth},
                       {"pred_ring_decision", prediction.pred_ring_decision},
                       {"pred_ring_reason", prediction.pred_ring_reason},
                       {"expert_ring_decision", prediction.expert_ring_decision},
                       {"expert_ring_reason", prediction.expert_ring_reason},
                       {"device_admit_ring_decision", prediction.device_admit_ring_decision},
                       {"device_admit_ring_reason", prediction.device_admit_ring_reason},
                       {"ring2_decision", prediction.ring2_decision},
                       {"ring2_reason", prediction.ring2_reason}};
    out["upload"] = Json{{"pool_mib", obs.upload_pool_mib},
                         {"uploads", obs.uploads},
                         {"fill_ahead_outstanding", obs.fill_ahead_outstanding},
                         {"async_upload", obs.async_upload}};
    out["fallback"] = obs.fallback;
    out["fallback_reason"] = obs.fallback_reason;
    out["last_action"] = obs.last_action;
    out["last_action_ms"] = obs.last_action_ms;
    out["last_round_ms"] = obs.last_round_ms;
    return out;
}

// Prefill host staging: the arena is allocated lazily on the first wide prefill layer and stays
// resident; this reports its budget/observations. The free-VRAM reserve and process-wide budget
// are the safety valve that makes the console/recipe default safe to turn on.
Json staging_json() {
    using namespace ninfer;
    const auto obs = prefill_stage_observation();
    const std::string env(staging_env_mode());
    std::string status = obs.status;
    std::string reason = obs.reason;
    if (env == "off") {
        status = "disabled";
        if (reason.empty()) reason = "NINFER_PREFILL_HOST_STAGE is off";
    } else if (status.empty() || status == "disabled") {
        status = "active";
        reason = "enabled; awaiting first wide prefill layer";
    }
    const bool enabled = env != "off" && status != "refused" && status != "budget-denied";
    const double arena_mib = static_cast<double>(obs.arena_bytes) / 1048576.0;
    const double peak_mib = static_cast<double>(obs.peak_arena_bytes) / 1048576.0;
    Json out = Json::object();
    out["env"] = env;
    out["enabled"] = enabled;
    out["status"] = status;
    out["reason"] = reason;
    out["arena_bytes"] = obs.arena_bytes;
    out["arena_mib"] = arena_mib;
    out["peak_arena_mib"] = peak_mib;
    out["staged_bytes_total"] = obs.staged_bytes_total;
    out["staged_experts_total"] = obs.staged_experts_total;
    out["layers"] = obs.layers;
    out["copies"] = obs.copies;
    out["refused"] = obs.refused;
    out["budget_denied"] = obs.budget_denied;
    out["last_bytes"] = obs.last_bytes;
    out["last_experts"] = obs.last_experts;
    out["budget_mib"] = obs.budget_bytes >> 20;
    out["reserve_mib"] = obs.reserve_mib;
    return out;
}

Json hot_set_json() {
    using namespace ninfer;
    const auto hot_set = expert_profile_selection();
    Json out = Json{
        {"policy", hot_set.policy}, {"variant", hot_set.variant},
        {"bucket", hot_set.bucket}, {"kv_dtype", hot_set.kv_dtype},
        {"mode", hot_set.mode}, {"profile", hot_set.profile},
        {"key", hot_set.key}, {"reason", hot_set.reason},
        {"fallback", hot_set.fallback}, {"adaptive", hot_set.adaptive},
        {"phase", hot_set.phase}, {"coverage", hot_set.coverage},
        {"baseline_coverage", hot_set.baseline_coverage},
        {"confidence", hot_set.confidence}, {"low_windows", hot_set.low_windows},
        {"generation", hot_set.generation}, {"switches", hot_set.switches},
        {"route_samples", hot_set.route_samples},
        {"last_switch_ms", hot_set.last_switch_ms},
        {"pending", hot_set.pending}, {"pending_action", hot_set.pending_action},
        {"applied", hot_set.applied}, {"profiles", hot_set.available_profiles},
        {"env_locked", hot_set.env_locked}, {"env_lock_reason", hot_set.env_lock_reason}};
    out["strata"] = strata_json();
    out["staging"] = staging_json();
    return out;
}

Json recipe_control_json(const Engine::ControllerControlState& control) {
    using namespace ninfer;
    Json out = Json::object();
    out["hot_set"] = hot_set_json();
    // True when the engine's default dynamic bootstrap/learning/profiled hot-set state machine
    // owns placement (no explicit NINFER_EXPERT_PROFILE / POLICY / ADAPTIVE lock). The unified
    // recipe never sets those envs; the legacy console-tuned preset's fixed profile shows false.
    out["dynamic"] = expert_profile_selection().adaptive;
    // Task-35 L0/L1: observable LMCache controller auto policy and fallback reason. Present even
    // when the recipe gate is off; LMCache is a serving accelerator, not recipe-gated.
    {
        const auto lmc = ninfer::lmcache_policy_state_get();
        out["lmcache"] = Json{
            {"compiled", lmc.compiled}, {"policy", lmc.policy},
            {"auto_detect", lmc.auto_detect}, {"available", lmc.available},
            {"attached", lmc.attached}, {"endpoint", lmc.endpoint},
            {"mode", lmc.mode}, {"selection_reason", lmc.selection_reason},
            {"last_error", lmc.last_error}, {"fallback", lmc.fallback},
            {"tier_ple_requested", lmc.tier_ple_requested},
            {"tier_ple_effective", lmc.tier_ple_effective},
            {"tier_ple_basis", lmc.tier_ple_basis},
            {"t2_supported", lmc.t2_supported}, {"t2_support", lmc.t2_support},
            {"cache_salt", lmc.cache_salt}};
    }
    // Controller auto selection of the PLE persistent row cache layout (task-24): the automatic
    // default is the 8-way true-LRU set (bit-exact; the same budget holds +11.1% rows); the env
    // NINFER_PLE_ROW_LRU is an explicit override/opt-out only and is reflected in `selection`.
    // Read from the last RowReader actually constructed, so this is what the engine uses.
    {
        using namespace ninfer::models::text_arch::ple_detail;
        const auto decision = ple_row_cache_last_decision();
        if (!decision.constructed) {
            out["ple_row_cache"] = Json{{"mode", "unselected"},
                                        {"selection", "auto"},
                                        {"constructed", false},
                                        {"reason", "no PLE row cache has been constructed"}};
        } else {
            out["ple_row_cache"] =
                Json{{"mode", ple_row_cache_layout_name(decision.layout)},
                     {"selection", ple_row_cache_selection_name(decision.selection)},
                     {"ways", decision.ways},
                     {"sets", decision.sets},
                     {"rows_capacity", decision.rows_capacity},
                     {"cache_bytes", decision.cache_bytes},
                     {"constructed", true},
                     {"reason", ple_row_cache_reason(decision.selection)}};
        }
    }
    // Unified gate (2026-12-26): unset -> q4native default; explicit 0 -> off; explicit non-zero
    // -> old all-variants path. Report the env source separately from the effective scene gate.
    const auto gate = controller_recipe_gate();
    const auto startup = controller_recipe_startup();
    const bool unified =
        gate != ControllerRecipeGate::Off && startup.variant == ControllerRecipeVariant::Q4Native;
    const bool enabled =
        gate == ControllerRecipeGate::On ||
        (gate == ControllerRecipeGate::Default &&
         startup.variant == ControllerRecipeVariant::Q4Native);
    out["gate"] = controller_recipe_gate_name(gate);
    out["default_enabled"] = gate == ControllerRecipeGate::Default;
    out["unified"] = unified;
    out["enabled"] = enabled;
    if (!enabled) { return out; }

    out["applied"] = startup.applied;
    out["recognized"] = startup.recognized;
    out["variant"] = controller_recipe_variant_name(startup.variant);
    if (!startup.applied) {
        out["detail"] =
            "recipe gate is active but no eligible q4native/precision/e2 262k C1/2/4/8 "
            "generation engine was constructed (short contexts record variant recognition "
            "without applying profile defaults)";
        return out;
    }

    const ControllerMode active = controller_mode();
    const auto startup_profile = controller_recipe_startup_profile(startup);
    auto active_profile =
        controller_recipe_profile_for(startup.variant, active, startup.concurrency);
    active_profile.mtp_backend = startup.mtp_backend;
    // The startup auto-safe geometry is a device-headroom choice, not a mode default. Re-derive
    // the same q4native tier for the active mode so a mode switch does not report geometry as
    // restart-required while stable (which already owns the low geometry) is left alone.
    if (startup.auto_safe && startup.variant == ControllerRecipeVariant::Q4Native &&
        active != ControllerMode::Stable) {
        active_profile =
            controller_recipe_apply_auto_safe(active_profile, startup.auto_safe_tier);
    }
    active_profile =
        controller_recipe_with_loop_capture(active_profile, startup.loop_runtime_requested);
    const auto residency = controller_residency_policy(active);
    std::uint32_t live_quantum = active_profile.lane_quantum;
    if (const char* text = std::getenv("NINFER_PREFILL_LANE_QUANTUM");
        text != nullptr && *text != '\0') {
        // Same parse the scheduler uses for the explicit operator override.
        const long parsed = std::strtol(text, nullptr, 10);
        live_quantum = parsed > 0 ? static_cast<std::uint32_t>(std::min<long>(parsed, 1L << 20))
                                  : 1U;
    }

    out["profile"] = startup_profile.name;
    out["family_policy"] = startup_profile.family_policy;
    out["auto_safe"] = startup.auto_safe;
    out["auto_safe_tier"] =
        controller_recipe_auto_safe_tier_name(startup.auto_safe_tier);
    out["auto_safe_heavy"] = startup.auto_safe_heavy;
    out["auto_safe_free_mib"] =
        startup.auto_safe_free_mib >= 0.0f
            ? Json(startup.auto_safe_free_mib)
            : Json(nullptr);
    out["mtp_backend"] = startup.mtp_backend;
    out["loop_runtime_requested"] = startup.loop_runtime_requested;
    out["loop_capture_override"] = startup_profile.loop_capture_override;
    out["prefill_chunk"] = startup_profile.prefill_chunk;
    out["concurrency"] = startup.concurrency;
    out["max_context"] = startup.max_context;
    out["startup_mode"] = controller_mode_name(startup.mode);
    out["active_mode"] = controller_mode_name(active);
    out["live"] = Json{
        {"prefill_lane_quantum", live_quantum},
        {"decode_turns_per_prefill", residency.decode_turns_per_prefill},
        {"prefill_decode_order", prefill_decode_order_name(residency.prefill_decode_order)},
        {"freeze_after", control.freeze_after},
        {"freeze_armed", control.freeze_armed}};

    const auto startup_env = controller_recipe_env_defaults(startup_profile);
    const auto active_env = controller_recipe_env_defaults(active_profile);
    Json startup_json = Json::object();
    for (const auto& [name, value] : startup_env) { startup_json[name] = value; }
    out["startup_env_defaults"] = std::move(startup_json);

    std::vector<std::string> restart_required;
    const auto active_value = [&active_env](const std::string& name) -> const std::string* {
        for (const auto& [key, value] : active_env) {
            if (key == name) return &value;
        }
        return nullptr;
    };
    for (const auto& [name, value] : startup_env) {
        const std::string* next = active_value(name);
        if (next == nullptr || *next != value) restart_required.push_back(name);
    }
    for (const auto& [name, value] : active_env) {
        (void)value;
        const bool in_startup = std::any_of(
            startup_env.begin(), startup_env.end(),
            [&name](const auto& item) { return item.first == name; });
        if (!in_startup) restart_required.push_back(name);
    }
    if (startup_profile.prefill_chunk != active_profile.prefill_chunk) {
        restart_required.emplace_back("NINFER_PREFILL_CHUNK (option)");
    }
    out["restart_required"] = restart_required;
    out["note"] =
        "live follows the worker mode; restart_required lists startup-scoped profile defaults "
        "for the active mode; explicit operator NINFER_* env values always win";
    return out;
}

void write_control_error(httplib::Response& res, int status, std::string_view error,
                         std::string_view detail = {}) {
    Json body{{"ok", false}, {"error", std::string(error)}};
    if (!detail.empty()) { body["detail"] = std::string(detail); }
    res.status = status;
    res.set_content(body.dump(), "application/json");
}

// A control write is acknowledged only with the state the worker actually holds. A busy engine
// parks the write and applies it at its next scheduling point; that case keeps ok=true (the
// write is real and will land) but carries detail="queued ..." so a caller can tell the two
// apart instead of reading a value nobody applied yet.
int status_for(const Engine::ControllerControlState& state) {
    return state.detail.rfind("queued", 0) == 0 ? 202 : 200;
}

Json loop_control_json(const Engine::LoopControlState& state) {
    return Json{{"loaded", state.loaded},
                {"bypass", state.bypass},
                {"passes", state.passes},
                {"active_passes", state.active_passes},
                {"default_passes", state.default_passes},
                {"max_passes", state.max_passes},
                {"mode", state.mode},
                {"available_passes", state.available_passes}};
}
} // namespace

Json controller_control_json(const Engine::ControllerControlState& state) {
    return Json{{"mode", state.mode},
                {"requested_mode", state.requested_mode},
                {"live", state.live},
                {"mode_live", state.mode_live},
                {"sequence", state.sequence},
                {"detail", state.detail},
                {"freeze",
                 Json{{"after", state.freeze_after},
                      {"reselect_after", state.freeze_reselect},
                      {"thaw_on_request", state.freeze_thaw_on_request},
                      {"armed", state.freeze_armed},
                      {"frozen", state.frozen},
                      {"banks", state.freeze_banks}}},
                {"wddm_governor",
                 Json{{"enabled", state.wddm_governor_enabled},
                      {"active", state.wddm_governor_active},
                      {"free_mib", state.wddm_free_mib},
                      {"pool_shrinks", state.wddm_pool_shrinks},
                      {"recovery_pending", state.wddm_recovery_pending},
                      {"pool_restores", state.wddm_pool_restores},
                      {"qsa_restores", state.wddm_qsa_restores},
                      {"graph_restores", state.wddm_graph_restores}}}};
}

Json runtime_control_json(const RuntimeControlObservation& observation) {
    // Admission availability is the configured lane budget minus the requests that actually
    // occupy a running lane (running includes prefilling and decode-ready). Waiting requests are
    // queued separately and do not consume a slot; over-subscription clamps to zero.
    const std::uint32_t available_concurrency_slots =
        observation.running_requests < observation.configured_concurrency
            ? observation.configured_concurrency - observation.running_requests
            : 0U;
    return Json{
        {"configured_concurrency", observation.configured_concurrency},
        {"running_requests", observation.running_requests},
        {"prefilling_requests", observation.prefilling_requests},
        {"decode_ready_requests", observation.decode_ready_requests},
        {"waiting_requests", observation.waiting_requests},
        {"available_concurrency_slots", available_concurrency_slots},
        {"state_image_active_base_slots", observation.state_image_active_base_slots},
        {"state_image_max_base_slots", observation.state_image_max_base_slots},
        {"expert_pool_mib",
         static_cast<double>(observation.expert_pool_capacity_bytes) / 1048576.0},
        {"qsa_stream_enabled", observation.qsa_stream_enabled},
        {"qsa_stream_slots", observation.qsa_stream_slots},
        {"qsa_stream_window_blocks", observation.qsa_stream_window_blocks},
        {"free_mib", observation.wddm_free_mib},
        {"wddm_active", observation.wddm_active}};
}

void HttpServer::register_control_routes() {
    server_.Get("/control/state", [this](const httplib::Request&, httplib::Response& res) {
        if (service_ == nullptr) {
            write_control_error(res, 503, "engine is not attached yet");
            return;
        }
        try {
            auto out          = identity(observations_);
            out["ok"]         = true;
            const auto control = service_->controller_control_state();
            out["controller"] = controller_control_json(control);
            out["recipe"]     = recipe_control_json(control);
            const auto loop_state = service_->loop_control_state();
            out["loop"] = loop_control_json(loop_state);
            // The configured lane budget (not the WDDM governor's temporary effective clamp;
            // wddm_active/free_mib report that pressure state next to it).
            RuntimeControlObservation runtime;
            const auto stats = service_->runtime_stats();
            runtime.configured_concurrency        = service_->engine_options().max_concurrency;
            runtime.running_requests              = stats.running_requests;
            runtime.prefilling_requests           = stats.prefilling_requests;
            runtime.decode_ready_requests         = stats.decode_ready_requests;
            runtime.waiting_requests              = stats.waiting_requests;
            runtime.state_image_active_base_slots = service_->state_image_active_base_slots();
            runtime.state_image_max_base_slots    = service_->state_image_max_base_slots();
            runtime.expert_pool_capacity_bytes    = service_->expert_pool_capacity_bytes();
            const auto qsa                        = service_->qsa_stream_capacity();
            runtime.qsa_stream_enabled            = qsa.enabled;
            runtime.qsa_stream_slots              = qsa.slots_after;
            runtime.qsa_stream_window_blocks      = qsa.window_blocks_after_min;
            runtime.wddm_free_mib                 = control.wddm_free_mib;
            runtime.wddm_active                   = control.wddm_governor_active;
            out["runtime"]                        = runtime_control_json(runtime);
            res.set_header("Cache-Control", "no-store");
            res.set_content(out.dump(), "application/json");
        } catch (const std::exception& error) {
            write_control_error(res, 500, "control state unavailable", error.what());
        }
    });

    // POST /control/hot_set  {adaptive?, policy?, action?, profile?}
    // Runtime hot-set controller state machine. The request is parked and applied only at an
    // idle boundary; a busy engine answers 202 queued and never switches mid-request.
    server_.Post("/control/hot_set", [this](const httplib::Request& req, httplib::Response& res) {
        if (service_ == nullptr) {
            write_control_error(res, 503, "engine is not attached yet");
            return;
        }
        using namespace ninfer;
        const auto current = expert_profile_selection();
        if (current.env_locked) {
            write_control_error(res, 409, "hot-set is locked by startup environment",
                                current.env_lock_reason);
            return;
        }
        const bool hot_variant =
            current.variant == "q4native" || current.variant == "precision" ||
            current.variant == "e2" || current.variant == "qwen4exp-iq3" ||
            current.variant == "qwen4exp-e2" || current.variant == "qwen4exp-native";
        if (!hot_variant) {
            write_control_error(res, 400, "hot-set control is not applicable to this variant",
                                current.variant);
            return;
        }
        if (req.body.empty()) {
            write_control_error(res, 400, "missing JSON body");
            return;
        }
        Engine::HotSetControlRequest request;
        bool any = false;
        try {
            const Json body = Json::parse(req.body);
            if (!body.is_object()) {
                write_control_error(res, 400, "body must be a JSON object");
                return;
            }
            if (body.contains("adaptive")) {
                if (!body["adaptive"].is_boolean()) {
                    write_control_error(res, 400, "\"adaptive\" must be a boolean");
                    return;
                }
                request.adaptive_set = true;
                request.adaptive = body["adaptive"].get<bool>();
                any = true;
            }
            if (body.contains("policy")) {
                if (!body["policy"].is_string()) {
                    write_control_error(res, 400, "\"policy\" must be auto|off");
                    return;
                }
                request.policy = body["policy"].get<std::string>();
                if (request.policy != "auto" && request.policy != "off") {
                    write_control_error(res, 400, "\"policy\" must be auto|off");
                    return;
                }
                request.policy_set = true;
                any = true;
            }
            if (body.contains("action")) {
                if (!body["action"].is_string()) {
                    write_control_error(res, 400, "\"action\" must be relearn|reprofile|fallback");
                    return;
                }
                request.action = body["action"].get<std::string>();
                if (request.action != "relearn" && request.action != "reprofile" &&
                    request.action != "fallback") {
                    write_control_error(res, 400, "\"action\" must be relearn|reprofile|fallback");
                    return;
                }
                request.action_set = true;
                any = true;
            }
            if (body.contains("profile")) {
                if (!body["profile"].is_string()) {
                    write_control_error(res, 400, "\"profile\" must be a discovered profile name");
                    return;
                }
                request.profile = body["profile"].get<std::string>();
                if (!request.profile.empty()) {
                    bool found = false;
                    const auto wanted_base =
                        std::filesystem::path(request.profile).filename().string();
                    for (const auto& name : current.available_profiles) {
                        if (name == request.profile ||
                            std::filesystem::path(name).filename().string() == wanted_base) {
                            found = true;
                            break;
                        }
                    }
                    if (!found) {
                        write_control_error(res, 400, "unknown profile; select one from recipe.hot_set.profiles",
                                            request.profile);
                        return;
                    }
                }
                request.profile_set = true;
                any = true;
            }
        } catch (const std::exception& error) {
            write_control_error(res, 400, "invalid JSON body", error.what());
            return;
        }
        if (!any) {
            write_control_error(res, 400, "no hot-set field supplied (adaptive|policy|action|profile)");
            return;
        }
        try {
            const auto result = service_->apply_hot_set_control(request);
            Json payload{{"ok", true}, {"accepted", result.accepted},
                         {"applied", result.applied}, {"queued", result.queued},
                         {"detail", result.detail}, {"hot_set", hot_set_json()}};
            res.status = result.queued ? 202 : 200;
            res.set_header("Cache-Control", "no-store");
            res.set_content(payload.dump(), "application/json");
        } catch (const std::invalid_argument& error) {
            write_control_error(res, 400, "invalid hot-set request", error.what());
        } catch (const std::exception& error) {
            write_control_error(res, 500, "hot-set request failed", error.what());
        }
    });

    // POST /control/mode  {"mode":"auto"|"stable"|"performance"}   (also ?mode= for curl)
    server_.Post("/control/mode", [this](const httplib::Request& req, httplib::Response& res) {
        if (service_ == nullptr) {
            write_control_error(res, 503, "engine is not attached yet");
            return;
        }
        std::string mode = req.get_param_value("mode");
        if (mode.empty() && !req.body.empty()) {
            try {
                const Json body = Json::parse(req.body);
                if (!body.is_object()) {
                    write_control_error(res, 400, "body must be a JSON object");
                    return;
                }
                if (body.contains("mode")) {
                    if (!body["mode"].is_string()) {
                        write_control_error(res, 400, "\"mode\" must be a string");
                        return;
                    }
                    mode = body["mode"].get<std::string>();
                }
            } catch (const std::exception& error) {
                write_control_error(res, 400, "invalid JSON body", error.what());
                return;
            }
        }
        if (mode.empty()) {
            write_control_error(res, 400, "missing \"mode\" (auto|stable|performance)");
            return;
        }
        try {
            const auto state = service_->apply_controller_mode(mode);
            res.status       = status_for(state);
            res.set_header("Cache-Control", "no-store");
            res.set_content(control_payload(state).dump(), "application/json");
        } catch (const std::invalid_argument& error) {
            write_control_error(res, 400, "invalid mode", error.what());
        } catch (const std::exception& error) {
            write_control_error(res, 500, "mode change failed", error.what());
        }
    });

    // POST /control/freeze  {"freeze_after":N,"reselect_after":M,"thaw_on_request":bool}
    // Omitted fields keep the value in force, so a caller can move one knob without restating
    // the rest. The ranges are the bus rows' own (0..32 / 0..256 / {0,1}).
    server_.Post("/control/freeze", [this](const httplib::Request& req, httplib::Response& res) {
        if (service_ == nullptr) {
            write_control_error(res, 503, "engine is not attached yet");
            return;
        }
        Engine::ExpertFreezePolicy policy;
        try {
            const auto current = service_->controller_control_state();
            policy.freeze_after     = current.freeze_after;
            policy.reselect_after   = current.freeze_reselect;
            policy.thaw_on_request  = current.freeze_thaw_on_request;
        } catch (const std::exception& error) {
            write_control_error(res, 500, "control state unavailable", error.what());
            return;
        }
        if (req.body.empty()) {
            write_control_error(res, 400, "missing JSON body");
            return;
        }
        try {
            const Json body = Json::parse(req.body);
            if (!body.is_object()) {
                write_control_error(res, 400, "body must be a JSON object");
                return;
            }
            const auto read_u32 = [&](const char* key, std::uint32_t& out) {
                if (!body.contains(key)) { return true; }
                if (!body[key].is_number_unsigned() && !body[key].is_number_integer()) {
                    write_control_error(res, 400, std::string("\"") + key +
                                                      "\" must be a non-negative integer");
                    return false;
                }
                const auto value = body[key].get<long long>();
                if (value < 0) {
                    write_control_error(res, 400, std::string("\"") + key +
                                                      "\" must be non-negative");
                    return false;
                }
                out = static_cast<std::uint32_t>(value);
                return true;
            };
            if (!read_u32("freeze_after", policy.freeze_after) ||
                !read_u32("reselect_after", policy.reselect_after)) {
                return;
            }
            if (body.contains("thaw_on_request")) {
                if (!body["thaw_on_request"].is_boolean()) {
                    write_control_error(res, 400, "\"thaw_on_request\" must be a boolean");
                    return;
                }
                policy.thaw_on_request = body["thaw_on_request"].get<bool>();
            }
        } catch (const std::exception& error) {
            write_control_error(res, 400, "invalid JSON body", error.what());
            return;
        }
        try {
            const auto state = service_->apply_expert_freeze_policy(policy);
            res.status       = status_for(state);
            res.set_header("Cache-Control", "no-store");
            res.set_content(control_payload(state).dump(), "application/json");
        } catch (const std::invalid_argument& error) {
            write_control_error(res, 400, "invalid freeze policy", error.what());
        } catch (const std::exception& error) {
            write_control_error(res, 500, "freeze policy change failed", error.what());
        }
    });
    // task-39 manual operator gate: {"base_slots":N} or ?base_slots=N.
    server_.Post("/control/state-image-slots",
                 [this](const httplib::Request& req, httplib::Response& res) {
        if (service_ == nullptr) {
            write_control_error(res, 503, "engine is not attached yet");
            return;
        }
        long base_slots = -1;
        try {
            const std::string q = req.get_param_value("base_slots");
            if (!q.empty()) {
                char* end = nullptr;
                base_slots = std::strtol(q.c_str(), &end, 10);
                if (end == q.c_str() || *end != '\0') base_slots = -1;
            } else if (!req.body.empty()) {
                const Json body = Json::parse(req.body);
                if (body.is_object() && body.contains("base_slots") &&
                    body["base_slots"].is_number_integer()) {
                    base_slots = body["base_slots"].get<long>();
                }
            }
            if (base_slots <= 0) {
                write_control_error(res, 400, "base_slots must be a positive integer", "");
                return;
            }
            const bool ok = service_->resize_state_image_slots(
                static_cast<std::uint32_t>(base_slots));
            Json out{{"ok", ok}, {"base_slots", base_slots}};
            res.set_content(out.dump(), "application/json");
        } catch (const std::exception& error) {
            write_control_error(res, 409, "state image slot resize failed", error.what());
        }
    });
    // POST /control/loop {"mode":"auto"|"off"|"t2".."t8"}  or legacy {"passes":1..capacity}
    // or {"bypass": true|false}. `mode` is the persistent T selection (auto follows the requested
    // controller mode: auto->startup default, performance->capacity, stable->T1). An explicit T
    // re-folds the adapter weights and releases decode graphs once, without restarting.
    server_.Post("/control/loop", [this](const httplib::Request& req, httplib::Response& res) {
        if (service_ == nullptr) {
            write_control_error(res, 503, "engine is not attached yet");
            return;
        }
        bool use_mode = false, use_passes = false, use_bypass = false;
        std::string want_mode;
        int want_passes = 1;
        bool want_bypass = true;
        const std::string qmode = req.get_param_value("mode");
        const std::string qpasses = req.get_param_value("passes");
        const std::string qbypass = req.get_param_value("bypass");
        if (!qmode.empty()) {
            use_mode = true;
            want_mode = qmode;
        } else if (!qpasses.empty()) {
            use_passes = true;
            char* end = nullptr;
            const long value = std::strtol(qpasses.c_str(), &end, 10);
            if (end == qpasses.c_str() || *end != '\0') {
                write_control_error(res, 400, "\"passes\" must be an integer");
                return;
            }
            want_passes = static_cast<int>(value);
        } else if (!qbypass.empty()) {
            use_bypass = true;
            want_bypass = qbypass == "1" || qbypass == "true";
        } else if (!req.body.empty()) {
            try {
                const Json body = Json::parse(req.body);
                if (!body.is_object()) {
                    write_control_error(res, 400, "body must be a JSON object");
                    return;
                }
                if (body.contains("mode")) {
                    if (!body["mode"].is_string()) {
                        write_control_error(res, 400, "\"mode\" must be auto|off|t2..t8");
                        return;
                    }
                    use_mode = true;
                    want_mode = body["mode"].get<std::string>();
                } else if (body.contains("passes")) {
                    if (!body["passes"].is_number_integer()) {
                        write_control_error(res, 400, "\"passes\" must be an integer");
                        return;
                    }
                    use_passes = true;
                    want_passes = body["passes"].get<int>();
                } else if (body.contains("bypass")) {
                    if (!body["bypass"].is_boolean()) {
                        write_control_error(res, 400, "\"bypass\" must be true|false");
                        return;
                    }
                    use_bypass = true;
                    want_bypass = body["bypass"].get<bool>();
                } else {
                    write_control_error(res, 400,
                                        "body must be {\"mode\":\"auto|off|tN\"} or "
                                        "{\"passes\":N} or {\"bypass\":true|false}");
                    return;
                }
            } catch (const std::exception& error) {
                write_control_error(res, 400, "invalid JSON body", error.what());
                return;
            }
        }
        if (!use_mode && !use_passes && !use_bypass) {
            write_control_error(res, 400, "missing mode, passes, or bypass");
            return;
        }
        try {
            const auto state = use_mode
                                   ? service_->set_loop_mode(want_mode)
                                   : use_passes ? service_->set_loop_passes(want_passes)
                                                : service_->set_loop_bypass(want_bypass);
            res.set_header("Cache-Control", "no-store");
            res.set_content(Json{{"ok", true}, {"loop", loop_control_json(state)}}.dump(),
                            "application/json");
        } catch (const std::invalid_argument& error) {
            write_control_error(res, 400, "invalid loop depth/mode", error.what());
        } catch (const std::exception& error) {
            write_control_error(res, 500, "loop switch failed", error.what());
        }
    });
}

} // namespace ninfer::serve
