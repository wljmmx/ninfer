#include "runtime/engine/model_instance.h"
#include "artifact/expert_files.h"
#include "artifact/expert_reader.h"
#include "artifact/reader.h"
#include "artifact/formats.h"
#include "core/capacity_bet.h"
#include "core/controller_mode.h"
#include "core/controller_recipe.h"
#include "core/expert_profile_policy.h"
#include "core/expert_route_adaptive.h"
#include "core/expert_heat_policy.h"
#include "core/runtime_policy_observation.h"
#include "core/dynamic_state_lanes.h"
#include "core/prediction_policy.h"
#include "core/expert_cache.h"
#include "core/expert_stage_stats.h"
#include "core/memory_budget.h"
#include "core/startup.h"
#include "core/transfer_rate.h"
#include "runtime/engine/context_capacity.h"
#include "runtime/engine/expert_budget_default.h"
#include "runtime/engine/host_arena_budget.h"
#include "runtime/engine/tier_budget.h"
#include "runtime/engine/ssd_tier_runtime.h"
#include "runtime/engine/repeatable_mode.h"
#include "models/common/text_arch/execution/cpu_path_policy.h"
#include "models/common/text_arch/execution/expert_prefetch.h"
#include "models/common/text_arch/execution/expert_path_control.h"
#include "models/common/text_arch/execution/expert_stream.h"
#include "models/common/text_arch/execution/ffn.h"
#include "models/common/text_arch/execution/layer_capture.h"
#include "models/common/text_arch/execution/host_expert_reader.h"
#include "models/common/text_arch/execution/host_expert_residency.h"
#include "models/common/text_arch/execution/tree16_state.h"
#include "models/common/text_arch/load.h"
#include "models/common/text_arch/measurement.h"
#include "models/common/text_arch/program/planning/graph_profiles.h"
#include "models/common/text_arch/program/planning/startup.h"
#include "models/common/text_arch/state/qsa_stream_runtime.h"
#include "ops/softmax_attention/qsa/qsa_index_layout.h"
#include "ops/loop/loop_adapter.hpp"
#include "models/common/qsa.h"
#include "models/registry.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <filesystem>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <dxgi1_4.h>
#endif

namespace ninfer::runtime {
namespace {

std::uint64_t host_expert_arena_bytes(std::uint64_t want_bytes, bool residency);
std::uint64_t current_free_host_bytes();
std::uint64_t current_total_physical_bytes();
std::uint64_t current_commit_available_bytes();
WddmSharedSegmentFacts current_wddm_shared_segment_preferred();
WddmSharedSegmentFacts current_wddm_shared_segment_for_cuda_device();
models::text_arch::execution::HostArenaBlock allocate_host_arena(std::uint64_t want_bytes,
                                                               bool          exact);
// port (sm_89): the pageable arm of the same decision. Declared here because the construction site
// (where the payload is known) sits above the two allocators, which are defined together below.
models::text_arch::execution::HostArenaBlock allocate_pageable_host_arena(std::uint64_t want_bytes);
// V13-AB: the pinned mode's three-state form - a reserved block with a registered prefix.
models::text_arch::execution::HostArenaBlock
allocate_pinned_prefix_host_arena(std::uint64_t want_bytes, std::uint64_t pin_bytes,
                                  std::uint64_t slice_bytes);
std::optional<std::uint64_t> current_commit_headroom_bytes();
std::uint64_t readahead_bytes(std::span<const ExpertBankLayout> banks);
std::uint64_t second_chance_budget_bytes(std::span<const ExpertBankLayout> banks);
using Clock = std::chrono::steady_clock;

// Strata 3c6f02830 F19: one raw free-VRAM reading, retried after 50/100/200 ms when a WDDM /
// driver hiccup reports a transient <16 MiB value (or cudaMemGetInfo fails). Defined next to
// current_free_device_bytes() below; the attach path calls it through this declaration.
struct DeviceFreeReading {
    cudaError_t status      = cudaSuccess;
    std::size_t free_bytes  = 0;
    std::size_t total_bytes = 0;
};
DeviceFreeReading read_device_free_sample(std::size_t low_threshold_bytes);
// Unconditional env write used by the model-derived expert-budget default at attach time; the
// definition sits above normalize_engine_options(), after the attach path that calls it.
void set_environment_value(const char* name, const std::string& value);

// Same-thread hand-off from normalize_engine_options() to construct_model_once(): true when
// ContextCacheOptions::host_capacity_bytes was derived by the normalizer rather than named by the
// operator/CLI. Only the derived default may take the construct-time Q4-74 later_host_bytes cap.
// Engine::Impl runs both calls on one thread, and each normalize resets it.
thread_local bool host_context_budget_was_derived = false;

// task-48: per-construction policy fallback events. construct_model() clears this buffer, the
// startup path records only events that actually happened (tier gate decisions, QSA Layer-3
// replan, F14/F19, SSD refusals, Tree-16 scratch denial, graph capture skip) and the successful
// engine copies the deduplicated ordered list into ModelInstance::tier_policy_fallbacks_. The
// control plane publishes it as /control/state.tiers.policy.fallbacks; no event -> empty array.
thread_local std::vector<std::string> tier_policy_fallback_buffer;

void record_tier_policy_fallback(const char* token) {
    if (token == nullptr || *token == '\0') { return; }
    auto& values = tier_policy_fallback_buffer;
    for (const auto& existing : values) {
        if (existing == token) { return; }
    }
    values.emplace_back(token);
}

// P0 soak (2026-12-28): the automatic prediction-region trial is off by default. On live-like
// q4native the first activation measured a 0.70% hit rate with coverage falling 0.7794 -> 0.6954,
// and the release replan triggered pivot refusals. Explicit NINFER_PREFETCH_SLOTS stays the
// supported way to carve a region; this opt-in restores the construction-time auto carve and the
// idle-round enable/resize controller for experiments.
bool prefetch_dynamic_opt_in() {
    const char* value = std::getenv("NINFER_PREFETCH_DYNAMIC");
    if (value == nullptr || *value == '\0') { return false; }
    return std::strcmp(value, "0") != 0 && std::strcmp(value, "off") != 0 &&
           std::strcmp(value, "false") != 0;
}

// task-57 P0 / task-60: an MTP model adds one draft block (3 expert banks) after the text stack,
// while the shipped profile was dumped for the text layers only. Reuse the same last-complete-layer
// same-role rule for both startup static seats and a vision-triggered static-seat replan.
bool extend_profile_rows_for_mtp(std::vector<float>& rows, std::uint32_t experts,
                                 std::size_t banks) {
    if (experts == 0 || rows.empty() || rows.size() % experts != 0) { return false; }
    const std::size_t profile_banks = rows.size() / experts;
    if (!(profile_banks > 0 && profile_banks < banks && profile_banks % 3 == 0 &&
          profile_banks + 3 == banks)) {
        return false;
    }
    const std::size_t last_layer = profile_banks / 3 - 1;
    std::vector<float> extended(banks * experts);
    std::copy_n(rows.data(), profile_banks * experts, extended.data());
    for (std::size_t b = profile_banks; b < banks; ++b) {
        const std::size_t source_row = last_layer * 3 + (b % 3);
        std::copy_n(rows.data() + source_row * experts, experts, extended.data() + b * experts);
    }
    rows.swap(extended);
    return true;
}

// port (sm_89): a sentinel that asks the engine to size the expert pool from free device memory.
constexpr std::size_t kExpertCacheAuto = std::numeric_limits<std::size_t>::max();

using models::text_arch::execution::ExpertStream;
using models::text_arch::execution::RoutedMoeParameters;

// port (sm_89): collect the routed banks that were declared as streamed.
void collect_streams(const models::text_arch::execution::FfnParameters& ffn,
                     std::vector<ExpertStream*>& out, std::uint32_t& routed_top_k) {
    if (const auto* moe = std::get_if<RoutedMoeParameters>(&ffn); moe != nullptr && moe->stream) {
        out.push_back(moe->stream.get());
        // How many experts one token routes inside one bank. The host budget below is a working-set
        // bound, and the routed count is what makes it one.
        routed_top_k = std::max(routed_top_k,
                                static_cast<std::uint32_t>(moe->profile.routed.top_k));
    }
}

// Set NINFER_EXPERT_DEBUG to trace how far expert-tier construction gets before a startup fault.
// The line is flushed so the last stage survives an access violation.
void expert_debug(const char* stage, std::uint64_t first = 0, std::uint64_t second = 0) {
    if (std::getenv("NINFER_EXPERT_DEBUG") == nullptr) { return; }
    std::fprintf(stderr, "[expert-debug] %s %llu %llu\n", stage,
                 static_cast<unsigned long long>(first), static_cast<unsigned long long>(second));
    std::fflush(stderr);
}

// Where the routed experts ended up. Reported once at startup so a run can be read without a
// debugger, and reused by the placement policy once it starts tuning at runtime.
struct ExpertPlacement {
    std::uint64_t total_experts = 0;
    std::uint64_t gpu_experts   = 0;
    std::uint64_t host_experts  = 0;
    std::uint64_t file_experts  = 0;
    std::uint64_t slot_bytes    = 0;
};

// Placement policy: split the free device budget between the KV arena and the expert pool.
// The arena is satisfied first because every decode step touches the whole active context, while
// the pool only serves the routed top-k; the pool then takes what is left.
//
// port (sm_89): Q50 - the rule moved to core/memory_budget.h, where the same decision carries the
// measured value of a gigabyte and two overrides. It still reproduces this rule byte for byte by
// default; what is new is that the split is printed with what the next GiB is worth, and that a
// pinned split says so when it does not fit.

[[nodiscard]] bool kv_capacity_shortage(const std::invalid_argument& error) noexcept;

// P1c: the tiered resolver's other refusal - the declared capacity does not fit what the Device
// budget plus the Host budget can back. It is a DEVICE-side shortage too, so the one WDDM retry the
// fully resident path takes applies; the final message then names the largest plan that budget can
// afford.
[[nodiscard]] bool kv_capacity_backing_refusal(const std::invalid_argument& error) noexcept {
    const char* what = error.what();
    return what != nullptr && std::strstr(what, "does not fit:") != nullptr;
}

// P7.1 (v10 8.4, V10-55): a refusal that can be re-solved. Thrown by attach_expert_cache() when the
// pool would hold less than one slot AND the controller's bet says the KV leg can give way.
// construct_model_once() catches it, prices the arena again against the released bytes, and attaches
// a second time; a second refusal is an ordinary invalid_argument - the startup fault this replaces.
struct CapacityRebindRequest {
    std::uint64_t        kv_release_bytes = 0;
    core::CapacityBetPlan plan{};
};

// V10-79: the demand page-in leg, as the constructor sees it. It is the one switch under which the
// capacity bet may price choice A - the pool takes its ask and the KV remainder lives on the Host
// tier
// - because it is the one under which such a page has a reader.
bool kv_page_in_requested() {
    // P8: the demand page-in leg is the default (storage/sequence.cpp and planning/startup.cpp). The
    // constructor must read the same tri-state as those two sites or the capacity bet is told there is
    // no resident-KV leg while the program builds one: it then refuses to price A/B and silently
    // keeps the KV-first/untuned split. NINFER_KV_PAGE_IN=0 or NINFER_KV_NO_PAGE_IN=1 opts out.
    if (const char* opt_out = std::getenv("NINFER_KV_NO_PAGE_IN");
        opt_out != nullptr && *opt_out != '\0' && std::strtol(opt_out, nullptr, 10) != 0) {
        return false;
    }
    const char* value = std::getenv("NINFER_KV_PAGE_IN");
    if (value == nullptr || *value == '\0') { return true; }
    return std::strtol(value, nullptr, 10) != 0;
}

// V10-83: the artifact read leg, as the engine reads it. `core` cannot include the artifact layer
// (artifact links core), so the rate probe takes a callback and this file supplies it: the same
// Reader the expert tier streams from, in the same mode file_io.cpp picked for that volume, at the
// same payload the pool stores. A read that fails throws here and the probe turns it into a zero.
struct ArtifactReadLeg {
    const artifact::Reader* reader = nullptr;
    artifact::ReadMode      mode   = artifact::ReadMode::Buffered;
};

std::size_t read_artifact_slice(void* context, std::uint64_t offset,
                                std::span<std::byte> destination) {
    const auto& leg = *static_cast<const ArtifactReadLeg*>(context);
    try {
        if (leg.mode == artifact::ReadMode::Direct) {
            return leg.reader->read_direct(0, offset, destination);
        }
        leg.reader->read_into(offset, destination);
        return destination.size();
    } catch (...) {
        return 0;
    }
}

// V10-82: what the bet needs to price a page the Device does not hold. The two numbers are always
// known together (the sequence planner measured both), so they travel together: a call site that
// passed one without the other would price a page it cannot size.
struct KvLegFacts {
    std::size_t   page_bytes    = 0;
    std::uint32_t logical_pages = 0;
};

// One builder for the bet, so the tight-run report and the rebind attempt cannot describe the same
// Device with two different requests. `free_bytes` is the free count the split used, so the bet's
// budget and plan_device_split()'s budget are the same number.
[[nodiscard]] core::CapacityBetRequest capacity_bet_request(std::size_t free_bytes,
                                                           std::size_t kv_reserve_bytes,
                                                           std::size_t headroom_bytes,
                                                           std::size_t kv_floor_bytes,
                                                           std::uint64_t slot_bytes,
                                                           std::uint64_t window_slots,
                                                           std::uint64_t full_slots,
                                                           std::size_t target_tokens) {
    core::CapacityBetRequest request;
    request.device_budget_bytes    = free_bytes;
    request.startup_headroom_bytes = headroom_bytes;
    // V10-78: the arena's own minimum, the same number the rebind gate below reads. A KV figure
    // under it is refused at startup (startup.cpp:1291 prices it from max_context), so the bet must
    // not price one - the pages would never be released and the printed split would be fiction.
    // A tiered leg names zero here: there pages may leave the Device.
    request.kv_floor_bytes         = kv_floor_bytes;
    request.expert_slot_bytes      = slot_bytes;
    request.expert_window_slots    = window_slots;
    // The ask is the whole routed set (every bank's window): "experts fully resident" in the bet's
    // own words. Naming only one window here would make a card that is a gigabyte short of the set
    // answer "both asks fit" - the exact run V10-55 is about.
    request.expert_full_slots = full_slots;
    request.kv_target_tokens  = target_tokens;
    // The KV arena was priced for exactly this context, so the price per token is the resolved
    // reservation divided by the tokens it serves: a derivation of the number the arena already
    // charged, not a second estimate of it.
    request.kv_bytes_per_token = target_tokens != 0 ? kv_reserve_bytes / target_tokens : 0;
    // V10-74: A's defining move - the pool seats its whole ask and the KV leg lives on Host - needs
    // attention to read a page the Device does not hold.
    // V10-79: that reader now exists, behind NINFER_KV_PAGE_IN: a page the Device does not hold is
    // copied back from the Host tier before the step that addresses it
    // (program/storage/sequence.cpp, stage_step_kv_pages), so the bet is told the truth about the
    // engine it is pricing.
    request.resident_kv_leg    = kv_page_in_requested();
    request.mode               = controller_mode();
    // The controller's own observations, with its "not measured" sentinels preserved: policy signals
    // use -1 (and 0 for the latency proxy before a layer has run), and a zero reaching the decision
    // would read as a measurement of a perfect run.
    auto& controller           = models::text_arch::execution::policy_controller();
    request.signals.decode_tps = controller.signals.decode_tps;
    request.signals.miss_rate  = controller.signals.no_miss_pct >= 0.0
                                     ? 1.0 - controller.signals.no_miss_pct / 100.0
                                     : -1.0;
    const double latency          = controller.latency_ms_per_token();
    request.signals.lambda_p99_ms = latency > 0.0 ? latency : -1.0;
    return request;
}

// One line for the plan, whichever way the bet went: the letter, what the two consumers asked for,
// the reason and the two sizes it names. `achieved_pool_bytes` is what the split actually handed
// the pool, so a target that could not be reached is visible instead of being printed as if it had
// been. The ask is printed because the whole decision is a comparison, and a reader who cannot see
// both sides cannot check the answer.
void report_capacity_bet(const char* what, const core::CapacityBetRequest& request,
                         const core::CapacityBetPlan& plan, std::uint64_t achieved_pool_bytes) {
    // A refusal is its own line and its own sentence: "the KV ask is below its floor" is a number a
    // reader would have to interpret, while the missing capability is the decision's whole content.
    if (plan.expert_resident_refusal != nullptr) {
        std::fprintf(stderr, "[plan] capacity %s: %s\n", what, plan.expert_resident_refusal);
    }
    std::fprintf(stderr,
                 "[plan] capacity %s: choice=%s(%s) asked=%llu+%llu MiB reason=%s "
                 "expert_pool_mb=%llu kv_pages_mb=%llu achieved_pool_mb=%llu",
                 what, core::capacity_bet_name(plan.choice), core::capacity_bet_label(plan.choice),
                 static_cast<unsigned long long>(request.expert_ask_bytes() >> 20),
                 static_cast<unsigned long long>(request.kv_ask_bytes() >> 20), plan.reason,
                 static_cast<unsigned long long>(plan.expert_pool_bytes >> 20),
                 static_cast<unsigned long long>(plan.kv_pages_bytes >> 20),
                 static_cast<unsigned long long>(achieved_pool_bytes >> 20));
    // V10-78: what the rule asked for when the arena's floor overrode it. Printed on the same line
    // as the realised figure, so "the plan wanted 1145, the arena keeps 1436" is one sentence and
    // not two reports that contradict each other.
    if (plan.kv_floor_applied) {
        std::fprintf(stderr, " kv_target_mb=%llu",
                     static_cast<unsigned long long>(plan.kv_target_bytes >> 20));
    }
    // V10-82: how the letter was reached - a rule or a price - plus the two prices and the rates
    // they came from. Empty (and therefore invisible) on every run without the page-in leg, so the
    // leg-off line is exactly the line it was before this change.
    char costs[320];
    if (core::format_capacity_costs(plan, costs, sizeof(costs)) > 0) { std::fputs(costs, stderr); }
    std::fputc('\n', stderr);
    std::fflush(stderr);
}

// V10-82: the slots one decode step routes. The same rule the constructor uses for
// `Engine::expert_step_bytes()` (the assignment further down), named once so the pool's size and the
// bet's cost model cannot disagree about what a step needs. Templated on the bank descriptor
// because it is asked both of the cache's specs and of the requirements it is described into; both
// carry `count`, which is all this rule reads.
template <typename Banks>
std::uint64_t expert_step_slots(const Banks& banks, std::uint64_t lanes,
                                std::uint32_t routed_top_k) {
    std::uint64_t slots = 0;
    for (const auto& bank : banks) {
        slots += std::min<std::uint64_t>(bank.count, lanes * routed_top_k);
    }
    return slots;
}

// task-36: the real expert-cache policy floor is one full expert window (entry_bytes * widest
// bank), the same quantity attach_expert_cache() computes below. The budget-phase tier gate needs
// it before the pool exists, so the spec walk is repeated here. Keep the two in sync: both call
// describe_expert_cache() with the same ExpertBankSpec list.
std::uint64_t expert_cache_window_floor_bytes(ModelInstance& instance) {
    std::vector<ExpertStream*> streams;
    std::uint32_t routed_top_k = 0;
    for (const auto& layer : instance.parameters.text.layers) {
        collect_streams(layer.ffn, streams, routed_top_k);
    }
    if (instance.parameters.mtp) {
        collect_streams(instance.parameters.mtp->ffn, streams, routed_top_k);
    }
    if (streams.empty()) { return 0; }
    const auto spare_matrix = [](const WeightGeometry& expert) {
        const std::uint64_t shape[2] = {1, expert.shape.empty() ? 0 : expert.shape.back()};
        return weight_geometry(expert.format, expert.layout, shape);
    };
    std::vector<ExpertBankSpec> specs;
    specs.reserve(streams.size() * 3);
    for (const auto* stream : streams) {
        if (!stream->split_banks()) {
            specs.push_back({{stream->gate_up_expert_geometry()}, {stream->down_expert_geometry()},
                             stream->count(), false});
            continue;
        }
        for (const auto role : {models::text_arch::execution::ExpertMatrixRole::Gate,
                                models::text_arch::execution::ExpertMatrixRole::Up,
                                models::text_arch::execution::ExpertMatrixRole::Down}) {
            const auto& expert = stream->split_expert_geometry(role);
            specs.push_back({ExpertMatrixSpec{expert}, ExpertMatrixSpec{spare_matrix(expert)},
                             stream->count(), false});
        }
    }
    if (specs.empty()) { return 0; }
    const auto probe = describe_expert_cache(specs, {.capacity_bytes = 256});
    std::uint64_t widest = 0;
    for (const auto& spec : specs) {
        widest = std::max<std::uint64_t>(widest, spec.count);
    }
    const std::uint64_t entry = probe.max_entry_bytes;
    if (entry == 0 || widest == 0 ||
        entry > std::numeric_limits<std::uint64_t>::max() / widest) {
        return 0;
    }
    return entry * widest;
}

ExpertPlacement attach_expert_cache(ModelInstance& instance, const EngineOptions& options,
                                    DeviceContext& device, std::size_t kv_reserve_bytes,
                                    std::size_t kv_floor_bytes, const KvLegFacts& kv_leg,
                                    bool rebind_allowed,
                                    std::size_t* requested_out = nullptr,
                                    ninfer::runtime::ExpertBudgetDefault* family_budget = nullptr) {
    ExpertPlacement placement;
    std::vector<ExpertStream*> streams;
    std::uint32_t routed_top_k = 0;
    for (const auto& layer : instance.parameters.text.layers) {
        collect_streams(layer.ffn, streams, routed_top_k);
    }
    if (instance.parameters.mtp) {
        collect_streams(instance.parameters.mtp->ffn, streams, routed_top_k);
    }
    if (streams.empty()) {
        // A dense model has no routed bank; the switch then simply does nothing.
        return {};
    }
    // T131: keep the bank list for the control plane's freeze policy (all banks, not just the
    // one that happens to print). The pointers are the parameters' own shared objects, which
    // outlive the instance's streams (Parameters is a member of it).
    instance.expert_streams = streams;
    instance.expert_top_k_ = routed_top_k;
    expert_debug("streams", streams.size());
    // port (sm_89): the streamed tier reads either the artifact or a retained Host replica.
    // port (sm_89): the cache keeps a raw pointer, so the source must outlive it - it lives on
    // the instance, never on this stack frame.
    if (options.expert_host_copy) {
        instance.expert_host_source =
            std::make_unique<models::text_arch::execution::HostExpertReader>(*instance.model);
    } else {
        instance.expert_source = std::make_unique<artifact::ArtifactExpertReader>(options.artifact_path);
    }
    const auto* source = options.expert_host_copy
                             ? static_cast<const ExpertBlobReader*>(instance.expert_host_source.get())
                             : static_cast<const ExpertBlobReader*>(instance.expert_source.get());

    // port (sm_89): the gate/up/down form owns three cache runs per layer - one per matrix - while
    // the fused form owns one. The cache's entry image always carries two matrix slots (a gate_up
    // and a down), so a run that owns one matrix leaves the spare slot as a single row of the same
    // column axis: about 0.5 KiB per expert that nothing ever addresses.
    //
    // `runs[i]` records where stream i's runs start, so the attach and the file plans below index
    // exactly the way the cache does.
    struct StreamRuns {
        bool split          = false;
        std::uint32_t first = 0;
    };
    std::vector<StreamRuns> runs(streams.size());
    const auto spare_matrix = [](const WeightGeometry& expert) {
        const std::uint64_t shape[2] = {1, expert.shape.empty() ? 0 : expert.shape.back()};
        return weight_geometry(expert.format, expert.layout, shape);
    };
    std::vector<ExpertBankSpec> specs;
    specs.reserve(streams.size() * 3);
    for (std::size_t i = 0; i < streams.size(); ++i) {
        const auto* stream = streams[i];
        runs[i].first      = static_cast<std::uint32_t>(specs.size());
        if (!stream->split_banks()) {
            specs.push_back({{stream->gate_up_expert_geometry()}, {stream->down_expert_geometry()},
                             stream->count(), false});
            continue;
        }
        runs[i].split = true;
        for (const auto role : {models::text_arch::execution::ExpertMatrixRole::Gate,
                                models::text_arch::execution::ExpertMatrixRole::Up,
                                models::text_arch::execution::ExpertMatrixRole::Down}) {
            const auto& expert = stream->split_expert_geometry(role);
            specs.push_back({ExpertMatrixSpec{expert}, ExpertMatrixSpec{spare_matrix(expert)},
                             stream->count(), false});
        }
    }
    const auto probe = describe_expert_cache(specs, {.capacity_bytes = 256});
    // port (sm_89): the pool holds a whole number of slots, one per expert regardless of bank,
    // because an evicted slot is handed to whichever bank needs it next.
    const auto entry = probe.max_entry_bytes;
    auto requested   = options.expert_cache_bytes;
    // The KV arena is planned first and already knows its exact reservation, so the pool takes
    // everything above it instead of guessing a fixed 6 GiB: on a 256K/k8v4 run that guess left
    // 3.8 GiB idle while 28% of the experts still streamed from the host.
    if (std::getenv("NINFER_DEVICE_PROBE") != nullptr) {
        std::size_t probe_free2 = 0, probe_total2 = 0;
        (void)cudaMemGetInfo(&probe_free2, &probe_total2);
        std::fprintf(stderr, "[probe] before split: free=%llu MiB total=%llu MiB\n",
                     static_cast<unsigned long long>(probe_free2 >> 20),
                     static_cast<unsigned long long>(probe_total2 >> 20));
        std::fflush(stderr);
    }    std::size_t free_bytes = 0, total_bytes = 0;
    {
        // Strata 3c6f02830 F19: a transient <16 MiB / failed WDDM reading is retried at
        // 50/100/200 ms before the pool split treats the box as unreadable. A zero reading that
        // survives the retries still throws below, exactly as before.
        const DeviceFreeReading reading =
            read_device_free_sample(static_cast<std::size_t>(kWddmTransientLowVramBytes));
        if (reading.status != cudaSuccess || reading.free_bytes == 0) {
            throw std::runtime_error("expert cache sizing cannot read device memory");
        }
        free_bytes  = reading.free_bytes;
        total_bytes = reading.total_bytes;
    }
    (void)total_bytes;
    // Graph capture and the staging buffers still need room after the pool takes its share; that
    // allowance is the configurable startup planning headroom (not the KV sizing headroom, which
    // resolve_kv_capacity already left free when the arena was planned).
    // Model-derived family default: the routed set does not fit the device, so the ask is the
    // device-fit pool (free after weights - settled KV reservation - startup headroom) minus the
    // model's runtime margin in full expert windows. Resolve it here, where all three device
    // facts are measured, and publish it through the same NINFER_BUDGET_EXPERT_MB path a named
    // operator budget uses. An explicit operator value never reaches this branch: the family
    // default only records `derive` when the env was absent, and set_env_default never overwrites
    // it.
    if (family_budget != nullptr && family_budget->runtime_capped &&
        requested == kExpertCacheAuto) {
        const ninfer::runtime::RoutedExpertBudgetFacts facts{
            .expert_bytes      = family_budget->expert_bytes,
            .slot_bytes        = family_budget->slot_bytes,
            .experts_per_bank  = family_budget->experts_per_bank,
            .banks             = family_budget->banks,
        };
        const auto derived = ninfer::runtime::runtime_capped_expert_budget_bytes(
            facts, free_bytes, kv_reserve_bytes, options.startup_planning_headroom_bytes);
        if (derived != 0) {
            const auto derived_mib = derived >> 20;
            set_environment_value("NINFER_BUDGET_EXPERT_MB", std::to_string(derived_mib));
            family_budget->budget_bytes = derived;
            const auto window = ninfer::runtime::expert_budget_window_bytes(facts);
            const auto window_mib = window >> 20;
            const auto margin_bytes = window > std::numeric_limits<std::uint64_t>::max() /
                                                   ninfer::runtime::kExpertBudgetRuntimeMarginWindows
                                          ? 0
                                          : window *
                                                ninfer::runtime::kExpertBudgetRuntimeMarginWindows;
            std::fprintf(stderr,
                         "[defaults] expert budget: %llu MiB (model-derived: device-fit pool "
                         "%llu MiB - %llu x %llu MiB expert windows; routed experts %llu MiB "
                         "exceed %llu MiB device)\n",
                         static_cast<unsigned long long>(derived_mib),
                         static_cast<unsigned long long>((derived + margin_bytes) >> 20),
                         static_cast<unsigned long long>(
                             ninfer::runtime::kExpertBudgetRuntimeMarginWindows),
                         static_cast<unsigned long long>(window_mib),
                         static_cast<unsigned long long>(facts.expert_bytes >> 20),
                         static_cast<unsigned long long>(family_budget->device_total_bytes >> 20));
            std::fflush(stderr);
        }
    }
    const auto split = core::plan_device_split(free_bytes, kv_reserve_bytes,
                                               options.startup_planning_headroom_bytes);
    // Whether the SPLIT sized this pool, captured before `requested` is overwritten below: the bet
    // may only move Device bytes for a pool the split chose itself. A named budget is never
    // second-guessed - the caller asked for that number, and a tight one is its own decision.
    const bool pool_from_split = requested == kExpertCacheAuto;
    if (pool_from_split) {
        core::report_device_split(split, free_bytes);
        requested = split.pool_bytes;
    } else if (std::getenv("NINFER_ALLOW_OVERSIZED_POOL") == nullptr) {
        // The fit ceiling is the same arithmetic the split uses for the auto pool
        // (free - KV - startup headroom), but without the split's measured-pinned value: a caller
        // that names 19000 MiB on a 24 GiB card is asking for more than the 16000 default and that
        // is legitimate; a caller that names more than the device has left is the oversubscription
        // that made WDDM page the pool back to host memory on 2026-12-11 (100% GPU at ~100 W,
        // every kernel stalled, prefill ~100x slower, and - with the mapped host tier pinned -
        // two hard machine crashes). Clamp to the ceiling; the escape hatch keeps an intentional
        // oversubscription experiment possible.
        const std::uint64_t reserved =
            static_cast<std::uint64_t>(split.kv_bytes) + static_cast<std::uint64_t>(split.safety_bytes);
        const std::uint64_t ceiling =
            free_bytes > reserved ? static_cast<std::uint64_t>(free_bytes) - reserved : 0;
        if (requested > ceiling) {
        // A named pool is normally never second-guessed, but a pool larger than what the device can
        // hold after the KV arena and the startup headroom makes WDDM page the pool back to host
        // memory: 100% GPU utilisation at ~100 W, every kernel stalled, prefill ~100x slower, and -
        // with the mapped host tier pinned as well - the machine went down twice on 2026-12-11. The
        // auto split already leaves that headroom, so a named budget is clamped to it; the escape
        // hatch keeps an intentional oversubscription experiment possible.
            std::fprintf(stderr,
                         "[budget] named expert cache %llu MiB exceeds the %llu MiB the device can "
                         "hold after KV and the startup headroom; clamping "
                         "(NINFER_ALLOW_OVERSIZED_POOL=1 keeps the request)\n",
                         static_cast<unsigned long long>(requested >> 20),
                         static_cast<unsigned long long>(ceiling >> 20));
            std::fflush(stderr);
            requested = static_cast<std::size_t>(ceiling);
        }
    }
    // The VMM reservation is the growth ceiling. Reserve the auto-sized maximum even when the
    // caller pinned a smaller live pool: the L1 slow dial's upward steps then map segments from the
    // driver instead of being clamped at the construction size (slots_max == slots_live was the
    // measured ceiling that made every grow a no-op). A caller asking for more than auto gets its
    // own number as the ceiling.
    const std::size_t pool_limit = std::max<std::size_t>(requested, split.pool_bytes);
    // Whole windows only: a partial window is dead space and would make the slot count odd.
    // `widest` is the FLOOR (one bank's window) and `routed_slots` is the ASK (every bank's window,
    // i.e. "experts fully resident"); the two are different questions and are kept apart.
    std::uint64_t widest       = 0;
    std::uint64_t routed_slots = 0;
    for (const auto& spec : specs) {
        widest = std::max<std::uint64_t>(widest, spec.count);
        routed_slots += spec.count;
    }
    // task-36: hard VRAM gate with the real expert-window floor. plan_device_split()/the named
    // clamp above produced `requested`; the tier solver may lower it down to one full window
    // (EC first), keeps the [1200, 1300] MiB free band, and rejects when even the floor cannot fit
    // beside the settled KV reservation at the WDDM LOW watermark. `kv_reserve_bytes` is fixed
    // here because the KV plan is already settled and must not be silently changed inside attach.
    const bool allow_oversized_pool = std::getenv("NINFER_ALLOW_OVERSIZED_POOL") != nullptr;
    if (requested != 0 && !allow_oversized_pool) {
        const std::uint64_t window_floor_bytes =
            (widest != 0 && entry != 0 &&
             entry <= std::numeric_limits<std::uint64_t>::max() / widest)
                ? entry * widest
                : 0;
        VramTierFacts gate_facts;
        gate_facts.free_bytes = free_bytes;
        gate_facts.kv_request_bytes = kv_reserve_bytes;
        gate_facts.kv_min_bytes = kv_reserve_bytes;
        gate_facts.kv_explicit = options.kv_capacity.mode != KvCapacityMode::Automatic;
        gate_facts.ec_request_bytes = requested;
        gate_facts.ec_min_bytes = window_floor_bytes;
        gate_facts.ec_explicit = true;
#if defined(_WIN32)
        gate_facts.windows_host = true;
#else
        gate_facts.windows_host = false;
#endif
        const VramTierGrant gate = solve_vram_tier(gate_facts);
        if (gate.rejected) {
            throw std::invalid_argument(
                "tier-plan expert cache rejected: reason=" + std::string(gate.reason) +
                " deficit=" + std::to_string(gate.deficit_bytes) + " bytes (free=" +
                std::to_string(free_bytes) + ", kv=" + std::to_string(kv_reserve_bytes) +
                ", ec_request=" + std::to_string(requested) + ", ec_floor=" +
                std::to_string(window_floor_bytes) + ")");
        }
        if (gate.ec_bytes < requested) {
            const std::size_t before = requested;
            requested = static_cast<std::size_t>(gate.ec_bytes);
            std::fprintf(stderr,
                         "[tier-gate] expert cache %llu -> %llu MiB (free=%llu MiB, kv=%llu MiB, "
                         "ec_floor=%llu MiB, reserve=%llu MiB, reason=%s, fallback=%s)\n",
                         static_cast<unsigned long long>(before >> 20),
                         static_cast<unsigned long long>(requested >> 20),
                         static_cast<unsigned long long>(free_bytes >> 20),
                         static_cast<unsigned long long>(kv_reserve_bytes >> 20),
                         static_cast<unsigned long long>(window_floor_bytes >> 20),
                         static_cast<unsigned long long>(gate.reserve_bytes >> 20),
                         gate.reason, gate.fallback);
            std::fflush(stderr);
            record_tier_policy_fallback("ec_reduced");
        }
    }
    if (requested_out != nullptr) { *requested_out = requested; }
    auto capacity = requested / entry * entry;
    // A pool that cannot hold a whole layer keeps whatever slots fit and the host tier covers the
    // rest of the layer; rounding to zero here would refuse a pool that is perfectly usable.
    if (widest != 0 && capacity / entry >= widest) {
        capacity = capacity / (entry * widest) * (entry * widest);
    }
    // P7.1/P7.2 (V10-55): the capacity bet is the controller's decision, and it is taken on every
    // run that creates a pool - not only on the ones that would have refused. The line is printed
    // either way, because "no bet was taken" is information: it says the whole ask fits.
    //
    // Two tight states reach this point, and only one of them is a fault:
    //   * the pool holds some slots but not a whole window - legal today (the Host tier serves the
    //     rest of the layer), and the run only needs the decision written down;
    //   * the pool holds less than one slot - the pool cannot exist at all, which is the startup
    //     fault this decision replaces. If the controller's bet moves Device bytes from the KV leg
    //     to the pool, the caller is asked to re-price the arena once and attach again; only a
    //     second refusal is an error.
    auto request =
        capacity_bet_request(free_bytes, kv_reserve_bytes, options.startup_planning_headroom_bytes,
                             kv_floor_bytes, entry, widest, routed_slots, options.max_context);
    // V10-82: price the two legs the bet can choose between, on this machine and on THIS run's
    // payload shapes. Only a run that can read a page back (the leg) can take A, and only that run
    // uses the numbers, so the probe costs nothing on every other path - and a leg-off run keeps
    // the request it always built, which is what keeps its plan byte for byte the same.
    if (request.resident_kv_leg && kv_leg.page_bytes != 0) {
        // V10-83: the streaming leg reads the artifact before it copies, so the read leg is priced
        // too. A retained Host replica has no file to read, and then the disk rate stays zero - the
        // documented single-rate pipeline, not a free read.
        ArtifactReadLeg leg{};
        if (instance.expert_source) {
            leg.reader = &instance.expert_source->reader();
            leg.mode   = artifact::expert_read_mode(leg.reader->path(), leg.reader->file_bytes());
        }
        const core::DiskReadSource disk{
            .context = &leg,
            .read    = leg.reader != nullptr ? read_artifact_slice : nullptr,
            .bytes   = leg.reader != nullptr ? leg.reader->file_bytes() : 0,
            .mode    = leg.mode == artifact::ReadMode::Direct ? "direct" : "buffered"};
        const auto probe = core::measure_transfer_rates(kv_leg.page_bytes, entry, nullptr, &disk);
        std::fprintf(stderr,
                     "[plan] transfer leg: page_in=%.2f GB/s (%llu KiB page x %u copies) "
                     "expert=%.2f GB/s (%llu KiB slot x %u copies) disk=%.2f GB/s "
                     "(%llu KiB x %u reads, %s) eff=%.2f GB/s pinned=%.1f MiB free=%.0f MiB\n",
                     probe.rates.page_in_bytes_per_s / 1e9,
                     static_cast<unsigned long long>(kv_leg.page_bytes >> 10), probe.page_copies,
                     probe.rates.expert_bytes_per_s / 1e9,
                     static_cast<unsigned long long>(entry >> 10), probe.slot_copies,
                     probe.rates.disk_bytes_per_s / 1e9,
                     static_cast<unsigned long long>(probe.disk_payload_bytes >> 10),
                     probe.disk_copies, probe.disk_mode,
                     probe.rates.expert_effective_bytes_per_s() / 1e9,
                     static_cast<double>(probe.pinned_bytes) / (1024.0 * 1024.0),
                     static_cast<double>(free_bytes) / (1024.0 * 1024.0));
        std::fflush(stderr);
        if (probe.measured()) {
            const std::uint64_t lanes = std::max<std::uint32_t>(1, options.max_concurrency);
            request.kv_page_bytes           = kv_leg.page_bytes;
            request.kv_pages_addressed      = kv_leg.logical_pages;
            request.experts_routed_per_step = expert_step_slots(specs, lanes, routed_top_k);
            // V10-83: a pool smaller than the ask seats no layer whole, so every routed layer pays
            // the per-layer round trip; that count is what the fixed term multiplies.
            request.expert_layers = streams.size();
            // V10-85: and the round trip itself is the engine's own measurement when this process has
            // one - the Host tier's fill plus the upload turn's drain, timed at the places a layer
            // blocks (core/expert_stage_stats.h). The FIRST plan of a process has none: nothing has
            // streamed yet, so this is zero, the price falls back to kStreamLayerFixedMs, and the
            // plan line says `fill_source=fallback`. A re-plan, or a second Engine in the process,
            // reads the counter and prints `fill_source=measured` with the value it used.
            request.expert_fill_ms_per_layer = core::expert_fill_ms_per_layer();
            // V10-82: a pool the caller pinned is the pool the run gets, so the price is computed
            // against it rather than against the ask the split never funded. Zero (auto) leaves the
            // rule's own figure in charge.
            request.expert_pool_cap_bytes   = pool_from_split ? 0 : capacity;
            request.transfer_rates          = probe.rates;
        }
    }
    const auto bet   = core::plan_capacity_bet(request);
    const bool tight = widest != 0 && capacity / entry < widest;
    if (tight && capacity != 0) {
        report_capacity_bet("tight", request, bet, capacity);
    } else if (!tight) {
        report_capacity_bet("plan", request, bet, capacity);
    } else {
        std::fprintf(
            stderr,
            "[plan] capacity REJECTED owner=expert_pool asked=%llu MiB cap=%llu MiB "
            "(free=%llu MiB kv=%llu MiB startup=%llu MiB)\n",
            static_cast<unsigned long long>((entry * widest) >> 20),
            static_cast<unsigned long long>(capacity >> 20),
            static_cast<unsigned long long>(free_bytes >> 20),
            static_cast<unsigned long long>(kv_reserve_bytes >> 20),
            static_cast<unsigned long long>(options.startup_planning_headroom_bytes >> 20));
        std::fflush(stderr);
    }
    // The bet is not advisory: when it says the pool should hold more Device memory than the split
    // gave it, and the KV leg still has bytes above its own target to give, the caller is asked to
    // price the arena again. One attempt only (rebind_allowed), and only for a pool the split sized
    // itself - a pinned pool is the caller's number. A re-plan that cannot serve max_context is
    // refused by the caller's own check, so this cannot trade the configured context for the pool.
    const std::uint64_t release =
        bet.kv_pages_bytes < kv_reserve_bytes
            ? static_cast<std::uint64_t>(kv_reserve_bytes) - bet.kv_pages_bytes
            : 0;
    // One expert slot is the smallest release that can seat another expert: a KV figure a few bytes
    // below the reservation is alignment noise, and re-pricing the arena for it would be a re-plan
    // that buys nothing. The second bound is the arena's own contract: a plan below its floor
    // cannot serve max_context, so asking the caller for one is asking for a refusal that costs a
    // second attach. V10-78 makes the bet itself respect that floor, so this is now a second belt;
    // it stays because a tiered KV leg names a floor of zero and may release it all.
    const bool moves_bytes = bet.feasible && bet.expert_pool_bytes > capacity && release >= entry &&
                             bet.kv_pages_bytes >= kv_floor_bytes &&
                             (pool_from_split || capacity == 0);
    if (rebind_allowed && moves_bytes) {
        std::fprintf(stderr,
                     "[plan] capacity: choice=%s(%s) moves %llu MiB from the KV leg to the pool - "
                     "re-solving once\n",
                     core::capacity_bet_name(bet.choice), core::capacity_bet_label(bet.choice),
                     static_cast<unsigned long long>(release >> 20));
        std::fflush(stderr);
        report_capacity_bet("rebound", request, bet, bet.expert_pool_bytes);
        throw CapacityRebindRequest{release, bet};
    }
    if (capacity == 0) {
        // No bet frees a slot: say which one was taken and let the check below fail loud.
        report_capacity_bet("no rebound", request, bet, 0);
        throw std::invalid_argument("expert cache holds less than one expert window (" +
                                    std::to_string(entry * widest) +
                                    " bytes) and the capacity re-solve freed none");
    }
    // The ceiling is aligned like the live capacity so slots_max is always a whole slot count.
    const auto capacity_limit = std::max<std::uint64_t>(
        capacity, static_cast<std::uint64_t>(pool_limit) / entry * entry);
    // The controller's hi bound: attach_expert_cache is the one place that computes the VMM
    // ceiling, and exposing the aligned value keeps the bus from advertising a range this
    // reservation cannot back (19456 MiB is the v8 12.3 ladder, not a property of this machine).
    instance.expert_pool_limit_bytes_ = capacity_limit;
    expert_debug("capacity", capacity, entry);
    auto requirements =
        describe_expert_cache(specs, {.capacity_bytes = capacity,
                                      .capacity_limit_bytes = capacity_limit});
    std::vector<ExpertFileBank> files;
    files.reserve(streams.size() * 3);
    // port (sm_89): the bank description must match the reader that was created above. A host
    // tier has no artifact reader at all, so asking it for one dereferences a null pointer.
    const bool host_tier = instance.expert_host_source != nullptr;
    for (std::size_t i = 0; i < streams.size(); ++i) {
        const auto* stream = streams[i];
        if (runs[i].split) {
            // One file plan per matrix: the entry image carries only that matrix, and the artifact
            // stores its experts either as row blocks of one object or as one object each.
            for (std::size_t role = 0; role < 3; ++role) {
                const auto matrix_role =
                    static_cast<models::text_arch::execution::ExpertMatrixRole>(role);
                std::vector<artifact::ObjectHandle> objects;
                for (const auto object : stream->split_objects(matrix_role)) {
                    objects.push_back(artifact::ObjectHandle{object});
                }
                // A host tier has no artifact reader (`instance.expert_source` is null), so the
                // single-matrix plan has to be built from the object bytes the replica holds.
                if (const char* debug = std::getenv("NINFER_EXPERT_DEBUG"); debug != nullptr) {
                    const auto& shape = stream->split_expert_geometry(matrix_role).shape;
                    std::fprintf(stderr,
                                 "[expert-files] stream=%zu role=%zu rows=%u count=%u objects=%llu,%llu,%llu shape=%llu,%llu",
                                 i, role,
                                 static_cast<unsigned>(
                                     stream->split_layout(matrix_role).region.rows),
                                 stream->count(),
                                 objects.empty() ? 0ULL : objects[0].index,
                                 objects.size() < 2 ? 0ULL : objects[1].index,
                                 objects.size() < 3 ? 0ULL : objects[2].index,
                                 shape.empty() ? 0ULL : shape[0],
                                 shape.size() < 2 ? 0ULL : shape[1]);
                    std::fprintf(stderr, "\n");
                }
                files.push_back(
                    host_tier
                        ? artifact::describe_matrix_expert_objects(
                              objects, stream->split_expert_geometry(matrix_role), stream->count(),
                              static_cast<std::uint32_t>(
                                  stream->split_layout(matrix_role).region.rows),
                              requirements.banks[runs[i].first + role])
                        : artifact::describe_matrix_expert_files(
                              instance.expert_source->reader(), objects,
                              stream->split_expert_geometry(matrix_role), stream->count(),
                              static_cast<std::uint32_t>(
                                  stream->split_layout(matrix_role).region.rows),
                              requirements.banks[runs[i].first + role]));
            }
            continue;
        }
        const auto gate_up = artifact::ObjectHandle{stream->gate_up_object()};
        const auto down    = artifact::ObjectHandle{stream->down_object()};
        const auto gu_rows = static_cast<std::uint32_t>(stream->gate_up_layout().region.rows);
        const auto dn_rows = static_cast<std::uint32_t>(stream->down_layout().region.rows);
        // port (sm_89): an artifact that gives every expert its own object is described expert by
        // expert, which turns the six plane ranges of each expert into one contiguous copy per
        // matrix. A fused artifact repeats one object for the whole bank and keeps the row-range
        // mapping, so both forms stay readable.
        if (stream->per_expert_objects()) {
            std::vector<artifact::ObjectHandle> gate_up_objects;
            std::vector<artifact::ObjectHandle> down_objects;
            gate_up_objects.reserve(stream->count());
            down_objects.reserve(stream->count());
            for (const auto object : stream->gate_up_objects()) {
                gate_up_objects.push_back(artifact::ObjectHandle{object});
            }
            for (const auto object : stream->down_objects()) {
                down_objects.push_back(artifact::ObjectHandle{object});
            }
            files.push_back(host_tier
                                ? artifact::describe_expert_objects(
                                      gate_up_objects, down_objects,
                                      stream->gate_up_expert_geometry(),
                                      stream->down_expert_geometry(),
                                      requirements.banks[runs[i].first])
                                : artifact::describe_expert_files(
                                      instance.expert_source->reader(), gate_up_objects,
                                      down_objects, stream->gate_up_expert_geometry(),
                                      stream->down_expert_geometry(),
                                      requirements.banks[runs[i].first]));
            continue;
        }
        // port (sm_89): the host tier takes the same plan as the device tier. describe_fused_expert_host
        // skipped the object's own offset and the reader's segment walk, so its chunks carried
        // object-relative offsets while every consumer (spans, read_entry) reads them as file
        // absolute - which is why the fused artifact only scored correctly through the copying path
        // that happened to re-read by image offset. The per-expert plan was never affected.
        files.push_back(host_tier
                            ? artifact::describe_fused_expert_host(
                                  gate_up, down, stream->gate_up_parent(), stream->down_parent(),
                                  stream->count(), gu_rows, dn_rows,
                                  requirements.banks[runs[i].first])
                            : artifact::describe_fused_expert_files(
                                  instance.expert_source->reader(), gate_up, down,
                                  stream->gate_up_parent(), stream->down_parent(), stream->count(),
                                  gu_rows, dn_rows, requirements.banks[runs[i].first]));
    }
    expert_debug("files", files.size(), requirements.banks.size());
    // The prediction region's budget: a DECISION (C4), taken here because the region is carved at
    // construction and the numbers it needs are the model's own geometry - the routing width, the
    // number of layers, the runs a layer has and the pool's window per bank. The size is
    // decision 5's answer, not a constant and not a default: `decide_prefetch_slots()` scales the
    // prior by the cold share and the measured rate, and returns 0 when nothing stages on this path.
    //
    // Why 0 by default, stated once more because the carve is not free: the region is taken from the
    // pool's own slots (core/expert_cache.cpp pops them off each bank's free list and reserves
    // `prefetch + ring` per bank), so an armed region shrinks the routed working set by
    // banks*slots*entry_bytes - 20 x 144 x 1.25 MB = 3.6 GiB, thirty percent of the pool, measured
    // 2026-11-16 at 1.54 tok/s against 8.28 without. A region with no prediction source has nothing to
    // stage, so `staging_reachable` is false unless THIS run asked for a source (vram / ring / signal),
    // and decision 5 then answers 0 - which is a result, not a switch.
    std::uint32_t region_slots = 0;
    {
        using namespace models::text_arch::execution;
        PrefetchSignals signals;
        signals.top_k       = static_cast<int>(routed_top_k);
        const auto banks_total = static_cast<std::uint32_t>(requirements.banks.size());
        signals.runs_per_layer = streams.empty() || banks_total == 0
                                     ? 1
                                     : static_cast<int>(banks_total /
                                                        static_cast<std::uint32_t>(streams.size()));
        // `signals.pool_slots_per_bank` is a PER-BANK window (the cache clamps the region to a
        // quarter of it). Replicate ExpertCache's slot-width pricing: align the widest bank
        // image to the cache block, then give every bank an equal byte share. capacity/entry alone
        // prices the widest bank without that block padding and overstated the seat count.
        bool plane_banked = false;
        for (const auto& bank : requirements.banks) {
            if (bank.high.bytes != 0 || bank.scales.bytes != 0 || bank.down_high.bytes != 0 ||
                bank.down_scales.bytes != 0) {
                plane_banked = true;
                break;
            }
        }
        const std::uint64_t block = plane_banked ? std::uint64_t{128} * 1024 : std::uint64_t{4} * 1024;
        const std::uint64_t cache_slot_bytes =
            (requirements.max_entry_bytes + block - 1) / block * block;
        const std::uint64_t per_bank_slots =
            cache_slot_bytes != 0 && banks_total != 0
                ? capacity / (cache_slot_bytes * banks_total)
                : 0;
        signals.pool_slots_per_bank = static_cast<int>(per_bank_slots);
        signals.layers              = static_cast<int>(streams.size());
        const auto asked = [](const char* name) {
            const char* value = std::getenv(name);
            return value != nullptr && *value != '\0' && value[0] != '0';
        };
        const auto asked_off = [](const char* name) {
            const char* value = std::getenv(name);
            return value != nullptr &&
                   (std::strcmp(value, "0") == 0 || std::strcmp(value, "off") == 0);
        };
        const bool explicit_force =
            asked("NINFER_PREFETCH_MODE") || asked("NINFER_PRED_RING") ||
            asked("NINFER_PREFETCH_SIGNAL") || asked("NINFER_PREFETCH_PREDICT") ||
            (std::getenv("NINFER_PREFETCH_SLOTS") != nullptr &&
             std::strtoul(std::getenv("NINFER_PREFETCH_SLOTS"), nullptr, 10) != 0);
        const bool auto_opt_out =
            asked_off("NINFER_PREFETCH") || asked_off("NINFER_PREFETCH_AUTO");
        const bool dynamic_opt_in = prefetch_dynamic_opt_in();
        // Controller estimate of the active seat profile's cold share. No profile / malformed
        // profile means "unknown", which is not evidence and therefore keeps the region off.
        double profile_cold_estimate = -1.0;
        const auto selected_profile = ninfer::expert_profile_selection().profile;
        if (selected_profile.size() > 4 &&
            selected_profile.compare(selected_profile.size() - 4, 4, ".bin") == 0 &&
            signals.pool_slots_per_bank > 0 && banks_total != 0) {
            profile_cold_estimate = ninfer::estimate_profile_cold_share(
                selected_profile, banks_total, static_cast<std::uint32_t>(signals.pool_slots_per_bank));
        }
        ninfer::note_prediction_cold_prior(profile_cold_estimate);
        const bool split_form = signals.runs_per_layer > 1;
        const bool auto_eligible =
            dynamic_opt_in && !explicit_force && !auto_opt_out && split_form &&
            profile_cold_estimate >= ninfer::kAutoPrefetchMinColdShare;
        signals.staging_reachable = explicit_force || auto_eligible;
        if (auto_eligible) { signals.cold_share = profile_cold_estimate; }
        // The region is carved before the dynamic StateImage store exists; size the static carve
        // for the configured lane ceiling here. The runtime plan below re-reads the CURRENT
        // dynamic state count every layer, so demand/cutoff follow grow/shrink at run time.
        signals.lanes = std::max(1U, options.max_concurrency);
        note_prefetch_signals(signals);
        const auto sizing = decide_prefetch_slots();
        // P1.2/P2.2: the region is zero when the plan asked for nothing, and that is the only reason
        // it can be zero now. `core::device_prefetch_consumer_present()` used to be the rule that held
        // the line at zero because the Device form placed nothing; P2.2 gave the region a real
        // consumer (`ops::moe_prefetch_select` + the pool's adoption), so the predicate is true and
        // the carve follows decision 5 like any other line - which means "nothing asked to stage" is
        // still zero, twice over: `staging_reachable` gates the ask, and the size is the model's
        // geometry times the measured rate.
        region_slots = (signals.staging_reachable && core::device_prefetch_consumer_present())
                           ? static_cast<std::uint32_t>(sizing.slots_per_bank)
                           : 0;
        // NINFER_PREFETCH_SLOTS was the escape hatch that used to carve a region with no consumer
        // (which then read as "the policy chose nothing"). With a consumer present it names the
        // region's size, clamped by the CONTROLLER's own ceiling (prefetch_slot_ceiling) so an
        // override cannot name slots the pool does not have - and so the override and the policy
        // cannot drift apart about what that ceiling is. It also still sizes the host read-ahead
        // band (host_expert_residency.h), which is why the line says both.
        if (const char* slots = std::getenv("NINFER_PREFETCH_SLOTS");
            slots != nullptr && *slots != '\0' && std::strtoul(slots, nullptr, 10) != 0) {
            const auto forced = prefetch_slots_forced();
            if (core::device_prefetch_consumer_present() && forced > 0) {
                const auto ceiling =
                    models::text_arch::execution::prefetch_slot_ceiling(signals.pool_slots_per_bank);
                region_slots = static_cast<std::uint32_t>(std::min(forced, ceiling));
            }
            std::fprintf(stderr,
                         "[ctl] prefetch: NINFER_PREFETCH_SLOTS=%s -> region=%u slot(s)/bank "
                         "(clamped to a quarter of a bank's window; a region index names one of the "
                         "pool's own slots). Device region only - the host read-ahead band has its "
                         "own knob, NINFER_HOST_PREFETCH_SLOTS (ledger 100)\n",
                         slots, region_slots);
            std::fflush(stderr);
        }
        std::string prefetch_decision;
        std::string prefetch_reason;
        if (explicit_force) {
            prefetch_decision = "env-override";
            prefetch_reason = "explicit NINFER_PREFETCH*/PRED_RING/PREFETCH_SIGNAL override";
        } else if (auto_opt_out) {
            prefetch_decision = "auto-off";
            prefetch_reason = "NINFER_PREFETCH=0 / NINFER_PREFETCH_AUTO=0 opt-out";
        } else if (!dynamic_opt_in) {
            prefetch_decision = "auto-off";
            prefetch_reason =
                "automatic prefetch trials disabled after P0 soak (0.70% hit, negative net "
                "benefit); set NINFER_PREFETCH_SLOTS=N or NINFER_PREFETCH_DYNAMIC=1 to opt in";
        } else if (!split_form) {
            prefetch_decision = "auto-off";
            prefetch_reason = "fused form has no host route-history source";
        } else if (profile_cold_estimate < 0.0) {
            prefetch_decision = "auto-off";
            prefetch_reason = "no seat profile/cold-share evidence";
        } else if (profile_cold_estimate < ninfer::kAutoPrefetchMinColdShare) {
            prefetch_decision = "auto-off";
            prefetch_reason = "profile cold share " + std::to_string(profile_cold_estimate) +
                              " below auto threshold " +
                              std::to_string(ninfer::kAutoPrefetchMinColdShare);
        } else if (region_slots == 0) {
            prefetch_decision = "auto-off";
            prefetch_reason = "cost model sized 0 slots for cold share " +
                              std::to_string(profile_cold_estimate);
        } else {
            prefetch_decision = "auto-on";
            prefetch_reason = "split form + profile cold share " +
                              std::to_string(profile_cold_estimate) +
                              " >= auto threshold " +
                              std::to_string(ninfer::kAutoPrefetchMinColdShare);
        }
        bool history_auto = false, residual_auto = false, pred_ring_auto = false;
        std::string source = "off", source_decision = "auto-off", source_reason;
        bool pred_ring_enabled = false;
        std::string pred_ring_decision = "auto-off", pred_ring_reason;
        if (region_slots == 0) {
            source_reason = "no prediction region carved";
            pred_ring_reason = "no prediction region/source selected";
        } else if (explicit_force) {
            const char* sig = std::getenv("NINFER_PREFETCH_SIGNAL");
            source = (sig != nullptr && std::strcmp(sig, "prev") == 0)
                         ? "prev"
                         : ((asked("NINFER_PREFETCH_PREDICT") || asked("NINFER_PRED_RING"))
                                ? "residual"
                                : "off");
            source_decision = "env-override";
            source_reason = "explicit environment override";
            pred_ring_enabled = asked("NINFER_PRED_RING");
            pred_ring_decision = "env-override";
            pred_ring_reason = pred_ring_enabled ? "NINFER_PRED_RING override"
                                                 : "NINFER_PRED_RING not set; ring not armed";
        } else {
            // Auto: the split form keeps the previous step's host route history per stream, so the
            // controller can stage predictions with zero extra router kernel. That source does not
            // need the device hand-off ring; pred_ring stays off by the same decision.
            history_auto = true;
            source = "prev";
            source_decision = "auto-on";
            source_reason = "controller selected previous-step host history (split form; no extra kernel)";
            pred_ring_enabled = false;
            pred_ring_decision = "auto-off";
            pred_ring_reason = "source=prev uses host history; device hand-off ring not required";
        }
        ninfer::note_prediction_auto_flags(history_auto, residual_auto, pred_ring_auto);
        ninfer::mutate_prediction_policy_observation([&](auto& obs) {
            obs.prefetch_region_enabled = region_slots != 0;
            obs.prefetch_region_slots = region_slots;
            obs.cold_share_estimate = profile_cold_estimate;
            obs.active_lanes = ninfer::current_dynamic_state_lanes();
            obs.prefetch_decision = prefetch_decision;
            obs.prefetch_reason = prefetch_reason;
            obs.source = source;
            obs.source_decision = source_decision;
            obs.source_reason = source_reason;
            obs.pred_ring_enabled = pred_ring_enabled;
            obs.pred_ring_decision = pred_ring_decision;
            obs.pred_ring_reason = pred_ring_reason;
            obs.expert_ring_enabled = ninfer::prediction_expert_ring_auto();
            obs.expert_ring_decision = "auto-off";
            obs.device_admit_ring_enabled = ninfer::prediction_device_admit_ring_auto();
            obs.device_admit_ring_decision = "auto-off";
            obs.ring2_enabled = ninfer::prediction_ring2_auto();
            obs.ring2_decision = "auto-off";
        });
        std::fprintf(stderr,
                     "[ctl] prefetch: region=%u slot(s)/bank reason=%d (top_k=%d pool=%u/bank "
                     "runs=%d layers=%d lanes=%d staging=%d) decision=%s cold_est=%.4f "
                     "source=%s reason=\"%s\" - carved from the routed set, not extra memory\n",
                     region_slots, sizing.reason, signals.top_k, signals.pool_slots_per_bank,
                     signals.runs_per_layer, signals.layers, signals.lanes,
                     int(signals.staging_reachable), prefetch_decision.c_str(),
                     profile_cold_estimate, source.c_str(), prefetch_reason.c_str());
        std::fflush(stderr);
    }
    requirements.config.prefetch_slots_per_bank = region_slots;
    instance.expert_cache = std::make_unique<ExpertCache>(
        specs, requirements, device, std::span<const ExpertBankPair>{}, files,
        source);
    for (std::size_t i = 0; i < streams.size(); ++i) {
        const auto first = runs[i].first;
        if (!runs[i].split) {
            streams[i]->attach(*instance.expert_cache, first, requirements.banks[first]);
            continue;
        }
        // port (sm_89): one cache run per matrix. `bank_` becomes the gate run, which is the
        // layer's identity; the three tables are reachable through the stream's split accessors.
        streams[i]->attach_split(*instance.expert_cache, first, requirements.banks[first], first + 1,
                                 requirements.banks[first + 1], first + 2,
                                 requirements.banks[first + 2]);
    }
    expert_debug("attached", instance.expert_cache->capacity_bytes(),
                 instance.expert_cache->windows());
    // port (sm_89): one line that makes the expert tier observable without a debugger.
    // Size the host tier from what one pass actually reads. The CPU half of a split layer computes
    // every routed expert the pool does not keep, and a prefill of many tokens routes (nearly) every
    // expert of the layer, so one layer can touch the whole non-resident part of a bank - not just
    // the top-k of a decode step. Two layers of that is the floor the arena needs: one call must
    // never evict its own slots, and a second layer of headroom keeps the next call from throwing
    // away what the previous one still points at.
    //
    // Everything colder than that is served by the artifact, and on a machine where the model fits
    // in RAM the OS page cache absorbs it - which is why the arena no longer has to be sized to the
    // model. Measured: 600 MiB of arena and 4 GiB of arena give the same 14 ms of ensure per token
    // once the reads go through the cache.
    //
    // The routed top-k is printed beside it because it is the decode-side working set: at one token
    // the CPU reads top_k - kept per layer, which is why the same arena is mostly idle in decode and
    // full in prefill.
    std::uint64_t host_want = 0;
    std::uint64_t host_kept = 0;
    std::uint64_t host_layer = 0;
    std::uint64_t widest_count = 0;
    std::uint64_t streamed_banks = 0;
    // port (sm_89), ledger 98: the complement and the layer floor are priced per bank, at the same
    // stride the host tier lays that bank out at (HostExpertResidency::slot_bytes_for). Charging
    // every bank the WIDEST bank's slot is what made this ask 49024 MiB for a 40979 MiB payload;
    // per bank it is 32018 MiB (measured, ledger 98), which is the number the tier can hold.
    std::uint64_t complement_bytes = 0;
    std::uint64_t layer_bytes_max = 0;
    std::uint64_t streamed_stride_sum = 0;
    for (std::size_t index = 0; index < requirements.banks.size(); ++index) {
        const auto& bank = requirements.banks[index];
        if (bank.resident) { continue; }
        ++streamed_banks;
        widest_count = std::max<std::uint64_t>(widest_count, bank.count);
        const auto stride =
            models::text_arch::execution::HostExpertResidency::slot_bytes_for(bank.entry_bytes);
        streamed_stride_sum += stride;
        // Each bank is charged only the seats the pool gives it. Per-bank pricing means one bank may
        // be much wider than the rest, so the pool-wide number understates the narrower banks' share
        // and would size the host tier for a tier that is not actually short.
        const auto seats =
            instance.expert_cache->resident_capacity(static_cast<std::uint32_t>(index));
        const auto kept = std::min<std::uint64_t>(seats, static_cast<std::uint64_t>(routed_top_k));
        host_kept += kept;
        // The tier's real complement: what the pool has no seat for at all. `kept` above is the
        // decode working set (top_k), which is the right number for "is the pool warm enough" but
        // not for "how much RAM would hold the rest" - the pool keeps seats beyond top_k.
        const auto missing = bank.count > seats ? static_cast<std::uint64_t>(bank.count) - seats : 0;
        layer_bytes_max = std::max(layer_bytes_max, missing * stride);
        complement_bytes += missing * stride;
        host_layer = std::max<std::uint64_t>(host_layer, std::uint64_t{bank.count} - kept);
    }
    // port (sm_89): the warm budget is the model's own complement, not a two-layer guess.
    //
    // The old formula was `host_layer * 2 * slot_bytes`, which says "keep two layers of headroom
    // so a fill cannot evict itself". That is the right size for a model the Device mostly holds
    // (35B: complement 0, so the tier is not allocated at all), and the wrong size for one it does
    // not: Flash-Next's complement is 55200 of 73728 experts (67.5 GiB), and two layers buy a 2/48
    // hit window - measured 5.84 tok/s prefill, 3.16 tok/s decode, with 91 GiB of the RAM partition
    // unused. What the tier needs is what would hold the complement; what it may take is bounded by
    // RAM in host_expert_arena_bytes(). The layer floor stays so one prefill fill always fits (a
    // fill larger than the stripe throws, see HostExpertResidency::fill_locked).
    const auto banks_per_layer =
        streams.empty() ? std::uint64_t{1}
                        : std::max<std::uint64_t>(
                              1, static_cast<std::uint64_t>(requirements.banks.size()) /
                                     static_cast<std::uint64_t>(streams.size()));
    const auto layer_bytes = layer_bytes_max * banks_per_layer;
    host_want = std::max(layer_bytes, complement_bytes);
    // P1: the per-layer frozen set is a placement, so its capacity is a formula rather than a
    // working-set estimate. S is the complement of what the pool holds; D is whatever is left of
    // that complement, with at least one decode step's routes as headroom. S+D covers every expert
    // the Device does not keep, which is the only state in which a layer has no CPU route.
    const bool freeze_mode = [] {
        const char* value = std::getenv("NINFER_HOST_FREEZE");
        return value != nullptr && value[0] != '\0' && value[0] != '0';
    }();
    // V13-AT: the load-time complement fill. With the tier sized for the whole payload, every expert
    // any pass can route is already in RAM before the first token, so the prefill's per-layer read
    // leg is gone and the pass is PCIe-bound. Measured on the 4052-token prompt with the tier at
    // 26000..33000 MiB: the second pass dropped 2051 ms -> 1695 -> 1334 ms as the residual fill
    // shrank, and the residual was eviction order, not capacity. Filling at load removes both, at
    // the price of one full read of the payload while the weights are being uploaded.
    // Default on as of V13-AU: the alternative is paying that fill again on every pass, and the tier
    // is sized from the payload anyway. `NINFER_HOST_PRELOAD=0` restores the lazy tier.
    const bool preload_mode = [] {
        const char* value = std::getenv("NINFER_HOST_PRELOAD");
        if (value == nullptr || value[0] == '\0') { return true; }
        return value[0] != '0';
    }();
    std::uint64_t freeze_s = 0, freeze_d = 0;
    if (freeze_mode) {
        const auto device = std::min<std::uint64_t>(
            instance.expert_cache->resident_capacity(), widest_count);
        const auto complement = widest_count > device ? widest_count - device : 0;
        if (const char* value = std::getenv("NINFER_WARM_STATIC_SLOTS");
            value != nullptr && *value != '\0') {
            freeze_s = std::min<std::uint64_t>(std::strtoull(value, nullptr, 10), complement);
        } else {
            freeze_s = complement;
        }
        freeze_d = std::max<std::uint64_t>(8, complement - freeze_s);
        if (streamed_banks != 0) {
            // Each bank's stripe slot costs that bank's own stride (ledger 98).
            host_want = (freeze_s + freeze_d) * streamed_stride_sum;
        }
        // The freeze route wants the read-ahead on: its D is deliberately smaller than the
        // complement, so a predicted expert that arrives before its route is a fill the layer does
        // not wait for. Only the worker switch is set here; the SIZE is left to the tier
        // (NINFER_PREFETCH_SLOTS would also carve the Device prediction region, which this mode does
        // not want), so the tier's own default applies.
        if (std::getenv("NINFER_PREFETCH") == nullptr) {
            _putenv_s("NINFER_PREFETCH", "1");
        }
    }
    // port (sm_89): 1y.7 step two - the warm tier stops taking a share of free RAM on its own and
    // asks the ledger, which is the one place that can see every tier at once. The number it grants
    // is computed exactly as before (working-set estimate, RAM share, explicit override), so this
    // step is behaviour-neutral; what changes is that the amount is now accounted and printed
    // beside the other two tiers instead of being decided in isolation.
    // 13.4/Q53: the warm tier is three budgets, not one arena with auxiliaries carved out of it.
    // Routed is granted first; prefetch and the second-chance band get what is left. Enabling either
    // auxiliary therefore cannot shrink the routed working set - the failure mode that made "more
    // cache" mean "less warm tier".
    // port (sm_89), ledger 99: the MODE DECISION comes before the ask, because it is what says which
    // question the ask answers. A pinned tier is a CACHE and the half-share is right for it: it must
    // leave RAM for the artifact pages it still streams from. A pageable tier is RESIDENCY - it
    // exists precisely to hold the whole payload, and its block is committed one slot per fill, so a
    // large ask costs address space and nothing else. Clipping that ask to half of usable RAM is what
    // held arm C at 22.4 GiB / 35344 slots while the complement costs 32018 MiB. The rule itself is
    // still `choose_host_tier_mode` (host_arena_budget.h, with its unit test), asked earlier so the
    // grant below can use its answer instead of only its name.
    const HostTierFacts tier_facts{
        .payload_bytes     = host_want,
        .free_bytes        = current_free_host_bytes(),
        .device_pool_bytes = instance.expert_cache->capacity_bytes(),
        // Ledger 117: also in layers, because a pageable tier larger than the working set a layer can
        // reuse is slower than a small one (every seat past it is a page the fill has to fault in and
        // never reads again). `layer_bytes` above is one layer's experts at their slot strides.
        .layer_bytes       = layer_bytes,
    };
    const auto             tier      = choose_host_tier_mode(
        tier_facts, std::getenv("NINFER_EXPERT_HOST_MODE"));
    const bool residency = tier.mode == HostTierMode::pageable;
    const auto dynamic_margin_bytes = [] {
        const char* text = std::getenv("NINFER_HOST_DYNAMIC_MARGIN_MIB");
        std::uint64_t mib =
            text != nullptr && *text != '\0' ? std::strtoull(text, nullptr, 10) : 16384;
        mib = std::max<std::uint64_t>(8192, std::min<std::uint64_t>(16384, mib));
        return mib << 20;
    };
    const std::uint64_t pageable_margin = dynamic_margin_bytes();
    const std::uint64_t pageable_cap =
        tier_facts.free_bytes > pageable_margin ? tier_facts.free_bytes - pageable_margin : 0;
    std::uint64_t routed_ask = [&] {
        // User resource rule: when expert weights do not fit host RAM, reserve a free-RAM
        // safety margin (default16GiB, clamp8-16) and let the lazy window read misses from
        // artifact/SSD. Pageable dynamic scenes must skip the preload/freeze full-payload
        // bypass and must never expand slots to make an exact static partition "feasible".
        if (residency && std::getenv("NINFER_EXPERT_HOST_ARENA_MB") == nullptr) {
            return std::min(host_want, std::min(pageable_cap, tier.want_bytes));
        }
        // The freeze formula is the budget: bypass the working-set clamp, which would cut a
        // complement-sized tier (about 12 GiB here) down to 4 GiB and silently turn the static set
        // back into a churning one. An explicit override still wins, so an experiment can ask for
        // less and watch S get clamped instead.
        if ((freeze_mode || preload_mode) && std::getenv("NINFER_EXPERT_HOST_ARENA_MB") == nullptr) {
            return host_want;
        }
        // ledger 99: `residency` selects the share rule - the payload for a pageable residence, half
        // of usable RAM for a pinned cache (which is what this function has always done).
        const auto ask = host_expert_arena_bytes(host_want, residency);
        // Ledger 117: the pageable residence is also clipped to the working set a layer can reuse
        // (host_arena_budget.h:host_tier_pageable_want). The payload is the whole complement - 32018
        // MiB here - but the tier only ever holds the layers the pipeline is inside, and every seat
        // past that is a page nothing has touched, so each fill faults it in and never reads it again:
        // measured, 32018 MiB of tier ran the RAM leg at 4.4 GB/s and cost 113 ms/layer, 6000-9000 MiB
        // ran it at ~10 GB/s and cost 65-90 ms/layer (same binary, same prompt). An explicit
        // NINFER_EXPERT_HOST_ARENA_MB still wins.
        if (residency && std::getenv("NINFER_EXPERT_HOST_ARENA_MB") == nullptr) {
            return std::min<std::uint64_t>(ask, tier.want_bytes);
        }
        return ask;
    }();
    // port (sm_89): lock only what this box can lock without taking the WDDM shared budget
    // hostage. Strata's Windows default is `STRATA_ARENA_PIN_GIB=29`, a pin-by-need prefix with a
    // 640+160 MiB reserve (docs/DETAILS.md:295-298); the same 29 GiB is this block's lock budget.
    //
    // Two consumers, two rules (measured on the qwen4exp 24-id gate prompt, three runs each):
    //  - the registered-mapped alias (static seats / `NINFER_TIER_ALIAS`) needs the WHOLE block
    //    pinned and mapped, so the budget caps the payload itself: 32,018 -> 29,696 MiB, and the
    //    static seat plan (49,024 slots) still fits;
    //  - the plain upload tier keeps its whole-pin arm: a partial pin (29 GiB prefix + pageable
    //    tail) was measured equal in throughput (decode 32.5 vs 32.3 tok/s, prefill 36.5 vs 36.2)
    //    but its first preheat fill HUNG after `[experts] host tier` with the process idle - the
    //    pageable-tail fill path (host_expert_residency.h:377 `the rest is pageable and staged`)
    //    deadlocks before the first token, so the plain path stays whole-pin until that is fixed.
    // Shrinking the payload instead was also a regression (decode 30.2, prefill 33.1) because the
    // tier then holds fewer experts, so the budget stays out of the plain path.
    // `NINFER_HOST_ARENA_GIB` names another budget; an explicit `NINFER_EXPERT_HOST_ARENA_MB`
    // keeps its exact meaning and wins over it.
    const bool mapped_alias = std::getenv("NINFER_TIER_ALIAS") != nullptr ||
                              std::getenv("NINFER_HOST_STATIC_SEATS") != nullptr;
    // 2026-12-08: THE STARTUP MEMORY GUARD (host_arena_budget.h carries the rule and its unit test).
    // Twice this box has parked on LoadModel while the host tier asked for a 29-30 GiB pin: the
    // mapped registration exhausted the WDDM shared budget, and every thread - once the desktop's own
    // budget went with it, the desktop too - stopped in a kernel wait. That state is unrecoverable
    // without a hard cycle, so it must not be entered: the snapshot below is taken ONCE, here, and
    // the pinned admission further down never asks for more than it can back. Unreadable memory is
    // not empty memory: a platform that cannot report RAM and commit keeps the whole ask.
    HostMemoryFacts host_facts;
    host_facts.phys_avail_bytes      = current_free_host_bytes();
    host_facts.commit_headroom_bytes = current_commit_headroom_bytes();
    const bool          host_guard_measurable = host_pin_measurable(host_facts);
    const std::uint64_t host_pin_limit        = host_pin_allowance(host_facts);
    // Round 20: model-derived mapped-alias lock budget. The pin budget is the model's own host
    // complement ask clipped by the measured startup guard allowance, instead of the fixed 29 GiB
    // Strata Windows default (see host_pin_budget_derived). The old constant cut MTP bf16
    // (31017 MiB) and C8 fp8 (30895 MiB) below the full complement, which disabled the static
    // seat plan; a smaller model never needed 29 GiB. The guard admission below is unchanged:
    // the derived budget can only ask what the snapshot can back. `NINFER_HOST_ARENA_GIB` still
    // names another budget, and an explicit `NINFER_EXPERT_HOST_ARENA_MB` still wins over it.
    std::uint64_t lock_budget =
        host_pin_budget_derived(routed_ask, host_guard_measurable, host_pin_limit);
    bool lock_budget_explicit = false;
    {
        if (const char* budget_gib = std::getenv("NINFER_HOST_ARENA_GIB");
            budget_gib != nullptr && *budget_gib != '\0') {
            lock_budget = std::strtoull(budget_gib, nullptr, 10) << 30;
            lock_budget_explicit = true;
        }
        if (!residency && mapped_alias && routed_ask > lock_budget &&
            std::getenv("NINFER_EXPERT_HOST_ARENA_MB") == nullptr) {
            if (lock_budget_explicit) {
                std::fprintf(stderr,
                             "[ctl] host arena capped: %llu MiB -> %llu MiB (registered-mapped "
                             "alias; lock budget %llu MiB from NINFER_HOST_ARENA_GIB)\n",
                             static_cast<unsigned long long>(routed_ask >> 20),
                             static_cast<unsigned long long>(lock_budget >> 20),
                             static_cast<unsigned long long>(lock_budget >> 20));
            } else {
                std::fprintf(stderr,
                             "[ctl] host arena capped: %llu MiB -> %llu MiB (registered-mapped "
                             "alias; model-derived pin budget: host complement %llu MiB, guard "
                             "allowance %llu MiB)\n",
                             static_cast<unsigned long long>(routed_ask >> 20),
                             static_cast<unsigned long long>(lock_budget >> 20),
                             static_cast<unsigned long long>(routed_ask >> 20),
                             static_cast<unsigned long long>(host_pin_limit >> 20));
            }
            std::fflush(stderr);
            routed_ask = lock_budget;
        } else if (!residency && mapped_alias && !lock_budget_explicit &&
                   std::getenv("NINFER_EXPERT_HOST_ARENA_MB") == nullptr) {
            if (host_guard_measurable) {
                std::fprintf(stderr,
                             "[ctl] host pin budget: model-derived %llu MiB (host complement "
                             "%llu MiB, guard allowance %llu MiB)\n",
                             static_cast<unsigned long long>(lock_budget >> 20),
                             static_cast<unsigned long long>(routed_ask >> 20),
                             static_cast<unsigned long long>(host_pin_limit >> 20));
            } else {
                std::fprintf(stderr,
                             "[ctl] host pin budget: model-derived %llu MiB (host complement "
                             "%llu MiB, guard unmeasured)\n",
                             static_cast<unsigned long long>(lock_budget >> 20),
                             static_cast<unsigned long long>(routed_ask >> 20));
            }
            std::fflush(stderr);
        }
    }
    std::uint64_t prefetch_bytes = readahead_bytes(requirements.banks);
    std::uint64_t second_chance_ask = second_chance_budget_bytes(requirements.banks);
    // ledger 100: ONE line that says which knob each of the two prefetch regions took its number
    // from. They used to share NINFER_PREFETCH_SLOTS, which made every host-band experiment a
    // Device experiment (32 there: pool residency 24704 -> 20096, 12.6 -> 2.4 prefill). Device =
    // NINFER_PREFETCH_SLOTS (carved from the routed seats); host band = NINFER_HOST_PREFETCH_SLOTS
    // (falling back to the old name). NINFER_PREFETCH gates both.
    {
        const char* device_source =
            std::getenv("NINFER_PREFETCH_SLOTS") != nullptr &&
                    *std::getenv("NINFER_PREFETCH_SLOTS") != '\0'
                ? "NINFER_PREFETCH_SLOTS"
                : "controller(decision 5)";
        const auto host_band =
            models::text_arch::execution::HostExpertResidency::prefetch_slots_from_env();
        std::fprintf(stderr,
                     "[ctl] prefetch knobs: device region=%u slot(s)/bank from %s | host "
                     "read-ahead=%u slot(s)/bank from %s (gate NINFER_PREFETCH=%s)\n",
                     region_slots, device_source, host_band,
                     models::text_arch::execution::HostExpertResidency::prefetch_slots_source(),
                     std::getenv("NINFER_PREFETCH") != nullptr ? "on" : "off");
        std::fflush(stderr);
    }
    // P0.1: allocate first, size second. A model whose Device pool holds every layer never builds a
    // host tier, so it must not hold a mapping it will not use - hence the same `short_pool` test
    // the attach below uses, asked before the block exists rather than after.
    bool short_pool = false;
    for (std::size_t index = 0; index < requirements.banks.size(); ++index) {
        const auto& bank = requirements.banks[index];
        if (bank.resident) { continue; }
        if (instance.expert_cache->resident_capacity(static_cast<std::uint32_t>(index)) <
            bank.count) {
            short_pool = true;
        }
    }
    const bool host_tier_wanted = short_pool && !streams.empty();
    std::uint64_t host_ask = routed_ask + prefetch_bytes + second_chance_ask;
    if (host_tier_wanted && residency &&
        std::getenv("NINFER_EXPERT_HOST_ARENA_MB") == nullptr) {
        std::fprintf(stderr,
                     "[host] pageable dynamic window: free=%llu MiB margin=%llu MiB cap=%llu MiB "
                     "grant=%llu MiB payload=%llu MiB; lazy window, misses read artifact/SSD on demand\n",
                     static_cast<unsigned long long>(tier_facts.free_bytes >> 20),
                     static_cast<unsigned long long>(pageable_margin >> 20),
                     static_cast<unsigned long long>(pageable_cap >> 20),
                     static_cast<unsigned long long>(host_ask >> 20),
                     static_cast<unsigned long long>(host_want >> 20));
        std::fflush(stderr);
    }
    models::text_arch::execution::HostArenaBlock host_block;
    if (host_tier_wanted) {
        // An explicitly named size is asked for as named (P0.3: a refusal there is the caller's
        // error, not something to step around). Everything else steps down until it fits.
        const char* explicit_mb = std::getenv("NINFER_EXPERT_HOST_ARENA_MB");
        const bool  exact_size  = explicit_mb != nullptr && *explicit_mb != '\0' &&
                                 std::strtoull(explicit_mb, nullptr, 10) != 0;
        // User resource rule: when weights do not fit host RAM, leave a free-RAM safety margin and
        // let the lazy host window read misses from the artifact/SSD on demand. In particular a
        // pageable dynamic scene must never let a pageable grant expand slots to make an exact
        // static partition "feasible" and then preheat the whole complement.
        const bool pageable_dynamic_budget = residency;
        if (pageable_dynamic_budget) {
            const std::uint64_t free_bytes = tier_facts.free_bytes;
            const std::uint64_t margin_bytes = pageable_margin;
            const std::uint64_t budget = pageable_cap;
            if (!exact_size && host_ask > budget) {
                const std::uint64_t before = host_ask;
                routed_ask = std::min(routed_ask, budget);
                prefetch_bytes = 0;
                second_chance_ask = 0;
                host_ask = routed_ask;
                std::fprintf(stderr,
                             "[host] pageable dynamic budget capped: free=%llu MiB margin=%llu MiB "
                             "plan=%llu -> %llu MiB; lazy window, misses read artifact/SSD on demand\n",
                             static_cast<unsigned long long>(free_bytes >> 20),
                             static_cast<unsigned long long>(margin_bytes >> 20),
                             static_cast<unsigned long long>(before >> 20),
                             static_cast<unsigned long long>(host_ask >> 20));
                std::fflush(stderr);
            } else {
                std::fprintf(stderr,
                             "[host] pageable dynamic budget: free=%llu MiB margin=%llu MiB "
                             "plan=%llu MiB; lazy window, misses read artifact/SSD on demand\n",
                             static_cast<unsigned long long>(free_bytes >> 20),
                             static_cast<unsigned long long>(margin_bytes >> 20),
                             static_cast<unsigned long long>(host_ask >> 20));
                std::fflush(stderr);
            }
        }
        // port (sm_89): which arena architecture this construction gets. The rule is arithmetic on
        // two measured numbers (payload vs free RAM after the reserve) and lives in
        // host_arena_budget.h with its unit test, so the log line below and the test cannot drift.
        // The answer was taken above (ledger 99), because the grant it implies depends on the mode.
        const char* chosen = residency ? "pageable" : "pinned";
        std::fprintf(stderr,
                     "[ctl] host tier: mode=%s reason=%s | payload=%llu MiB free=%llu MiB reserve=%llu "
                     "MiB pool=%llu MiB | grant=%llu MiB plan=%llu MiB (aux read-ahead %llu + "
                     "second-chance %llu)%s\n",
                     chosen, tier.reason,
                     static_cast<unsigned long long>(tier_facts.payload_bytes >> 20),
                     static_cast<unsigned long long>(tier_facts.free_bytes >> 20),
                     static_cast<unsigned long long>(
                         host_tier_reserve_bytes(tier_facts.free_bytes) >> 20),
                     static_cast<unsigned long long>(tier_facts.device_pool_bytes >> 20),
                     static_cast<unsigned long long>(routed_ask >> 20),
                     static_cast<unsigned long long>(host_ask >> 20),
                     static_cast<unsigned long long>(prefetch_bytes >> 20),
                     static_cast<unsigned long long>(second_chance_ask >> 20),
                     exact_size ? " [NINFER_EXPERT_HOST_ARENA_MB named]" : "");
        std::fflush(stderr);
        if (tier.mode == HostTierMode::pageable) {
            // The block is what the plan will address - routed plus the auxiliaries - not the payload
            // alone. A block of only the payload would make the tier trim its own read-ahead and
            // second-chance grants back off (`[warm] arena block trims the tier`) purely because the
            // reservation was sized by a different formula than the budget handed to it. Committed per
            // slot, so the unused tail is address space; an explicit size keeps its meaning (it names
            // the routed range, exactly as the pinned path does).
            host_block = allocate_pageable_host_arena(host_ask);
        } else {
            // V13-AB: the pinned mode locks a prefix (the whole grant by default; NINFER_HOST_PIN_GIB
            // names another) and leaves the tail pageable. Two measured facts decide this: the Device
            // alias a mapped block publishes is worth 397.6 tok/s against 968.6 for the same bytes
            // uploaded, and a refused 31.6 GiB registration on a 64 GiB box is the reason Strata
            // registers layer slices at all. `NINFER_HOST_FULL_PIN=1` keeps the whole-block arm
            // when the block fits the WDDM shared segment and the memory guard; an explicit
            // NINFER_HOST_FULL_PIN=0 opts out (it used to read as present whatever its value).
            const char* full_pin_env = std::getenv("NINFER_HOST_FULL_PIN");
            const bool  full_pin     = full_pin_env != nullptr && full_pin_env[0] != '\0' &&
                                   full_pin_env[0] != '0';
            // The pin guard below admits at most `host_pin_limit` (free RAM and commit headroom less
            // the 12+4 GiB reserves). The optional read-ahead band is most of a tight plan (10.6 of
            // 26.9 GiB measured here), and it does not have to be resident for the static-seat plan
            // to be valid: a smaller read-ahead grant means fewer prefetched slots a bank, exactly
            // as a smaller routed grant means fewer seats. Trim that first and then the routed band
            // so a box whose free RAM moved (WSL's VM, a browser, a deleted file's page cache) does
            // not fail the whole start; the trimmed grant is what the static seat plan sizes to.
            if (!full_pin && !exact_size && mapped_alias && host_guard_measurable &&
                host_ask > host_pin_limit) {
                const std::uint64_t before = host_ask;
                const std::uint64_t room =
                    host_pin_limit > second_chance_ask ? host_pin_limit - second_chance_ask : 0;
                std::uint64_t routed_trim = 0;
                if (routed_ask > room) {
                    routed_trim    = routed_ask - room;
                    routed_ask     = room;
                    prefetch_bytes = 0;
                } else if (prefetch_bytes > room - routed_ask) {
                    prefetch_bytes = room - routed_ask;
                }
                host_ask = routed_ask + prefetch_bytes + second_chance_ask;
                std::fprintf(stderr,
                             "[ctl] host tier trimmed to fit the pin allowance: plan %llu -> %llu "
                             "MiB (routed %llu MiB%s, aux read-ahead %llu MiB); the static seats size "
                             "to the grant\n",
                             static_cast<unsigned long long>(before >> 20),
                             static_cast<unsigned long long>(host_ask >> 20),
                             static_cast<unsigned long long>(routed_ask >> 20),
                             routed_trim != 0 ? " (trimmed)" : "",
                             static_cast<unsigned long long>(prefetch_bytes >> 20));
                std::fflush(stderr);
            }
            const std::uint64_t layers =
                banks_per_layer == 0
                    ? 1
                    : std::max<std::uint64_t>(1, static_cast<std::uint64_t>(requirements.banks.size()) /
                                                     banks_per_layer);
            const std::uint64_t layer_slice = host_ask / layers;
            const std::string host_guard_allowance =
                host_guard_measurable ? std::to_string(host_pin_limit >> 20) + " MiB" : "unknown";
            std::fprintf(stderr,
                         "[ctl] host memory guard: free phys=%llu MiB | commit headroom=%s | "
                         "allowance=%s | pin ask=%llu MiB (reserves 12288 + 4096 MiB)\n",
                         static_cast<unsigned long long>(host_facts.phys_avail_bytes >> 20),
                         host_facts.commit_headroom_bytes.has_value()
                             ? (std::to_string(*host_facts.commit_headroom_bytes >> 20) + " MiB").c_str()
                             : "unknown",
                         host_guard_allowance.c_str(),
                         static_cast<unsigned long long>(host_ask >> 20));
            std::fflush(stderr);
            // WDDM shared-segment pin cap (Strata 67c2a95ce "cap only CUDA-pinned complement
            // prefix under WDDM", with the automatic Windows pin ceiling / 2 GiB refusal backoff
            // from e24c03943). A CUDA-pinned host page is charged to the GPU's non-local WDDM
            // segment as well as to the process commit; GlobalMemoryStatusEx does not show that
            // segment. The limit caps ONLY the CUDA-pinned prefix: the rest of the arena stays in
            // host RAM as the pageable tail, so the expert budget is neither cut nor failed. A
            // mapped alias or a freeze placement needs the whole block registered and keeps the
            // existing whole-pin semantics. NINFER_WDDM_PIN_CAP=0 restores the pre-port choices;
            // NINFER_WDDM_SHARED_RESERVE_MIB names the reserve kept for later mapped buffers
            // (Strata's Windows default: 1536 MiB on one GPU).
            const bool whole_pin_required = mapped_alias || freeze_mode;
            const char* wddm_cap_env = std::getenv("NINFER_WDDM_PIN_CAP");
            const bool  wddm_pin_cap_enabled =
                wddm_cap_env == nullptr || wddm_cap_env[0] == '\0' ||
                wddm_cap_env[0] != '0';
            const std::uint64_t host_pin_cap = host_guard_measurable
                                                   ? host_pin_limit
                                                   : std::numeric_limits<std::uint64_t>::max();
            std::uint64_t wddm_pin_allowance_bytes =
                std::numeric_limits<std::uint64_t>::max();
            if (wddm_pin_cap_enabled) {
                const WddmSharedSegmentFacts shared = current_wddm_shared_segment_for_cuda_device();
                std::uint64_t reserve_mib =
                    static_cast<std::uint64_t>(kWddmSharedReserveDefaultBytes >> 20);
                if (const char* r = std::getenv("NINFER_WDDM_SHARED_RESERVE_MIB");
                    r != nullptr && *r != '\0') {
                    char* end = nullptr;
                    const unsigned long long parsed = std::strtoull(r, &end, 10);
                    if (end != r && end != nullptr && *end == '\0' &&
                        parsed <= (std::numeric_limits<std::uint64_t>::max() >> 20)) {
                        reserve_mib = parsed;
                    }
                }
                const std::uint64_t reserve = reserve_mib << 20;
                wddm_pin_allowance_bytes =
                    wddm_auto_pin_cap(shared, reserve, current_total_physical_bytes());
                if (shared.measured) {
                    std::fprintf(stderr,
                                 "[ctl] WDDM shared segment: %.2f GiB budget, %.2f GiB in use, "
                                 "%.2f GiB kept for later mapped buffers -> automatic CUDA-pinned "
                                 "prefix allowance=%llu MiB%s\n",
                                 static_cast<double>(shared.budget_bytes) / 1073741824.0,
                                 static_cast<double>(shared.usage_bytes) / 1073741824.0,
                                 static_cast<double>(reserve) / 1073741824.0,
                                 static_cast<unsigned long long>(wddm_pin_allowance_bytes >> 20),
                                 whole_pin_required ? " (mapped alias/freeze keeps its whole pin)" : "");
                } else if (wddm_pin_allowance_bytes !=
                           std::numeric_limits<std::uint64_t>::max()) {
                    std::fprintf(stderr,
                                 "[ctl] WDDM shared segment unmeasured; the Windows automatic pin "
                                 "ceiling limits the CUDA-pinned prefix to %llu MiB%s\n",
                                 static_cast<unsigned long long>(wddm_pin_allowance_bytes >> 20),
                                 whole_pin_required ? " (mapped alias/freeze keeps its whole pin)" : "");
                }
                std::fflush(stderr);
                if (whole_pin_required && host_ask > wddm_pin_allowance_bytes) {
                    std::fprintf(stderr,
                                 "[ctl] WARNING: the mapped-alias/freeze host pin of %llu MiB exceeds "
                                 "the WDDM shared-segment allowance of %llu MiB; the whole-block pin "
                                 "is kept as requested (the driver may refuse it)\n",
                                 static_cast<unsigned long long>(host_ask >> 20),
                                 static_cast<unsigned long long>(wddm_pin_allowance_bytes >> 20));
                    std::fflush(stderr);
                }
            }
            // The one place a pin is admitted. A pin is the largest single allocation the process makes
            // and it is committed page-file-backed memory; when this snapshot cannot back it the only
            // safe outcomes are a pageable block (address space only, no Device alias) or a refusal.
            // The mapped static-seat tier refuses: its seat plan owns the pinned bytes outright, so a
            // partial pin is corrupt rather than smaller. An explicitly named size refuses too (P0.3:
            // the caller's error must not be stepped around).
            const auto admit_pin = [&](std::uint64_t pin_ask, const char* what) -> bool {
                if (!host_guard_measurable || host_pin_admitted(pin_ask, host_facts)) {
                    return true;
                }
                if (mapped_alias) {
                    throw std::runtime_error(
                        std::string("the registered-mapped host tier (") + what +
                        ") cannot be pinned right now: free physical memory " +
                        std::to_string(host_facts.phys_avail_bytes >> 20) + " MiB, commit headroom " +
                        (host_facts.commit_headroom_bytes.has_value()
                             ? std::to_string(*host_facts.commit_headroom_bytes >> 20) + " MiB"
                             : std::string("unknown")) +
                        ", allowance " + std::to_string(host_pin_limit >> 20) + " MiB, ask " +
                        std::to_string(pin_ask >> 20) +
                        " MiB. A partial pin cannot back the static seat plan; free memory (or let the "
                        "page cache drain) and load again. Refusing now is deliberate: a pin this box "
                        "cannot back is the deadlock that hard-cycles it.");
                }
                if (exact_size) {
                    throw std::runtime_error(
                        "NINFER_EXPERT_HOST_ARENA_MB names a pinned block of " +
                        std::to_string(pin_ask >> 20) + " MiB that this snapshot cannot back (allowance " +
                        std::to_string(host_pin_limit >> 20) +
                        " MiB); refusing to run the named arm at a different size");
                }
                std::fprintf(stderr,
                             "[ctl] host memory guard: %s pin of %llu MiB exceeds the allowance of %llu "
                             "MiB - using a pageable block instead (address space only, no Device alias)\n",
                             what, static_cast<unsigned long long>(pin_ask >> 20),
                             static_cast<unsigned long long>(host_pin_limit >> 20));
                std::fflush(stderr);
                host_block = allocate_pageable_host_arena(host_ask);
                return false;
            };
            const char* pin_gib_env = std::getenv("NINFER_HOST_PIN_GIB");
            const bool  pin_named   = pin_gib_env != nullptr && *pin_gib_env != '\0';
            const std::uint64_t named_pin_bytes =
                pin_named ? std::min<std::uint64_t>(
                                std::strtoull(pin_gib_env, nullptr, 10) << 30, host_ask)
                          : 0;
            // The pure decision lives in host_arena_budget.h (decide_host_pin) with its unit test:
            // explicit NINFER_HOST_PIN_GIB wins (0 is a real answer: "lock nothing" at the same
            // grant size); otherwise the automatic WDDM/guard allowance caps only the CUDA-pinned
            // prefix (Strata 67c2a95ce) and the arena size stays host_ask.
            const HostPinDecision pin =
                decide_host_pin(host_ask, full_pin, pin_named, named_pin_bytes, host_pin_cap,
                                wddm_pin_allowance_bytes, wddm_pin_cap_enabled, whole_pin_required);
            const std::uint64_t pin_bytes = pin.pin_bytes;
            if (!(!full_pin && pin_named) && wddm_pin_cap_enabled && !whole_pin_required &&
                pin_bytes < host_ask) {
                const bool wddm_governed = wddm_pin_allowance_bytes < host_pin_cap;
                std::fprintf(stderr,
                             "[ctl] host tier pin: the %s caps the CUDA-pinned prefix at %llu MiB "
                             "(for a %llu MiB arena); the rest stays in host RAM "
                             "(NINFER_HOST_PIN_GIB names a prefix, NINFER_WDDM_SHARED_RESERVE_MIB "
                             "the WDDM reserve, NINFER_WDDM_PIN_CAP=0 disables)\n",
                             wddm_governed ? "WDDM shared segment / automatic pin ceiling"
                                           : "host memory guard",
                             static_cast<unsigned long long>(pin_bytes >> 20),
                             static_cast<unsigned long long>(host_ask >> 20));
                std::fflush(stderr);
            }
            // Whole-block arm only while the whole arena fits both the WDDM segment and the guard.
            // When it does not (or when the explicit pin budget named a prefix), the pinned-prefix
            // allocator keeps the same arena with the rest pageable in host RAM.
            const bool whole_block_arm = pin.whole_block;
            if (!admit_pin(pin_bytes, whole_block_arm ? "whole-block" : "tier")) {
                // host_block is pageable now; the pin line below reports pinned=0.
            } else if (whole_block_arm) {
                try {
                    host_block = allocate_host_arena(host_ask, exact_size);
                } catch (const std::exception& refused) {
                    if (wddm_pin_cap_enabled && !whole_pin_required) {
                        // Strata 67c2a95ce: a refused whole-block pin must not cost the arena or
                        // every pinned byte. Keep the arena in host RAM and pin the prefix that fits.
                        const std::uint64_t fallback_pin =
                            host_pin_prefix_target(host_ask, host_pin_cap, wddm_pin_allowance_bytes);
                        std::fprintf(stderr,
                                     "[host] whole-block pinned arena refused (%s) - keeping the %llu "
                                     "MiB arena in host RAM with a %llu MiB CUDA-pinned prefix instead\n",
                                     refused.what(), static_cast<unsigned long long>(host_ask >> 20),
                                     static_cast<unsigned long long>(fallback_pin >> 20));
                        std::fflush(stderr);
                        host_block =
                            allocate_pinned_prefix_host_arena(host_ask, fallback_pin, layer_slice);
                        if (host_block.bytes == 0) {
                            host_block = allocate_pageable_host_arena(host_ask);
                        }
                    } else {
                        std::fprintf(stderr,
                                     "[host] pinned arena refused (%s) - falling back to a pageable block "
                                     "of the same size\n",
                                     refused.what());
                        std::fflush(stderr);
                        host_block = allocate_pageable_host_arena(host_ask);
                    }
                }
            } else {
                host_block =
                    allocate_pinned_prefix_host_arena(host_ask, pin_bytes, layer_slice);
                if (host_block.bytes == 0) {
                    host_block = allocate_pageable_host_arena(host_ask);
                }
            }
            if (!whole_block_arm) {
                std::fprintf(stderr,
                             "[ctl] host tier pin: pinned=%llu MiB (%.1f of %llu layers) / "
                             "pageable=%llu MiB of %llu MiB granted\n",
                             static_cast<unsigned long long>(host_block.pinned_bytes >> 20),
                             layer_slice == 0 ? 0.0
                                              : static_cast<double>(host_block.pinned_bytes) /
                                                    static_cast<double>(layer_slice),
                             static_cast<unsigned long long>(layers),
                             static_cast<unsigned long long>(
                                 (host_block.bytes - host_block.pinned_bytes) >> 20),
                             static_cast<unsigned long long>(host_block.bytes >> 20));
                std::fflush(stderr);
            }
        }
    }
    // The block is the arena, so the line below quotes what the allocator granted - not what was
    // asked for. `asked` is on the [host] line above beside the refusal count.
    const std::uint64_t arena_held = host_block.bytes != 0 ? host_block.bytes : host_ask;
    // The host tier has TWO consumers that size themselves independently: this warm arena, and the
    // KV pages a tiered context keeps in RAM (`context_cache.host_capacity_bytes`, which the context
    // planner owns and this ledger does not admit - the Host tier here holds only the three expert
    // owners). They must not each take "half of free" and then discover the overlap at run time, so
    // the two ask-sizes and the RAM they are asking against are printed together. Nothing is
    // enforced at this point on purpose: the KV figure is a planning input that is only final once a
    // sequence exists, and inventing a reduction from a number that is about to change would be
    // worse than showing the overlap. A controller that divides the host budget needs exactly this
    // line to divide it against.
    {
        const std::uint64_t free_now   = current_free_host_bytes();
        const std::uint64_t kv_host    = options.context_cache.host_capacity_bytes.value_or(0);
        const std::uint64_t reserve_mib = static_cast<std::uint64_t>(8ull << 30);
        const std::uint64_t reserve_live = free_now / 8 > reserve_mib ? free_now / 8 : reserve_mib;
        const std::uint64_t total_host = arena_held + kv_host;
        std::fprintf(stderr,
                     "[ctl] host split: free=%llu MiB | kv-host=%llu MiB | expert-arena=%llu MiB "
                     "(reserve %llu MiB) | combined=%llu MiB%s\n",
                     static_cast<unsigned long long>(free_now >> 20),
                     static_cast<unsigned long long>(kv_host >> 20),
                     static_cast<unsigned long long>(arena_held >> 20),
                     static_cast<unsigned long long>(reserve_live >> 20),
                     static_cast<unsigned long long>(total_host >> 20),
                     (free_now != 0 && total_host > free_now) ? " - OVERCOMMITS FREE RAM" : "");
        std::fflush(stderr);
    }
    // port (sm_89): Q51 - the two levels of budget meet the three-tier ledger here, and a refusal
    // is a number instead of silence.
    //
    // Before: the caps were the asks (a ledger that cannot fail is a ledger that says nothing), the
    // KV part was a hardcoded 260 MiB rather than what the planner reserved, and both device
    // reservations were `(void)`. Now the Device cap covers the three consumers that actually hold
    // device memory - the pool, the KV pages and the safety the split reserved - each is admitted
    // separately, and a refusal names the owner, what it asked for and what is left. The totals are
    // unchanged, so this is accounting that can say "no", not a new allocation policy.
    // The third consumer is the startup planning allowance itself, so the cap carries the
    // configured value: a lowered allowance must tighten the ledger too, not just the pool.
    const std::uint64_t startup_headroom = options.startup_planning_headroom_bytes;
    const std::uint64_t device_cap =
        instance.expert_cache->capacity_bytes() + kv_reserve_bytes + startup_headroom;
    // T156 (V10-01): the three device accounts are sized in the capacity path
    // (`resolve_context_capacity`), where the sequence planner's StateImage stride is available
    // before any allocation. Nothing is re-quoted here: a plan printed beside an allocation it did
    // not shape is exactly how this item's `state=0(layout not exposed)` line survived.
    instance.ledger.set_cap(core::Tier::Device, device_cap);
    const auto admit = [&instance](core::Tier tier, const char* owner, std::uint64_t bytes) {
        if (instance.ledger.reserve(tier, owner, bytes)) { return true; }
        std::fprintf(stderr,
                     "[ledger] REJECTED owner=%s asked=%llu MiB cap=%llu MiB used=%llu MiB - the "
                     "caller has to lower its ask\n",
                     owner, static_cast<unsigned long long>(bytes >> 20),
                     static_cast<unsigned long long>(instance.ledger.cap(tier) >> 20),
                     static_cast<unsigned long long>(instance.ledger.used(tier) >> 20));
        std::fflush(stderr);
        return false;
    };
    (void)admit; // every admission below is read out of the plan, not written here
    // The warm tier's ceiling is the budget it just computed, not "a quarter of free RAM": the
    // partition is what the scheduler grants, and a module may not widen it on its own. The override
    // exists so a caller can grant less - and then the arena is what actually shrinks, rather than
    // the ledger being told a smaller number than the arena takes. The allocated block is the last
    // word: a grant larger than the bytes that exist would name slots the tier cannot fill.
    std::uint64_t host_cap = host_ask;
    if (const char* value = std::getenv("NINFER_BUDGET_RAM_MB"); value != nullptr && *value != '\0') {
        const auto pinned = static_cast<std::uint64_t>(std::strtoull(value, nullptr, 10)) << 20;
        if (pinned != 0 && pinned < host_cap) { host_cap = pinned; }
    }
    if (host_block.bytes != 0 && host_block.bytes < host_cap) { host_cap = host_block.bytes; }
    instance.ledger.set_cap(core::Tier::Host, host_cap);
    // Routed first, then prefetch, then the second-chance band. A tight cap drops the auxiliaries
    // before it touches the working set; it never takes a routed slot to pay for a cache.
    const std::uint64_t grant_routed = std::min(routed_ask, host_cap);
    std::uint64_t remaining          = host_cap - grant_routed;
    const std::uint64_t grant_prefetch = std::min(prefetch_bytes, remaining);
    remaining -= grant_prefetch;
    const std::uint64_t grant_second_chance = std::min(second_chance_ask, remaining);
    const std::uint64_t host_arena_bytes =
        grant_routed + grant_prefetch + grant_second_chance;
    if (host_arena_bytes != host_ask) {
        std::fprintf(stderr,
                     "[ledger] warm lowered %llu -> %llu MiB (routed %llu, prefetch %llu, "
                     "second-chance %llu)\n",
                     static_cast<unsigned long long>(host_ask >> 20),
                     static_cast<unsigned long long>(host_arena_bytes >> 20),
                     static_cast<unsigned long long>(grant_routed >> 20),
                     static_cast<unsigned long long>(grant_prefetch >> 20),
                     static_cast<unsigned long long>(grant_second_chance >> 20));
        std::fflush(stderr);
    }
    // ---- the plan, then the ledger as its projection -------------------------------------------
    //
    // Every tier is divided here, once, among a closed list of consumers (core/tier_plan.h). The
    // ledger below is told these numbers and no others, so "who took the bytes" and "what was the
    // plan" cannot disagree. Three of the device figures are slices rather than claims (the
    // prediction region and the SLRU band are carved out of the pool; the startup allowance is what
    // the cap carries), and the KV host figure is a planning input the context planner claims for
    // itself - the table shows it without claiming it, which is what that split has always been.
    auto& plan = instance.tier_plan;
    plan.set_cap(core::Tier::Device, device_cap);
    plan.set_cap(core::Tier::Host, host_cap);
    const std::uint64_t region_bytes =
        static_cast<std::uint64_t>(instance.expert_cache->prefetch_slots_per_bank()) *
        instance.expert_cache->bank_count() * instance.expert_cache->slot_bytes();
    plan.set(core::Budget::DeviceExpertPool, instance.expert_cache->capacity_bytes());
    plan.set(core::Budget::DeviceKvPages, kv_reserve_bytes);
    plan.set(core::Budget::DevicePrefetch, region_bytes);
    // No bytes: SLRU chooses which half of a slot's life an expert is in, it does not hold memory of
    // its own (expert_stream.cpp, the 50/50 branch). A number here would be invented.
    plan.set(core::Budget::DeviceSlruBand, 0);
    plan.set(core::Budget::DeviceStartup, startup_headroom);
    plan.set(core::Budget::HostExpertArena, grant_routed);
    plan.set(core::Budget::HostReadahead, grant_prefetch);
    plan.set(core::Budget::HostSecondChance, grant_second_chance);
    plan.set(core::Budget::HostKvHost, options.context_cache.host_capacity_bytes.value_or(0));
    // SSD keeps no experts: the cold range is the complement of what the two warm tiers held, so it
    // is a result. The KV spill has no planning cap either - it is read back to be judged (re-read
    // count) - but the spec asks for a triple, and the file that exists does have a capacity, so all
    // three facts are recorded instead of one zero.
    plan.set(core::Budget::DiskKvSpill, 0);
    {
        core::KvSpillView spill;
        // ProgramImpl owns the actual spill policy: an explicit NINFER_KV_SPILL_MB > 0 sets the
        // file capacity, 0 disables the tier, and an unset variable auto-enables a lazy spill
        // sized from the logical KV capacity whenever the legacy Host KV tier exists. The Program
        // is created later than this plan report, so mirror that policy here for the plan line.
        const char* mb       = std::getenv("NINFER_KV_SPILL_MB");
        const bool  env_set  = mb != nullptr && *mb != '\0';
        const long long mib  = env_set ? std::strtoll(mb, nullptr, 10) : 0LL;
        const bool  has_host = options.context_cache.host_capacity_bytes.value_or(0) != 0;
        if (env_set) {
            spill.enabled = mib > 0;
            spill.cap     = mib > 0 ? std::to_string(mib) + " MiB (file extents, not a plan claim)"
                                    : "none (NINFER_KV_SPILL_MB=0)";
        } else if (has_host) {
            spill.enabled = true;
            spill.cap     = "auto (lazy; sized from logical KV capacity)";
        } else {
            spill.enabled = false;
            spill.cap     = "none";
        }
        // reread: there is no per-page re-read counter in the tree. kv_tier_stats() counts
        // spilled/fetched pages over the Host leg, which is a different question - so "none" here
        // rather than an invented 0 that would read as "measured, and it is fine".
        spill.reread = "none";
        plan.set_kv_spill(spill);
    }
    for (const auto id : {core::Budget::DeviceExpertPool, core::Budget::DeviceKvPages,
                          core::Budget::DeviceStartup, core::Budget::HostExpertArena,
                          core::Budget::HostReadahead, core::Budget::HostSecondChance}) {
        const auto& row = core::TierPlan::slot(id);
        if (plan.bytes_of(id) != 0) { (void)admit(row.tier, row.name, plan.bytes_of(id)); }
    }
    std::fprintf(stderr,
                 "[experts] banks=%zu slot=%llu windows=%llu pool=%lluMiB host=%d arena=%lluMiB "
                 "(routed=%llu prefetch=%llu second-chance=%llu) want=%lluMiB top_k=%u kept=%llu "
                 "layer=%llu\n",
                 streams.size(),
                 static_cast<unsigned long long>(instance.expert_cache->slot_bytes()),
                 static_cast<unsigned long long>(instance.expert_cache->windows()),
                 static_cast<unsigned long long>(instance.expert_cache->capacity_bytes() >> 20),
                 int(instance.expert_host_source != nullptr),
                 static_cast<unsigned long long>(host_arena_bytes >> 20),
                 static_cast<unsigned long long>(grant_routed >> 20),
                 static_cast<unsigned long long>(grant_prefetch >> 20),
                 static_cast<unsigned long long>(grant_second_chance >> 20),
                 static_cast<unsigned long long>(host_want >> 20), routed_top_k,
                 static_cast<unsigned long long>(host_kept),
                 static_cast<unsigned long long>(host_layer));
    if (freeze_mode) {
        const auto pool_keeps = std::min<std::uint64_t>(
            instance.expert_cache->resident_capacity(), widest_count);
        std::fprintf(stderr,
                     "[freeze] budget: per bank s=%llu d=%llu (%llu slots; the pool keeps %llu, "
                     "the complement is %llu), c=%llu p=%llu; banks=%llu\n",
                     static_cast<unsigned long long>(freeze_s),
                     static_cast<unsigned long long>(freeze_d),
                     static_cast<unsigned long long>(freeze_s + freeze_d),
                     static_cast<unsigned long long>(pool_keeps),
                     static_cast<unsigned long long>(widest_count - pool_keeps),
                     static_cast<unsigned long long>(grant_second_chance /
                                                     std::max<std::uint64_t>(
                                                         1, instance.expert_cache->slot_bytes()) /
                                                     std::max<std::uint64_t>(1, streamed_banks)),
                     static_cast<unsigned long long>(grant_prefetch /
                                                     std::max<std::uint64_t>(
                                                         1, instance.expert_cache->slot_bytes()) /
                                                     std::max<std::uint64_t>(1, streamed_banks)),
                     static_cast<unsigned long long>(streamed_banks));
        std::fflush(stderr);
    }
    // port (sm_89): one line that says what each tier holds, from the ledger rather than from three
    // modules that cannot see each other (1y.7 step two: accounting only, allocations unchanged).
    {
        const std::uint64_t payload = host_layer == 0
                                          ? 0
                                          : static_cast<std::uint64_t>(requirements.banks.front().count) *
                                                static_cast<std::uint64_t>(requirements.banks.size()) *
                                                instance.expert_cache->slot_bytes();
        instance.ledger.report(payload);
    }
    // short_pool was decided before the arena was allocated: the same test, asked where the block is
    // requested rather than only here, so a fully resident pool never holds a mapping it cannot use.
    // This bank's own seats, not the narrowest bank's: with per-bank pricing a wide bank can fit
    // entirely while the sibling that set the pool-wide number does not.
    // port (sm_89): the host tier backs both forms. The fused form describes one bank per layer; the
    // gate/up/down form describes THREE - one per matrix - because each run's pool set, tier slot
    // table and GH3 placement word are its own. A split run's entry image carries that one matrix in
    // the cache's gate_up planes and a one-row placeholder in the down planes (the loader's
    // ExpertMatrixSpec above), so the tier is told exactly what the pool was told.
    const bool any_split = std::any_of(runs.begin(), runs.end(),
                                       [](const StreamRuns& entry) { return entry.split; });
    if (host_tier_wanted) {
        std::vector<models::text_arch::execution::HostExpertBankDesc> descs;
        instance.host_bank_cache_indices_.clear();
        descs.reserve(streams.size() * 3);
        // port (sm_89): the host arena describes a whole bank, but a per-expert artifact gives
        // the weight a parent of exactly one expert's rows. Scale that geometry back up to
        // the bank so the CPU op's bank-validation sees the same domain either way; a fused
        // artifact already has this shape and the call is a no-op there.
        const auto bank_geometry = [](const WeightGeometry& expert, std::uint32_t count) {
            const std::uint64_t shape[2] = {
                static_cast<std::uint64_t>(count) * expert.shape.front(), expert.shape.back()};
            return weight_geometry(expert.format, expert.layout, shape);
        };
        for (std::size_t i = 0; i < streams.size(); ++i) {
            if (runs[i].split) {
                for (std::size_t role = 0; role < 3; ++role) {
                    const auto matrix_role =
                        static_cast<models::text_arch::execution::ExpertMatrixRole>(role);
                    const auto geometry = bank_geometry(
                        streams[i]->split_expert_geometry(matrix_role), streams[i]->count());
                    instance.host_bank_cache_indices_.push_back(
                        static_cast<std::uint32_t>(runs[i].first + role));
                    descs.push_back(
                        {requirements.banks[runs[i].first + role],
                         streams[i]->split_layout(matrix_role), streams[i]->split_layout(matrix_role),
                         geometry, geometry, streams[i]->per_expert_objects(),
                             instance.expert_cache->resident_capacity(
                                 static_cast<std::uint32_t>(runs[i].first + role))});
                }
                continue;
            }
            instance.host_bank_cache_indices_.push_back(
                static_cast<std::uint32_t>(runs[i].first));
            descs.push_back({requirements.banks[runs[i].first], streams[i]->gate_up_layout(),
                             streams[i]->down_layout(),
                             bank_geometry(streams[i]->gate_up_expert_geometry(),
                                           streams[i]->count()),
                             bank_geometry(streams[i]->down_expert_geometry(),
                                           streams[i]->count()),
                             streams[i]->per_expert_objects(),
                             instance.expert_cache->resident_capacity(
                                 static_cast<std::uint32_t>(runs[i].first))});
        }
        // `host_block` is handed over: the tier owns the pinned mapping from here on and gives it
        // back when it goes away (HostArenaOwner). Nothing below may free it, and a throw out of
        // this construction releases it through the owner.
        auto residency = std::make_shared<models::text_arch::execution::HostExpertResidency>(
            descs, files, source,
            models::text_arch::execution::HostWarmBudget{
                .routed_bytes = grant_routed,
                .prefetch_bytes = grant_prefetch,
                .second_chance_bytes = grant_second_chance},
            host_block);
        // Generic static host-leg feasibility gate (task-18 follow-up). A permanent seat plan
        // needs one host page per non-pool expert on every bank; when the host tier cannot hold
        // the whole complement, preheating that complement churns the window and the first
        // static pivot refuses (native 262k: complement 56544 rows > 30855 host slots). Decide
        // once, before any preheat/seat plan/pivot, and stay on dynamic window placement with
        // the task-18 dynamic-resident hot-set adapter instead.
        {
            std::uint64_t required_complement = 0;
            std::uint64_t total_experts = 0;
            std::uint64_t pool_seats = 0;
            for (const auto& desc : descs) {
                const std::uint64_t count = desc.entry.count;
                const std::uint64_t resident = std::min<std::uint64_t>(desc.resident, count);
                pool_seats += resident;
                required_complement += count - resident;
                total_experts += count;
            }
            const std::uint64_t host_slots = residency->routed_capacity();
            const char* host_mode_env = std::getenv("NINFER_EXPERT_HOST_MODE");
            // allocate_host_arena() (whole mapped pinned block, the q4native recipe path) leaves
            // pinned_bytes at its default 0 and block.pageable=false; allocate_pageable_host_arena
            // sets pageable=true and pinned_bytes=0. The old `pinned_bytes==0` test therefore
            // misclassified a full pinned q4native recipe block (pinned=18999MiB) as a pageable
            // dynamic scene and disabled its static host-leg. Use the block's actual pageable flag
            // for the zero-pin pageable case; pinned-prefix blocks have pinned_bytes>0 and are
            // likewise not pageable-dynamic.
            const bool zero_pin_pageable = host_block.pageable && host_block.pinned_bytes == 0;
            const bool pageable_dynamic_scene =
                zero_pin_pageable ||
                (host_mode_env != nullptr &&
                 std::strcmp(host_mode_env, "pageable") == 0 &&
                 std::getenv("NINFER_STATIC_PLACEMENT") == nullptr);
            const bool feasible = !pageable_dynamic_scene &&
                                  required_complement <= host_slots &&
                                  total_experts <= pool_seats + host_slots;
            residency->set_static_host_leg_feasible(feasible);
            if (pageable_dynamic_scene) {
                if (residency->static_seats()) residency->disable_static_seats_runtime();
                std::fprintf(stderr,
                             "[host] static host-leg disabled: pageable dynamic host-window scene "
                             "(complement=%llu host_slots=%llu total=%llu pool=%llu cold_range=%llu); "
                             "no whole-block pin, seat plan/preheat/pivot skipped\n",
                             static_cast<unsigned long long>(required_complement),
                             static_cast<unsigned long long>(host_slots),
                             static_cast<unsigned long long>(total_experts),
                             static_cast<unsigned long long>(pool_seats),
                             static_cast<unsigned long long>(
                                 required_complement > host_slots
                                     ? required_complement - host_slots : 0));
                std::fflush(stderr);
            } else if (!feasible) {
                if (residency->static_seats()) residency->disable_static_seats_runtime();
                std::fprintf(stderr,
                             "[host] static host-leg infeasible: complement needs %llu rows > "
                             "host routed slots %llu (total %llu > pool %llu + host %llu); "
                             "dynamic window placement (seat plan/pivot/preheat skipped)\n",
                             static_cast<unsigned long long>(required_complement),
                             static_cast<unsigned long long>(host_slots),
                             static_cast<unsigned long long>(total_experts),
                             static_cast<unsigned long long>(pool_seats),
                             static_cast<unsigned long long>(host_slots));
                std::fflush(stderr);
            } else {
                std::fprintf(stderr,
                             "[host] static host-leg feasible: complement=%llu <= host_slots=%llu "
                             "(total=%llu pool=%llu)\n",
                             static_cast<unsigned long long>(required_complement),
                             static_cast<unsigned long long>(host_slots),
                             static_cast<unsigned long long>(total_experts),
                             static_cast<unsigned long long>(pool_seats));
                std::fflush(stderr);
            }
        }
        for (std::size_t i = 0; i < streams.size(); ++i) {
            streams[i]->attach_host(residency);
        }
        // Dynamic bootstrap on the prefill-full recipe keeps the compact host geometry, but the
        // static startup path only fills the whole expert reservoir when a seat plan is installed.
        // Fill the same reservoir at load time for the dynamic phase too; otherwise the first
        // prefill chunk (before the learned profile can be installed) re-reads the artifact and
        // loses the startup-static prefill speed (32k recipe regression, docs 250 follow-up).
        if (const char* prefill_full_env = std::getenv("NINFER_PREFILL_HOST_FULL");
            prefill_full_env != nullptr && *prefill_full_env != '\0' &&
            prefill_full_env[0] != '0' &&
            std::getenv("NINFER_HOST_STATIC_SEATS") == nullptr &&
            residency->static_host_leg_feasible()) {
            std::uint64_t fitted = 0;
            const auto began = std::chrono::steady_clock::now();
            for (std::uint32_t b = 0; b < residency->bank_count(); ++b) {
                std::vector<std::int32_t> all;
                const auto count = residency->static_profile_expert_count(b);
                all.resize(count);
                std::iota(all.begin(), all.end(), 0);
                if (!all.empty()) residency->ensure(ExpertBankId{b}, all, nullptr);
                fitted += count;
            }
            const auto seconds = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - began).count();
            std::fprintf(stderr,
                         "[host] dynamic prefill-full reservoir: %llu experts in %.2fs "
                         "(static seats still off)\n",
                         static_cast<unsigned long long>(fitted), seconds);
            std::fflush(stderr);
        }
        // port (sm_89): the read-ahead tracks this residency from here on, so the worker exists
        // exactly as long as the tier does. Only when the switch is on: a run that never prefetches
        // starts no thread and has none to join. NINFER_PREFETCH=0 attaches the queue but starts
        // the gate CLOSED - the environment is the initial value only (v8 12.1), and the runtime
        // owner of the gate is the controller; an A/B arm that wants it pinned off pairs this with
        // NINFER_CONTROLLER_PREFETCH_OFF.
        if (std::getenv("NINFER_PREFETCH") != nullptr) {
            models::text_arch::execution::ExpertPrefetchQueue::instance().retain();
            instance.expert_prefetch_retained = true;
            const char* initial = std::getenv("NINFER_PREFETCH");
            if (initial != nullptr && *initial != '\0' && std::strcmp(initial, "0") == 0) {
                models::text_arch::execution::ExpertPrefetchQueue::instance().set_enabled(false);
                std::fprintf(stderr, "[experts] read-ahead attached, gate off (NINFER_PREFETCH=0)\n");
            }
        }
        std::fprintf(stderr,
                     "[experts] host tier slots=%u (%u routed + %u read-ahead) slot_bytes=%llu "
                     "banks=%zu form=%s\n",
                     residency->slot_capacity(), residency->routed_capacity(),
                     residency->prefetch_slots(),
                     static_cast<unsigned long long>(residency->slot_bytes()), descs.size(),
                     any_split ? "gate/up/down (one tier bank per run)" : "fused");
        // port (sm_89): the Device uploader may read a miss out of this pinned tier instead of the
        // pageable artifact mapping. Only experts the host tier actually keeps are answered; the rest
        // still stream from the artifact.
        instance.expert_cache->attach_arena(residency.get());
        // P4.2: seat the tier's permanent pages with the PROFILE complement instead of the artifact's
        // id suffix. NINFER_HOST_STATIC_SEATS already reserved one page per complement expert (the
        // page count is the same either way); this only decides which expert owns which page, so the
        // Device pool can keep the profile's hottest experts while everything it does not keep is
        // still addressable at a fixed Device address for decode. A bank's plan is the top
        // `descs[b].resident` experts of its profile row; the rest, in seat order, are the tier's.
        bool seat_plan = false;
        if (residency->static_seats() && !descs.empty()) {
            const char* profile_path = std::getenv("NINFER_EXPERT_PROFILE");
            std::FILE* profile = profile_path != nullptr && *profile_path != '\0'
                                     ? std::fopen(profile_path, "rb")
                                     : nullptr;
            if (profile != nullptr) {
                const std::uint32_t experts = descs.front().entry.count;
                std::vector<float> rows;
                if (experts != 0) {
                    std::fseek(profile, 0, SEEK_END);
                    const auto bytes = static_cast<std::size_t>(std::ftell(profile));
                    std::fseek(profile, 0, SEEK_SET);
                    if (bytes % (static_cast<std::size_t>(experts) * sizeof(float)) == 0) {
                        rows.resize(bytes / sizeof(float));
                        if (!rows.empty() &&
                            std::fread(rows.data(), sizeof(float), rows.size(), profile) !=
                                rows.size()) {
                            rows.clear();
                        }
                    }
                }
                std::fclose(profile);
                const std::size_t profile_banks = experts != 0 ? rows.size() / experts : 0;
                // task-57 P0: an MTP model has one extra draft block (3 expert banks) at the end
                // of the text stack, while the shipped profile was dumped without MTP (120 banks
                // for q4native's 40 text layers). Without a row for the draft block the seat plan
                // falls back to id-prefix seats and the 123-bank pivot refuses. Extend only the
                // missing final block, copying the last complete layer's same-role rows: which
                // experts are hot for the draft block is uncalibrated, but the partition itself
                // only needs a valid ranking per bank.
                if (extend_profile_rows_for_mtp(rows, experts, descs.size())) {
                    std::fprintf(stderr,
                                 "[host] static seat plan: profile %s has %zu banks, need %zu; "
                                 "extending the missing banks from the last complete layer's "
                                 "same-role rows\n",
                                 profile_path, profile_banks, descs.size());
                    std::fflush(stderr);
                }
                const std::size_t effective_profile_banks =
                    experts != 0 ? rows.size() / experts : 0;
                if (effective_profile_banks >= descs.size()) {
                    // A profile dumped without NINFER_SPLIT_HOT_SCORE=1 is all zeros: the split form
                    // never scored its routes, so the "ranking" is just id order. Say so - the seat
                    // plan would otherwise look profile-ranked while being the id prefix again.
                    bool ranked = false;
                    for (const float score : rows) {
                        if (score != 0.0F) { ranked = true; break; }
                    }
                    if (!ranked) {
                        std::fprintf(stderr,
                                     "[host] static seat plan: profile %s is all zeros (no ranking; "
                                     "was it dumped without NINFER_SPLIT_HOT_SCORE=1?) - the plan "
                                     "falls back to id order\n",
                                     profile_path);
                        std::fflush(stderr);
                    }
                    std::vector<std::vector<std::uint32_t>> plan(descs.size());
                    std::vector<std::uint32_t> order(experts);
                    bool ok = true;
                    for (std::size_t b = 0; b < descs.size() && ok; ++b) {
                        const float* row = rows.data() + b * experts;
                        std::iota(order.begin(), order.end(), 0U);
                        std::stable_sort(
                            order.begin(), order.end(),
                            [row](std::uint32_t a, std::uint32_t c) { return row[a] > row[c]; });
                        const auto held = static_cast<std::size_t>(descs[b].resident);
                        if (held > experts) { ok = false; break; }
                        plan[b].assign(order.begin() + static_cast<std::ptrdiff_t>(held),
                                       order.end());
                        std::sort(plan[b].begin(), plan[b].end());
                    }
                    if (ok && residency->plan_static_seat_lists(plan)) {
                        seat_plan = true;
                        std::size_t experts_total = 0;
                        for (const auto& list : plan) { experts_total += list.size(); }
                        std::fprintf(stderr,
                                     "[host] static seat plan: profile complement, %zu banks, "
                                     "%zu experts seated from %s\n",
                                     plan.size(), experts_total, profile_path);
                        std::fflush(stderr);
                    } else {
                        std::fprintf(stderr,
                                     "[host] static seat plan: profile complement rejected, keeping "
                                     "the id-prefix seats\n");
                        std::fflush(stderr);
                    }
                } else {
                    std::fprintf(stderr,
                                 "[host] static seat plan: profile %s has %zu banks, need %zu; "
                                 "keeping the id-prefix seats\n",
                                 profile_path, profile_banks, descs.size());
                    std::fflush(stderr);
                }
            } else {
                // No profile asset was selected (the hot-set state machine bootstraps from dynamic
                // placement and learns its own profile, or the recipe is running without an
                // operator-provided profile file). Still install the deterministic id-prefix
                // complement as the explicit seat plan. Without a plan the tier has static seats
                // nobody can distinguish from a prefill-full dynamic mapping: the load-time
                // PREFILL_HOST_FULL reservoir is never filled, and the first decode pivot refuses
                // the all-experts host snapshot ("the tier holds N experts but the pool has M
                // seats"). The plan is the historical P4.1 partition (pool keeps [0, resident) per
                // bank, the host keeps [resident, count)); the learned hot set replaces it at an
                // idle boundary through plan_static_seat_lists_from_scores().
                std::vector<std::vector<std::uint32_t>> plan(descs.size());
                std::size_t seated = 0;
                for (std::size_t b = 0; b < descs.size(); ++b) {
                    const std::uint32_t count = descs[b].entry.count;
                    const std::uint32_t held =
                        std::min<std::uint32_t>(descs[b].resident, count);
                    for (std::uint32_t e = held; e < count; ++e) { plan[b].push_back(e); }
                    seated += plan[b].size();
                }
                if (residency->plan_static_seat_lists(plan)) {
                    seat_plan = true;
                    std::fprintf(stderr,
                                 "[host] static seat plan: default id-prefix complement, %zu banks, "
                                 "%zu experts seated (no profile file; hot-set learning re-seats "
                                 "at idle)\n",
                                 plan.size(), seated);
                } else {
                    std::fprintf(stderr,
                                 "[host] static seat plan: default id-prefix complement rejected, "
                                 "keeping the id-prefix seats\n");
                }
                std::fflush(stderr);
            }
        }
        // V13-AT: the preheat. Same complement walk as the ring's load-time fill below, minus the
        // ring: fill every expert the Device does not keep, then close the tier so no later ensure
        // can evict one. This is the "装载期预热、之后不淘汰" shape - after it the per-layer read leg
        // is a lookup, and the tier's whole cost is paid once, here.
        if (preload_mode && !residency->static_host_leg_feasible()) {
            std::fprintf(stderr,
                         "[preheat] skipped: static host-leg infeasible; dynamic window placement\n");
            std::fflush(stderr);
        } else if (preload_mode) {
            const auto fill_begin = Clock::now();
            const bool preheat_trace = std::getenv("NINFER_PREHEAT_TRACE") != nullptr;
            std::uint64_t rows = 0, addressed = 0, filled_bytes = 0;
            std::vector<std::int32_t> complement;
            // Startup progress is reported by the [preheat] begin/tier fill milestones. Per-bank
            // rows are debug detail: set NINFER_PREHEAT_TRACE when diagnosing a stalled volume.
            std::fprintf(stderr, "[preheat] begin: %zu banks\n", descs.size());
            std::fflush(stderr);
            for (std::size_t b = 0; b < descs.size(); ++b) {
                const std::uint32_t count = descs[b].entry.count;
                const std::uint32_t resident = descs[b].resident;
                if (count <= resident) { continue; }
                complement.clear();
                complement.reserve(count - resident);
                if (seat_plan) {
                    // P4.2: the permanent pages are the profile complement's, so the fill must name
                    // that complement (the seat plan answers each of them with its own page).
                    for (const auto expert :
                         residency->static_seat_experts(static_cast<std::uint32_t>(b))) {
                        complement.push_back(static_cast<std::int32_t>(expert));
                    }
                } else {
                    for (std::uint32_t e = resident; e < count; ++e) {
                        complement.push_back(static_cast<std::int32_t>(e));
                    }
                }
                if (preheat_trace) {
                    std::fprintf(stderr, "[preheat] bank %zu/%zu: %zu rows%s\n", b + 1,
                                 descs.size(), complement.size(),
                                 seat_plan ? " (profile complement)" : " (id-prefix complement)");
                    std::fflush(stderr);
                }
                try {
                    // ensure() is the parallel fill (fill_parallel above kParallelFillFloor);
                    // ensure_scored() takes the single-lane locked path and measured 1.16 GB/s on the
                    // whole payload - the difference between a 25 s and a ~3 s preheat.
                    residency->ensure(ExpertBankId{static_cast<std::uint32_t>(b)}, complement,
                                      nullptr);
                } catch (const std::exception& refused) {
                    if (artifact::is_io_timeout(refused)) {
                        // V13-AU: a volume that stopped completing reads must stop the load, not be
                        // retried bank after bank (each retry would block another minute on the same
                        // stalled device).
                        std::fprintf(stderr, "[preheat] fatal bank=%zu: %s\n", b + 1,
                                     refused.what());
                        std::fflush(stderr);
                        throw;
                    }
                    std::fprintf(stderr, "[preheat] tier fill bank=%zu refused: %s\n", b,
                                 refused.what());
                    std::fflush(stderr);
                }
                for (const std::int32_t expert : complement) {
                    std::uint64_t bytes = 0;
                    if (residency->arena_probe_image(
                            static_cast<std::uint32_t>(b),
                            static_cast<std::uint32_t>(expert), bytes)) {
                        ++addressed;
                        filled_bytes += bytes;
                    }
                }
                rows += complement.size();
            }
            const std::uint64_t locked = residency->lock_remaining_in_ram();
            // Deliberately NOT closed. Closing makes a miss unfillable, and a miss then falls through
            // to the artifact read instead of back into this arena: the closed arm measured
            // src_ssd=5808.6 MB / ondemand=10772 in the second pass where the open arm measured
            // 60.6 MB / 107. With the tier sized for the payload the free list never runs out, so
            // "no eviction" needs no flag - it is capacity, not policy.
            const double seconds = std::chrono::duration<double>(Clock::now() - fill_begin).count();
            std::fprintf(stderr,
                         "[preheat] tier fill: %llu rows, %llu addressable, %llu MiB, %zu banks, "
                         "%.2f s (%.2f GB/s), locked %llu MiB\n",
                         static_cast<unsigned long long>(rows),
                         static_cast<unsigned long long>(addressed),
                         static_cast<unsigned long long>(filled_bytes >> 20), descs.size(),
                         seconds,
                         seconds > 0.0
                             ? static_cast<double>(filled_bytes) / 1e9 / seconds
                             : 0.0,
                         static_cast<unsigned long long>(locked >> 20));
            std::fflush(stderr);
        }
        // V13-AM: the RAM copy is complete before the first token; the ring reads it, never the file.
        if (ninfer::prediction_ring2_selected()) {
            const auto fill_begin = Clock::now();
            std::uint64_t rows = 0, addressed = 0;
            std::vector<std::int32_t> complement;
            for (std::size_t b = 0; b < descs.size(); ++b) {
                const std::uint32_t count = descs[b].entry.count;
                const std::uint32_t resident = descs[b].resident;
                if (count <= resident) { continue; }
                complement.clear();
                complement.reserve(count - resident);
                for (std::uint32_t e = resident; e < count; ++e) {
                    complement.push_back(static_cast<std::int32_t>(e));
                }
                try {
                    residency->ensure_scored(ExpertBankId{static_cast<std::uint32_t>(b)},
                                             complement, nullptr, false);
                } catch (const std::exception& refused) {
                    std::fprintf(stderr, "[ring2] tier fill bank=%zu refused: %s\n", b, refused.what());
                    std::fflush(stderr);
                }
                for (std::uint32_t e = resident; e < count; ++e) {
                    std::uint64_t bytes = 0;
                    if (residency->arena_probe_image(static_cast<std::uint32_t>(b), e, bytes)) {
                        ++addressed;
                    }
                }
                rows += complement.size();
                if (b + 1 == descs.size()) {
                    residency->lock_remaining_in_ram();
                    residency->close_for_ring();
                }
            }
            std::fprintf(stderr, "[ring2] tier fill: %llu rows, %llu addressable, %zu banks, %.1f s\n",
                         static_cast<unsigned long long>(rows),
                         static_cast<unsigned long long>(addressed), descs.size(),
                         std::chrono::duration<double>(Clock::now() - fill_begin).count());
            std::fflush(stderr);
        }
        if (freeze_mode) { residency->materialize_arena(); }
        if (freeze_mode && residency->arena_device_base() == nullptr) {
            // The freeze route's whole point is a placement the Device can name. A fallback to
            // pageable memory would still run, but every "host route" would be an upload, no table
            // could be captured, and no counter would say so. Fail where it is visible.
            throw std::runtime_error(
                "NINFER_HOST_FREEZE requires a device-accessible pinned arena; the mapped "
                "allocation was refused (see [host] arena mapped ... device_accessible=0)");
        }
        placement.host_experts =
            static_cast<std::uint64_t>(residency->slot_capacity());
        instance.expert_host_residency = std::move(residency);
    }
    placement.slot_bytes = instance.expert_cache->slot_bytes();
    placement.gpu_experts = instance.expert_cache->resident_experts();
    for (const auto& bank : requirements.banks) { placement.total_experts += bank.count; }
    // One step routes up to `routed_top_k` experts per lane inside each bank, so a pool holding that
    // many slots per bank runs a step without streaming anything in. Expressed in bytes, this is the
    // number a caller can size a tier by (Engine::expert_step_bytes) - the model's activation rather
    // than a constant - and the one that says whether a run should be attempted at all.
    {
        const std::uint64_t lanes = std::max<std::uint32_t>(1, options.max_concurrency);
        instance.expert_step_bytes_ =
            expert_step_slots(requirements.banks, lanes, routed_top_k) * placement.slot_bytes;
    }
    // Whatever the pool does not keep is served by the cache's source: the retained Host replica
    // when one exists, the artifact otherwise. The residency arena above is an extra cache in
    // front of that source, not a separate tier.
    const auto streamed = placement.total_experts > placement.gpu_experts
                              ? placement.total_experts - placement.gpu_experts
                              : 0;
    // port (sm_89): these two numbers describe different things and used to overwrite each other.
    // host_experts is the RAM cache in front of the source (set where the residency is built);
    // file_experts is how many experts of the model the pool has no slot for. Reporting the second
    // as the first made a healthy 4 GiB host tier read as `host_claim=0 (arena is smaller)`.
    placement.file_experts = streamed;
    if (instance.expert_host_residency) {
        placement.host_experts =
            static_cast<std::uint64_t>(instance.expert_host_residency->slot_capacity());
    }
    // P1.4: the cold range is an OBSERVATION - what neither warm tier holds - and all three terms
    // come from this placement, the same source the `[budget] experts: ... unslotted=NN of MM` line
    // prints, not a second calculation. That is why the plan is reported here and not where it was
    // decided: its last line needs an answer only the attach knows.
    plan.set_cold_range(placement.total_experts, placement.gpu_experts, placement.host_experts);
    plan.report();
    return placement;
}

void validate_options(const EngineOptions& options) {
    if (options.artifact_path.empty()) {
        throw std::invalid_argument("Engine artifact_path must not be empty");
    }
    if (options.artifact_path.extension() != ".ninfer") {
        throw std::invalid_argument("NInfer accepts only .ninfer artifacts");
    }
    if (options.max_context == 0) {
        throw std::invalid_argument("Engine max_context must be nonzero");
    }
    switch (options.kv_capacity.mode) {
    case KvCapacityMode::Explicit:
        if (options.kv_capacity.explicit_tokens == 0) {
            throw std::invalid_argument("Engine explicit kv_capacity must be nonzero");
        }
        if (options.kv_capacity.automatic_headroom_bytes != 0) {
            throw std::invalid_argument(
                "Engine explicit kv_capacity must not carry automatic headroom");
        }
        break;
    case KvCapacityMode::Automatic:
        if (options.kv_capacity.explicit_tokens != 0) {
            throw std::invalid_argument(
                "Engine automatic kv_capacity must not carry explicit tokens");
        }
        break;
    default:
        throw std::invalid_argument("Engine kv_capacity mode is invalid");
    }
    if (options.max_concurrency == 0 || options.max_concurrency > kMaximumConcurrency) {
        throw std::invalid_argument("Engine max_concurrency must be in [1,8]");
    }
    if (options.max_pending_requests == 0 || options.pending_timeout_ms == 0) {
        throw std::invalid_argument("Engine pending request capacity and timeout must be nonzero");
    }
    if (options.enable_vision && options.media_live_bytes == 0) {
        throw std::invalid_argument(
            "Engine media_live_bytes must be nonzero when Vision is enabled");
    }
    if (options.media_preprocess_threads > 64) {
        throw std::invalid_argument("Engine media_preprocess_threads must be in [0,64]");
    }
}

std::uint64_t current_free_host_bytes() {
#if defined(_WIN32)
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof(status);
    if (GlobalMemoryStatusEx(&status) != 0) { return status.ullAvailPhys; }
#endif
    return 0;
}

// What a pinned (and mapped) block can actually be backed by. Pinned memory is committed to the page
// file, and on WDDM the Device allocations are charged to the same budget: measured on this box with
// the 17.5 GiB pool held, `GlobalMemoryStatusEx` reported avail commit 23.3 GiB before the arena and
// the 22.4 GiB default arena succeeded. Physical RAM alone is not this number, which is why the
// arena's share of free RAM overshoots on a machine that also holds a 22 GiB expert pool.
// nullopt means "this box cannot be measured", which is a different answer from a measured zero -
// see runtime/engine/host_arena_budget.h for why the two must not share a return value.
std::optional<std::uint64_t> current_commit_headroom_bytes() {
#if defined(_WIN32)
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof(status);
    if (GlobalMemoryStatusEx(&status) != 0) {
        // Keep a gigabyte for what the process still has to allocate after the tier (staging, the
        // run's own host buffers). Without it the request lands on the edge, and the edge is not a
        // smaller tier - see allocate_host_arena.
        constexpr std::uint64_t kReserve = 1ull << 30;
        return status.ullAvailPageFile > kReserve ? status.ullAvailPageFile - kReserve : 0;
    }
#endif
    return std::nullopt;
}

std::uint64_t current_total_physical_bytes() {
#if defined(_WIN32)
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof(status);
    if (GlobalMemoryStatusEx(&status) != 0) { return status.ullTotalPhys; }
#endif
    return 0;
}

std::uint64_t current_commit_available_bytes() {
#if defined(_WIN32)
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof(status);
    if (GlobalMemoryStatusEx(&status) != 0) { return status.ullAvailPageFile; }
#endif
    return 0;
}

#if defined(_WIN32)
namespace {

// Strata 67c2a95ce / e24c03943: the WDDM shared-segment (DXGI non-local) budget a CUDA-pinned host
// page is charged to. `luid` names the adapter of the CUDA device; null selects the discrete
// adapter with the most dedicated VRAM, which is the only answer available in
// normalize_engine_options() before a CUDA context exists. dxgi.dll is loaded on demand so a
// process that never pins keeps its imports (the shape Strata's platform/memory.cpp uses).
WddmSharedSegmentFacts query_wddm_shared_segment(const void* luid) {
    WddmSharedSegmentFacts out;
    HMODULE dxgi = LoadLibraryA("dxgi.dll");
    if (dxgi == nullptr) { return out; }
    using CreateFactoryFn = HRESULT(WINAPI*)(REFIID, void**);
    const auto create = reinterpret_cast<CreateFactoryFn>(
        GetProcAddress(dxgi, "CreateDXGIFactory1"));
    IDXGIFactory1* factory = nullptr;
    if (create == nullptr ||
        FAILED(create(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&factory))) ||
        factory == nullptr) {
        if (factory != nullptr) { factory->Release(); }
        FreeLibrary(dxgi);
        return out;
    }
    IDXGIAdapter1* chosen           = nullptr;
    SIZE_T         chosen_dedicated = 0;
    for (UINT i = 0;; ++i) {
        IDXGIAdapter1* adapter = nullptr;
        if (factory->EnumAdapters1(i, &adapter) == DXGI_ERROR_NOT_FOUND || adapter == nullptr) {
            break;
        }
        DXGI_ADAPTER_DESC1 desc{};
        if (SUCCEEDED(adapter->GetDesc1(&desc))) {
            const bool software = (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0;
            const bool match =
                luid != nullptr
                    ? std::memcmp(&desc.AdapterLuid, luid, sizeof desc.AdapterLuid) == 0
                    : (!software && (chosen == nullptr || desc.DedicatedVideoMemory > chosen_dedicated));
            if (match) {
                if (chosen != nullptr) { chosen->Release(); }
                chosen           = adapter;
                chosen_dedicated = desc.DedicatedVideoMemory;
                if (luid != nullptr) { break; }
                continue;
            }
        }
        adapter->Release();
    }
    if (chosen != nullptr) {
        IDXGIAdapter3*               adapter3 = nullptr;
        DXGI_QUERY_VIDEO_MEMORY_INFO info{};
        if (SUCCEEDED(chosen->QueryInterface(__uuidof(IDXGIAdapter3),
                                             reinterpret_cast<void**>(&adapter3))) &&
            adapter3 != nullptr &&
            SUCCEEDED(adapter3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL,
                                                     &info)) &&
            info.Budget > 0) {
            out.measured     = true;
            out.budget_bytes = info.Budget;
            out.usage_bytes  = info.CurrentUsage;
        }
        if (adapter3 != nullptr) { adapter3->Release(); }
        chosen->Release();
    }
    factory->Release();
    FreeLibrary(dxgi);
    return out;
}

} // namespace
#endif

WddmSharedSegmentFacts current_wddm_shared_segment_preferred() {
#if defined(_WIN32)
    return query_wddm_shared_segment(nullptr);
#else
    return {};
#endif
}

WddmSharedSegmentFacts current_wddm_shared_segment_for_cuda_device() {
#if defined(_WIN32)
    int device = 0;
    if (cudaGetDevice(&device) == cudaSuccess) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, device) == cudaSuccess) {
            return query_wddm_shared_segment(static_cast<const void*>(prop.luid));
        }
    }
    (void)cudaGetLastError();
    return query_wddm_shared_segment(nullptr);
#else
    return {};
#endif
}

// port (sm_89): R3's bytes, asked for before the arena exists so the ledger is told the truth
// rather than discovering the pool afterwards. Zero unless the read-ahead is on - an off switch
// must not move the arena size, or "prefetch off" stops being the baseline it is compared against.
//
// ledger 99: priced per bank stride (`slots * Σ stride_b`), which is how the tier lays the region out
// (it divides this number by the same sum). Charging one widest slot asked 32 MiB for 32 slots when
// the region costs 2928 MiB at one slot per bank - the tier then laid out zero slots a bank, so the
// switch turned on an empty region. Now 32 slots ask 2928 MiB and get 32 slots a bank (4608 slots).
std::uint64_t readahead_bytes(std::span<const ExpertBankLayout> banks) {
    const auto stride_sum =
        models::text_arch::execution::HostExpertResidency::stride_sum_for(
            banks, [](const ExpertBankLayout& bank) { return bank.entry_bytes; });
    return models::text_arch::execution::HostExpertResidency::prefetch_bytes_for(stride_sum);
}

std::uint64_t second_chance_budget_bytes(std::span<const ExpertBankLayout> banks) {
    const auto stride_sum =
        models::text_arch::execution::HostExpertResidency::stride_sum_for(
            banks, [](const ExpertBankLayout& bank) { return bank.entry_bytes; });
    return models::text_arch::execution::HostExpertResidency::second_chance_bytes_for(stride_sum);
}

// The host tier's block, allocated before its size is decided.
//
// The old shape decided a byte budget first (an estimate, a share of free RAM and a fixed `21 GiB`
// ceiling) and allocated it lazily at first use. That orders the two facts backwards: only the
// allocator knows how much of this box can be mapped right now, and on this machine the answer
// moves (22527 MiB refused / 21504 accepted in the morning; 20941 refused in the evening, 18432 and
// 16384 accepted). A probe is not a substitute - the same bytes were accepted by a probe and then
// refused by the real request milliseconds later, and the probe cost 3.7 s to map and unmap 22 GiB.
//
// So: ask for the candidate, but never for more than the commit headroom can back, and size the tier
// from the bytes that were granted. The property is fixed by the call - locked (the CPU half streams
// through it) and mapped (the Device addresses it directly) - because that is the only form whose
// absence this tier can be judged on: a pageable block still runs, and silently turns every
// Device-side route into an upload. There is no fallback below this point.
//
// Why the clamp instead of "fail, then step down one GiB and try again": a refused mapped allocation
// is TERMINAL in this process, so the step-down only ever produced a fake second chance. Measured
// (standalone probe on this box, RTX 4090 / Win11): with 21.5 GiB of Device memory held, avail commit
// was 23.3 GiB; asking 44 GiB failed, and the failed request left commit used=91.1 GiB of a
// 91.1 GiB limit - avail 0 - after which every later request in that process (40, 32, 24, 20, 16,
// 12 GiB) failed with `resource already mapped`. In the engine the same pattern printed 42 attempts
// and no success. So the size is chosen from the budget that actually backs pinned memory before
// the first call, not discovered by breaking the process.
//
// `exact` is the explicit-override form (NINFER_EXPERT_HOST_ARENA_MB): a size the caller named is
// asked for as named, with no clamp - otherwise an impossible experiment would silently run at a
// smaller arena and the numbers would not be comparable. A refusal there is the caller's error.
//
// A measured zero headroom is not "no clamp" any more (V10-75): it is the answer that the block
// cannot exist, and host_arena_ask() keeps it apart from "this box cannot be measured".
models::text_arch::execution::HostArenaBlock allocate_host_arena(std::uint64_t want_bytes,
                                                               bool          exact) {
    models::text_arch::execution::HostArenaBlock block;
    if (want_bytes == 0) { return block; }
    const std::uint64_t                asked  = want_bytes;
    const std::optional<std::uint64_t> budget = current_commit_headroom_bytes();
    const std::uint64_t                len    = host_arena_ask(asked, budget, exact);
    if (len == 0) {
        // Only a measured zero reaches this line: unknown budgets stand as named and a measurable
        // budget above zero clamps to itself. Refusing here is what keeps the process's commit
        // intact - an attempt the budget already says cannot be backed only spends it.
        std::fprintf(stderr,
                     "[host] arena allocation failed: asked %llu MiB, but the commit budget has no "
                     "headroom left for a pinned, mapped block (avail page file after the reserved "
                     "gigabyte: 0 bytes) - the host expert tier cannot exist\n",
                     static_cast<unsigned long long>(asked >> 20));
        std::fflush(stderr);
        throw std::runtime_error("expert host arena: no commit headroom for " +
                                 std::to_string(asked >> 20) + " MiB");
    }
    void*      locked = nullptr;
    const auto status =
        cudaHostAlloc(&locked, static_cast<std::size_t>(len), cudaHostAllocMapped);
    // Both lines below report the budget, and "unknown" is a real answer there: a box that could
    // not be measured must not print as a box with zero headroom.
    const std::string headroom =
        budget.has_value() ? std::to_string(*budget >> 20) + " MiB" : std::string("unknown");
    if (status == cudaSuccess) {
        void*      device = nullptr;
        const auto alias  = cudaHostGetDevicePointer(&device, locked, 0);
        if (alias != cudaSuccess) {
            // The mapping was granted but the alias was not: the bytes are real, the Device just
            // cannot name them. Clear the error so it cannot surface at the next launch and report
            // the state on the same line as the size.
            (void)cudaGetLastError();
            device = nullptr;
        }
        block.host   = locked;
        block.device = device;
        block.bytes  = len;
        std::fprintf(stderr,
                     "[host] arena allocated %llu MiB (asked %llu, commit headroom %s) "
                     "device_accessible=%d - the tier is sized from this\n",
                     static_cast<unsigned long long>(len >> 20),
                     static_cast<unsigned long long>(asked >> 20), headroom.c_str(),
                     device != nullptr ? 1 : 0);
        std::fflush(stderr);
        return block;
    }
    (void)cudaGetLastError();
    // Fail at the allocation point. The alternative is what this replaces: a pageable stand-in that
    // still runs, keeps every Device-side route an upload, and surfaces at the first attention
    // launch as `cudaErrorLaunchOutOfResources` at qsa/prepare_launch.cu:333 - a sizing failure that
    // reads as a kernel bug. The first line names the arena, the bytes asked for and the driver's own
    // reason; the throw stops construction before any of that can be misattributed. No smaller
    // attempt follows: see the note above - a refusal has already spent the process's commit.
    std::fprintf(stderr,
                 "[host] arena allocation failed: asked %llu MiB (committed ask %llu MiB, headroom "
                 "%s) (%s) - the host expert tier cannot exist, there is no pageable stand-in "
                 "for it, and no smaller retry after a refusal\n",
                 static_cast<unsigned long long>(asked >> 20),
                 static_cast<unsigned long long>(len >> 20), headroom.c_str(),
                 cudaGetErrorString(status));
    std::fflush(stderr);
    throw std::runtime_error("expert host arena: cudaHostAlloc(Mapped) refused " +
                             std::to_string(len >> 20) + " MiB of the " +
                             std::to_string(asked >> 20) + " MiB asked for (" +
                             cudaGetErrorString(status) + ")");
}

// port (sm_89), 2026-11-29: the OTHER arena architecture, and the reason it is a mode rather than a
// fallback. The pinned block above is a warm CACHE: it holds what physical RAM allows, the rest
// streams from the artifact, and every miss is bytes over PCIe. That is the right shape when the
// expert payload cannot fit. When it can fit, the same bytes should be RESIDENCY instead:
//
//   * ordinary RAM, reserved once and committed one slot at a time as the tier fills (the tier's own
//     commit() already knows how: it VirtualAllocs MEM_COMMIT per slot and does nothing for a locked
//     arena). Nothing is locked, so the size is not capped by what a cudaHostAlloc will grant.
//   * no Device alias, by construction. Every Device route is therefore an upload, and the upload
//     path already carries a pinned staging ring (ExpertCache's copy pool, 1024 MiB priced in the
//     ledger) precisely for sources the Device cannot DMA from. That ring is the "pinned staging"
//     half of this architecture - it is small, it is reused every turn, and it is the only part that
//     has to be locked.
//
// The reference point is the same box running Strata on this artifact: 39.97 GiB of expert weights
// held as pageable RAM + a 14.70 GiB VRAM cache gives a 92.7-95.0% decode hit rate (ledger 95). What
// that buys is miss-free decode; what it costs is that the Device can no longer address the tier
// directly, which is why this is judged by measurement and not assumed.
//
// A reservation is address space, not RAM: a pageable block that is never filled costs nothing, and
// a slot that is filled costs one slot. That is what makes an over-large reservation safe here and
// an over-large cudaHostAlloc fatal.
models::text_arch::execution::HostArenaBlock allocate_pageable_host_arena(std::uint64_t want_bytes) {
    models::text_arch::execution::HostArenaBlock block;
    if (want_bytes == 0) { return block; }
#if defined(_WIN32)
    // Round up to the allocation granularity so the range is a whole number of pages.
    SYSTEM_INFO info{};
    GetSystemInfo(&info);
    const std::uint64_t granule = info.dwAllocationGranularity != 0 ? info.dwAllocationGranularity
                                                                    : 64ull * 1024;
    const std::uint64_t len = (want_bytes + granule - 1) / granule * granule;
    void* reserved = VirtualAlloc(nullptr, static_cast<SIZE_T>(len), MEM_RESERVE, PAGE_NOACCESS);
    if (reserved == nullptr) {
        std::fprintf(stderr,
                     "[host] pageable arena reservation failed: asked %llu MiB (%lu) - falling back "
                     "to the pinned cache\n",
                     static_cast<unsigned long long>(len >> 20), static_cast<unsigned long>(GetLastError()));
        std::fflush(stderr);
        throw std::runtime_error("expert host arena: pageable reservation of " +
                                 std::to_string(len >> 20) + " MiB failed");
    }
    block.host     = reserved;
    block.device   = nullptr; // no alias: every Device route is an upload through the staging ring
    block.bytes    = len;
    block.pageable = true;
    std::fprintf(stderr,
                 "[host] pageable arena reserved %llu MiB (asked %llu) - ordinary RAM, committed one "
                 "slot per fill, no Device alias; uploads go through the pinned staging ring\n",
                 static_cast<unsigned long long>(len >> 20),
                 static_cast<unsigned long long>(want_bytes >> 20));
    std::fflush(stderr);
    return block;
#else
    block.host     = std::malloc(static_cast<std::size_t>(want_bytes));
    if (block.host == nullptr) {
        throw std::runtime_error("expert host arena: pageable allocation failed");
    }
    block.bytes    = want_bytes;
    block.pageable = true;
    return block;
#endif
}

// V13-AB: the third state of the pinned block - a registered PREFIX of a reserved block.
//
// Measured on this box (4052-token prompt, chunk 4096, qwen4exp-iq3_xxs-v6):
//
//   arm                                      prefill      host tier
//   pinned, mapped, 21463 MiB (default)      397.6 tok/s  21.0 GiB locked, Device alias published
//   pinned, mapped, alias withheld           968.6 tok/s  21.0 GiB locked, uploads
//   pageable, 6402 MiB                       877.6 tok/s   6.3 GiB ordinary RAM
//
// The difference between the first two rows is ONE decision: whether the Device may address the
// arena. Kernels reading host rows over PCIe one line at a time is a per-line round trip; the
// uploader's staged copy is a bulk transfer. So the alias is what the default must not publish -
// and the way to make that structural rather than a switch is to stop registering the whole block.
//
// This allocator reserves the whole grant and locks only a prefix of it:
//   * the prefix is committed (VirtualAlloc MEM_COMMIT) and then cudaHostRegister(Portable) - one
//     whole-range attempt first, then a ladder of `slice_bytes` pieces that stops at the first
//     refusal (Strata's shape: 31.6 GiB refused on a 64 GiB box, layer slices granted ~1/3);
//   * everything past it stays reserved and is committed one slot at a time by the tier's own
//     commit(), exactly as a pageable block is;
//   * block.device stays null by construction, so no host_direct placement can be built over a
//     range half of which the Device cannot address. The tier also refuses to publish an alias if
//     one is ever handed to it.
// A copy out of the registered prefix needs no staging (the driver knows those pages are locked);
// a copy out of the tail is staged through the uploader's pinned slab.
models::text_arch::execution::HostArenaBlock
allocate_pinned_prefix_host_arena(std::uint64_t want_bytes, std::uint64_t pin_bytes,
                                  std::uint64_t slice_bytes) {
    models::text_arch::execution::HostArenaBlock block;
    if (want_bytes == 0) { return block; }
#if !defined(_WIN32)
    (void)pin_bytes;
    (void)slice_bytes;
    return allocate_pageable_host_arena(want_bytes);
#else
    SYSTEM_INFO info{};
    GetSystemInfo(&info);
    const std::uint64_t granule = info.dwAllocationGranularity != 0 ? info.dwAllocationGranularity
                                                                    : 64ull * 1024;
    const std::uint64_t len = (want_bytes + granule - 1) / granule * granule;
    void* reserved = VirtualAlloc(nullptr, static_cast<SIZE_T>(len), MEM_RESERVE, PAGE_NOACCESS);
    if (reserved == nullptr) {
        std::fprintf(stderr,
                     "[host] pinned-prefix reservation failed: asked %llu MiB (%lu) - falling back to "
                     "the mapped cache\n",
                     static_cast<unsigned long long>(len >> 20),
                     static_cast<unsigned long>(GetLastError()));
        std::fflush(stderr);
        return allocate_host_arena(want_bytes, /*exact=*/true);
    }
    bool        last_commit_failed  = false;
    cudaError_t last_register_error = cudaSuccess;
    const auto commit_and_register = [&](std::uint64_t offset, std::uint64_t bytes, bool mapped) {
        if (VirtualAlloc(static_cast<std::byte*>(reserved) + offset, static_cast<SIZE_T>(bytes),
                         MEM_COMMIT, PAGE_READWRITE) == nullptr) {
            last_commit_failed = true;
            return false;
        }
        last_commit_failed = false;
        // Portable: the pages stay locked for every context in the process, which is what makes the
        // uploader's copy engine able to read them. Mapped only when the caller asked for a Device
        // alias of the WHOLE block (P4.6a's activation knob): a partial mapping has no single Device
        // base, and publishing one is the failure this allocator exists to remove. A slice of the
        // ladder is therefore never mapped.
        const cudaError_t status = cudaHostRegister(
            static_cast<std::byte*>(reserved) + offset, static_cast<std::size_t>(bytes),
            cudaHostRegisterPortable | (mapped ? cudaHostRegisterMapped : 0));
        last_register_error = status;
        if (status != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        return true;
    };
    const std::uint64_t pin = std::min<std::uint64_t>(pin_bytes, len) / granule * granule;
    std::uint64_t pinned = 0;
    std::uint64_t used_slice = 0;
    int           slices = 0;
    bool          whole  = false;
    // P4.6a activation knob: NINFER_TIER_ALIAS=1 registers the whole pinned prefix as Portal+Mapped
    // and publishes its Device base, so `HostExpertResidency` can arm the two-leg expert view
    // (`placement_mode`) instead of keeping a CPU half that reads the routes back. `=decode` is the
    // S3 Slice B form: the alias is registered and published the same way, but the split path is held
    // off it until the first decode step (arm_host_placement), so prefill keeps its batched upload
    // turn and only decode goes Device-direct. Default off, so the measured unmapped behaviour is
    // unchanged.
    const char* tier_alias_env = std::getenv("NINFER_TIER_ALIAS");
    const bool alias_asked = tier_alias_env != nullptr && std::strcmp(tier_alias_env, "0") != 0;
    if (pin != 0 && alias_asked) {
        if (commit_and_register(0, pin, /*mapped=*/true)) {
            pinned = pin;
            whole  = true;
            void* alias = nullptr;
            if (cudaHostGetDevicePointer(&alias, reserved, 0) == cudaSuccess && alias != nullptr) {
                block.device = alias;
                std::fprintf(stderr, "[host] tier alias: published dev=%p over %llu MiB\n", alias,
                             static_cast<unsigned long long>(pin >> 20));
                std::fflush(stderr);
            } else {
                (void)cudaGetLastError();
                std::fprintf(stderr, "[host] tier alias: cudaHostGetDevicePointer refused, the block "
                                     "stays mapped but unpublished\n");
                std::fflush(stderr);
            }
        } else {
            std::fprintf(stderr, "[host] tier alias: mapped register of %llu MiB refused; falling "
                                 "back to the unmapped prefix\n",
                         static_cast<unsigned long long>(pin >> 20));
            std::fflush(stderr);
        }
    }
    if (pin != 0 && !whole) {
        if (commit_and_register(0, pin, /*mapped=*/false)) {
            pinned = pin;
            whole  = true;
        } else {
            // The ladder: one piece at a time, stopping at the first refusal. cudaHostRegister
            // leaves nothing locked when it fails and the pages stay committed, which the
            // reservation owns either way. A refusal after some pieces is followed by Strata's
            // Q4-06 backoff (e24c03943): the trailing ~2 GiB of registered slices are released so
            // the streams and buffers that come later still have headroom under the WDDM budget.
            const std::uint64_t slice =
                std::max<std::uint64_t>(granule, (slice_bytes / granule) * granule);
            used_slice = slice;
            std::vector<std::uint64_t> slice_lens;
            bool                       refused = false;
            for (std::uint64_t offset = 0; offset < pin; offset += slice) {
                const std::uint64_t piece = std::min(slice, pin - offset);
                if (!commit_and_register(offset, piece, /*mapped=*/false)) {
                    refused = true;
                    break;
                }
                pinned = offset + piece;
                slice_lens.push_back(piece);
                ++slices;
            }
            const char* refusal = last_commit_failed
                                      ? "VirtualAlloc(MEM_COMMIT) refused"
                                      : (last_register_error != cudaSuccess
                                             ? cudaGetErrorString(last_register_error)
                                             : "driver refused");
            if (refused && !slice_lens.empty()) {
                const std::uint64_t peak_locked = pinned;
                const std::size_t   drop = pin_slices_to_release_on_refusal(slice_lens);
                std::uint64_t       released = 0;
                for (std::size_t k = 0; k < drop && !slice_lens.empty(); ++k) {
                    const std::uint64_t piece = slice_lens.back();
                    const std::uint64_t off   = pinned - piece;
                    (void)cudaHostUnregister(static_cast<std::byte*>(reserved) + off);
                    (void)cudaGetLastError();
                    pinned = off;
                    released += piece;
                    slice_lens.pop_back();
                    --slices;
                }
                std::fprintf(stderr,
                             "[host] pinned prefix: driver refused further pinning at %.2f GiB "
                             "locked (%s); released %.2f GiB headroom -> %.2f GiB kept; the rest "
                             "stays in host RAM (NINFER_HOST_PIN_GIB / "
                             "NINFER_WDDM_SHARED_RESERVE_MIB tune the prefix)\n",
                             static_cast<double>(peak_locked) / 1073741824.0, refusal,
                             static_cast<double>(released) / 1073741824.0,
                             static_cast<double>(pinned) / 1073741824.0);
                std::fflush(stderr);
            } else if (refused) {
                std::fprintf(stderr,
                             "[host] pinned prefix: driver refused the CUDA-pinned prefix (%s); "
                             "the whole %llu MiB arena stays in host RAM\n",
                             refusal, static_cast<unsigned long long>(len >> 20));
                std::fflush(stderr);
            }
        }
    }
    block.host               = reserved;
    // `block.device` keeps the alias published by the NINFER_TIER_ALIAS branch above; it is null when
    // that knob is off or the mapped registration was refused, which is the behaviour every recorded
    // experiment so far measured.
    block.bytes              = len;
    block.pageable           = true;
    block.pinned_bytes       = pinned;
    block.pinned_slice_bytes = whole ? 0 : used_slice;
    std::fprintf(stderr,
                 "[host] pinned prefix: pinned=%llu MiB (%llu MiB asked) / pageable=%llu MiB | "
                 "whole=%d slices=%d | alias=%s | the tail is staged through the pinned slab\n",
                 static_cast<unsigned long long>(pinned >> 20),
                 static_cast<unsigned long long>(pin >> 20),
                 static_cast<unsigned long long>((len - pinned) >> 20), whole ? 1 : 0, slices,
                 block.device != nullptr ? "published" : "not published");
    std::fflush(stderr);
    return block;
#endif
}

// Host-side arena for experts the Device pool cannot hold. It takes what the caller says the host
// tier could usefully hold, capped by a share of free RAM so one process cannot claim the box.
// Anything past that streams in from the artifact: RAM first, SSD only when it does not fit.
// NINFER_EXPERT_HOST_ARENA_MB overrides the result when a fixed budget is wanted. The result is a
// CANDIDATE now: allocate_host_arena() above is what turns it into bytes the tier can address.
//
// port (sm_89), ledger 99: the share depends on what the tier IS, so the mode is an argument.
//
//   pinned    (`residency` false) a CACHE. Half of usable RAM, unchanged, and right: it must leave
//             RAM for the artifact pages it still streams from, and for the mapping's own headroom.
//   pageable  (`residency` true) RESIDENCY. The ask is the payload clipped to usable RAM - no
//             halving. This tier exists to hold the whole complement, and its block is reserved once
//             and committed one slot per fill, so what a large ask costs is address space, not RAM.
//             Halving it is what kept the full-residency arm at 22.4 GiB (35344 slots) when the
//             complement is 32018 MiB: the formula was a cache's, applied to a residence.
//
// An explicit NINFER_EXPERT_HOST_ARENA_MB still wins in both modes - it is the one number a recorded
// experiment can hold fixed.
std::uint64_t host_expert_arena_bytes(std::uint64_t want_bytes, bool residency) {
    const auto free_bytes = current_free_host_bytes();
    const auto share = [&] {
        if (free_bytes == 0) { return want_bytes; }
        // Leave the box room to breathe before taking a share. "Half of free" does not reserve any:
        // the arena is MAPPED (and on the fallback path PINNED), so the mapping itself needs headroom
        // on top of the arena it is mapping. Measured on this box, 2026-11-16: with ~52 GiB free the
        // arena came out at 26 GiB, `[host] mapped allocation of 26073 MiB failed: out of memory -
        // trying a registered fallback` followed, the registered fallback succeeded, and the run then
        // died at the first attention launch (`qsa/prepare_launch.cu:333`,
        // cudaErrorLaunchOutOfResources) - a sizing failure that reads exactly like a kernel bug, and
        // that a reserve of this kind prevents.
        //
        // The reserve is max(8 GiB, 1/8 of free): the constant covers a desktop that grows while the
        // model loads (a browser tab is a gigabyte), the fraction scales with the box. The share is
        // still a half of what REMAINS, so the arena does not grow into the reserve.
        const std::uint64_t reserve =
            std::max<std::uint64_t>(8ull << 30, free_bytes / 8);
        const std::uint64_t usable = free_bytes > reserve ? free_bytes - reserve : 0;
        // ledger 99: one rule per kind of tier. The residence gets the payload (bounded by what the
        // box can actually hold once the reserve is kept); the cache gets half of what remains.
        if (residency) { return std::min<std::uint64_t>(want_bytes, usable); }
        return usable / 2;
    }();
    // There used to be a fixed `21 GiB` ceiling here. It is gone: a constant that has to track a
    // refusal cliff which moves within one day (22527 MiB in the morning, 20941 MiB at night) is a
    // guess with a date on it, and it was the reason "how much the tier may hold" and "how much
    // could actually be allocated" disagreed. The candidate below is an ASK; allocate_host_arena()
    // discovers the answer and the tier is sized from it.
    // port (sm_89): the 4 GiB working-set cap is gone, and the RAM share is now half instead of a
    // quarter.
    //
    // That cap was measured on the 35B split path, whose complement is a few GiB: there, a larger
    // arena spread the same working set over more pages and cost 0.43 ms per expert against
    // 0.041 ms - "more arena" really was worse. It does not transfer to an artifact whose
    // complement is 67.5 GiB: capping at 4 GiB keeps 63 GiB of experts on the artifact and turns
    // every CPU-half fill into a physical read (measured: 55200 unslotted experts, 1004 slots of
    // tier, 3.16 tok/s decode). The cap is therefore a function of the ask: a small complement is
    // still bounded by it, a large one is bounded by RAM instead.
    constexpr std::uint64_t kSmallWorkingSetCap = 4ull << 30;
    std::uint64_t budget = std::min<std::uint64_t>(want_bytes, share);
    if (want_bytes <= kSmallWorkingSetCap) {
        budget = std::min<std::uint64_t>({want_bytes, share, kSmallWorkingSetCap});
    }
    if (const char* value = std::getenv("NINFER_EXPERT_HOST_ARENA_MB"); value != nullptr && *value) {
        const auto mib = std::strtoull(value, nullptr, 10);
        // An explicit budget replaces the RAM share rather than tightening it, so a run can ask for
        // the whole model when the machine has room. It has to replace the working-set estimate too:
        // clamping to `want_bytes` made every request above the estimate (~937 MiB on this model) a
        // silent no-op, which is why earlier sweeps measured 600 MiB and 4 GiB as identical and
        // concluded the arena size did not matter.
        if (mib != 0) { budget = mib << 20; }
        return budget;
    }
    return budget;
}

// port (sm_89) / P1c: is the KV residency model in force for this construction?
//
// The CONTROLLER owns it now (core/controller_mode.h: auto and performance tier, stable does not).
// The two switches it used to require are overrides only:
//   * NINFER_KV_NO_HOST_RESIDENCY wins over everything - it is the A/B arm, and it is also how the
//     historical "minimum Engine runtime reservation requires ..." failure is reproduced;
//   * NINFER_KV_HOST_RESIDENCY names the decision outright, either way, so a recorded arm stays
//     reproducible.
// With neither set, no environment variable is needed for the default any more, which is what made
// the tier impossible to reach from the shipped command line.
//
// Tiering the curve minimum means the Device pool is deliberately smaller than max_context, and a
// page the Device does not hold is fetched before the step that reads it. That is the right trade for
// a 256K plan on a 24 GB card and the wrong default for a `stable` deployment, which is exactly the
// distinction the mode now draws.
bool kv_host_residency_requested(const EngineOptions& options) {
    (void)options;
    if (const char* off = std::getenv("NINFER_KV_NO_HOST_RESIDENCY");
        off != nullptr && *off != '\0' && std::strcmp(off, "0") != 0) {
        return false;
    }
    if (const char* on = std::getenv("NINFER_KV_HOST_RESIDENCY"); on != nullptr) {
        return *on != '\0' && std::strcmp(on, "0") != 0;
    }
    return controller_residency_policy(controller_mode()).kv_host_tiering;
}

// Device memory a residency plan keeps free. It is priced from free-after-weights, and the graph
// capture plus the driver's own storage are paid from that same budget afterwards - measured on this
// card the capture alone adds ~54 MiB. A plan with zero slack dies inside the capture instead of
// starting, so the reservation holds this much back (overridable for a sweep).
//
// port (sm_89): 512 MiB was the first value and it is too small on this card. This is not a capture
// allowance: it is the room the process must still have AFTER the plan is priced, and everything the
// desktop, the driver or a later allocation takes comes out of it. When it runs out, WDDM pages this
// process's own allocations - the KV pool among them.
//
// Measured on the 256K dense arm (RTX 4090, 19 GiB of resident weights):
//   * 512 MiB -> 1,610-1,633 resident page groups (39.3-39.9%), free_after_startup 0.61-0.65 GiB
//   * 2 GiB   ->   910-932 resident page groups (22.2-22.8%), free_after_startup 2.23-2.29 GiB
// The extra margin is what absorbs memory the process does not control. With a second process holding
// Device memory (the "the desktop took it after startup" case) the 512 MiB arm is consistently slower:
// 16K-token prefill 1,998 tok/s against 2,392 at 2 GiB held by that process, and 457 against 788 tok/s
// at 12 GiB held. Hence 2 GiB as the default; NINFER_KV_RESIDENCY_SLACK_MB still overrides it.
struct KvResidencySlackChoice {
    std::size_t bytes = 0;
    std::string source;
};

// Room the plan leaves free on the Device. It is priced BEFORE any allocation, so it cannot be a
// controller decision: the KV dial is a one-way shrink actuator inside [floor, hi], and hi is this
// figure. It also guards memory the process does not control (desktop, driver, WDDM), which no
// runtime signal can predict.
//
// port (sm_89), measured on the 24 GB 4090 with the 173k arm (rk4v4-e8, MTP, same prompts):
//   slack 2048 MiB ->   904 resident pages,  57,856 tokens, prefill 2,888-2,941 tok/s
//   slack 1024 MiB -> 3,511 resident pages, 224,704 tokens, prefill 1,599-1,912 tok/s
//   slack  512 MiB -> 4,025 resident pages, 257,600 tokens, prefill   876-898 tok/s
//   slack  256 MiB -> 4,282 resident pages, 274,048 tokens, prefill 919-1,026 plus one 243 s
//                     page-out storm (66 tok/s) - the WDDM eviction the floor exists for
// The knee sits between 1 and 2 GiB, so auto takes device/12 (24 GiB -> 2 GiB), floor 512 MiB,
// ceiling 4 GiB. An explicit --kv-residency-slack-mib is the caller's trade, and the log names it.
KvResidencySlackChoice kv_residency_slack_bytes() {
    if (const char* text = std::getenv("NINFER_KV_RESIDENCY_SLACK_MB");
        text != nullptr && *text != '\0') {
        const auto mib = std::strtoull(text, nullptr, 10);
        return {static_cast<std::size_t>(mib) << 20, "NINFER_KV_RESIDENCY_SLACK_MB"};
    }
    constexpr std::size_t kFloor = 512ULL << 20;
    constexpr std::size_t kCeil  = 4096ULL << 20;
    std::size_t free_bytes       = 0;
    std::size_t total_bytes      = 0;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess || total_bytes == 0) {
        return {kFloor, "default (device query failed, floor 512 MiB)"};
    }
    const std::size_t derived = total_bytes / 12;
    const std::size_t bytes   = std::min(kCeil, std::max(kFloor, derived));
    char source[96];
    std::snprintf(source, sizeof(source), "derived: device/12 of %zu MiB, floor 512 MiB",
                  total_bytes >> 20);
    return {bytes, source};
}

// The residency contract is read from the environment while the decoder layout is planned
// (state/decoder_state.cpp owns that gate), so the plan has to declare the window it will install
// before the layout is built rather than after.
void set_environment_value(const char* name, const std::string& value) {
#if defined(_WIN32)
    (void)_putenv_s(name, value.c_str());
#else
    (void)setenv(name, value.c_str(), 1);
#endif
}

// Strata 3c6f02830 F19: a transient <16 MiB free-VRAM reading (WDDM / driver hiccup) is retried
// after 50/100/200 ms with a cudaDeviceSynchronize before the caller treats it as final. The
// first reading is returned untouched when it is healthy (>= low_threshold_bytes), so the normal
// path costs no sleep and no extra query. Enabled by default on Windows; NINFER_WDDM_TRANSIENT_RETRY
// names it explicitly (0 disables, non-zero enables on other platforms too).
DeviceFreeReading read_device_free_sample(std::size_t low_threshold_bytes) {
    DeviceFreeReading reading;
    reading.status = cudaMemGetInfo(&reading.free_bytes, &reading.total_bytes);
    const char* env = std::getenv("NINFER_WDDM_TRANSIENT_RETRY");
    bool        retry = true;
    if (env != nullptr && *env != '\0') {
        retry = !(env[0] == '0' && env[1] == '\0');
    } else {
#if defined(_WIN32)
        retry = true;
#else
        retry = false;
#endif
    }
    if (!retry) { return reading; }
    const bool low = reading.status != cudaSuccess ||
                     reading.free_bytes < low_threshold_bytes;
    if (!low) { return reading; }
    const std::size_t first_free = reading.free_bytes;
    for (int r = 0; r < 3; ++r) {
        std::this_thread::sleep_for(
            std::chrono::milliseconds(kWddmTransientRetryDelaysMs[r]));
        (void)cudaDeviceSynchronize();
        reading.status = cudaMemGetInfo(&reading.free_bytes, &reading.total_bytes);
        if (reading.status == cudaSuccess && reading.free_bytes >= low_threshold_bytes) {
            std::fprintf(stderr,
                         "[device] transient low-VRAM read recovered to %llu MiB free after retry "
                         "(was %llu MiB)\n",
                         static_cast<unsigned long long>(reading.free_bytes >> 20),
                         static_cast<unsigned long long>(first_free >> 20));
            std::fflush(stderr);
            return reading;
        }
    }
    if (reading.status != cudaSuccess) { (void)cudaGetLastError(); }
    return reading;
}

std::size_t current_free_device_bytes(bool wddm_evictable_budget = false,
                                     std::size_t weights_bytes = 0) {
    // A raw zero/transient reading is retried; the optimistic WDDM-evictable arm only retries on
    // a zero/failed raw read (its own budget is computed from total/weights afterwards).
    const DeviceFreeReading reading = read_device_free_sample(
        wddm_evictable_budget ? std::size_t{1}
                              : static_cast<std::size_t>(kWddmTransientLowVramBytes));
    CUDA_CHECK(reading.status);
    std::size_t free_bytes  = reading.free_bytes;
    std::size_t total_bytes = reading.total_bytes;
    (void)total_bytes;
#if defined(_WIN32)
    // Allow WDDM to evict background apps down to a 512 MiB non-evictable DWM display floor.
    constexpr std::size_t kMinDwmHeadroom = 512ULL * 1024ULL * 1024ULL;
    if (wddm_evictable_budget && total_bytes > weights_bytes + kMinDwmHeadroom) {
        const std::size_t evictable_free = total_bytes - weights_bytes - kMinDwmHeadroom;
        return std::max(free_bytes, evictable_free);
    }
#endif
    return free_bytes;
}

} // namespace

namespace {
bool set_env_default(const char* name, const char* value);
} // namespace

// Unified controller recipe (docs section 186; 2026-12-26 default-on q4native merge of the
// console-tuned preset): choose the tested env block from the deployment mode and the lane count
// once, before normalize_engine_options reads NINFER_EXPERT_CACHE_MB and before the family
// defaults price the chunk. The gate is: unset/empty -> q4native only (default); explicit "0" ->
// off; explicit non-zero -> the legacy path for every recognized variant. Only the q4native 262k
// generation scene the campaign measured is default-eligible; every explicit NINFER_* env still
// wins through set_env_default. The runtime half of the mode is the existing /control/mode path;
// startup-only differences are reported as restart_required by GET /control/state rather than
// silently ignored.
void apply_controller_recipe_defaults(EngineOptions& options) {
    const auto gate = ninfer::controller_recipe_gate();
    if (gate == ninfer::ControllerRecipeGate::Off) return;
    if (ninfer::controller_recipe_startup().applied) return;

    std::string artifact_name = options.artifact_path.filename().string();
    for (char& ch : artifact_name) {
        if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
    }
    const auto mode = ninfer::controller_mode();
    const auto variant =
        ninfer::controller_recipe_variant_from_artifact(artifact_name);
    if (!ninfer::controller_recipe_enabled_for_variant(variant)) {
        // Default gate: only the q4native scene; precision/e2/qwen4exp keep their old defaults.
        return;
    }
    ninfer::controller_recipe_note_variant(variant);
    auto profile =
        ninfer::controller_recipe_profile_for(variant, mode, options.max_concurrency);
    profile.mtp_backend = options.speculative.backend == SpeculativeBackend::Mtp;
    const bool qwen4exp_variant =
        variant == ninfer::ControllerRecipeVariant::Qwen4ExpPrecision ||
        variant == ninfer::ControllerRecipeVariant::Qwen4ExpE2 ||
        variant == ninfer::ControllerRecipeVariant::Qwen4ExpNative;
    const bool eligible =
        options.purpose == EnginePurpose::Generation &&
        (qwen4exp_variant ? options.max_context >= 4096U : options.max_context == 262144U) &&
        profile.supported && variant != ninfer::ControllerRecipeVariant::Unknown &&
        (std::getenv("NINFER_FAMILY_DEFAULTS") == nullptr ||
         std::strcmp(std::getenv("NINFER_FAMILY_DEFAULTS"), "0") != 0);
    if (!eligible) {
        std::fprintf(stderr,
                     "[recipe] gate=%s ignored for variant=%s mode=%s C=%u "
                     "context=%u purpose=%d artifact=%s (requires q4native/precision/e2 262k "
                     "generation, C in 1/2/4/8, NINFER_FAMILY_DEFAULTS!=0)\n",
                     ninfer::controller_recipe_gate_name(gate),
                     ninfer::controller_recipe_variant_name(variant),
                     ninfer::controller_mode_name(mode), options.max_concurrency,
                     options.max_context, static_cast<int>(options.purpose),
                     artifact_name.c_str());
        std::fflush(stderr);
        return;
    }

    // Unified auto-safe (default on; NINFER_RECIPE_AUTO_SAFE=0 disables and restores the pure
    // measured profile). The console-tuned q4native preset's free-VRAM tiers are now owned here
    // instead of tools/console's NVML check. The q4native decision uses the real cudaMemGetInfo
    // reading and the scene's heavy axes (vision or DFlash2 keep extra resident media/draft
    // buffers, raising the full-geometry threshold): below that, near (>=22000) is the final
    // stable-EC C4 tier EC14000, C8 EC12800 with state_images=8 (task-44 true-8 default: seeds and
    // holds all lanes so the admission grow cannot defer at the near headroom), C1-C2 EC14900,
    // state1 for C1/C2/C4; below 22000 is the low tier EC14000 / state1. NINFER_QSA_STREAM_SLOTS
    // is not emitted for q4native: QSA stays on the
    // KV/engine auto logic (QsaStreamRuntime min(n_blocks,32768) for C1/C2, family auto 8192
    // for C>=4 and 4096 for vision C>=8; task-56 raises only the C8 262k vision true-8 near
    // default to 16384 via controller_recipe_c8_qsa_stream_slots_default) and the
    // state-slot-major dynamic trade uses that real capacity. chunk4096 + ALLOW_BIG stay (the
    // console tuned tiers were measured with them) and
    // the one StateImage of C1/C2/C4 near grows through the existing state-slot-major admission
    // path when memory allows. Stable already owns the low geometry and is unchanged;
    // other variants keep the earlier chunk2048 / EC14000 thresholds. Thresholds are overridable
    // for A/B with NINFER_RECIPE_AUTO_SAFE_FULL_BELOW_MIB / _HEAVY_FULL_BELOW_MIB /
    // _NEAR_FLOOR_MIB (the older _CHUNK_BELOW_MIB / _GEOMETRY_BELOW_MIB names remain fallbacks).
    bool auto_safe = true;
    if (const char* value = std::getenv("NINFER_RECIPE_AUTO_SAFE");
        value != nullptr && *value != '\0' && std::strcmp(value, "0") == 0) {
        auto_safe = false;
    }
    if (auto_safe && variant != ninfer::ControllerRecipeVariant::Unknown) {
        const auto mib_env = [](const char* name, double fallback) {
            const char* text = std::getenv(name);
            if (text == nullptr || *text == '\0') return fallback;
            const double parsed = std::atof(text);
            return parsed > 0.0 ? parsed : fallback;
        };
        std::size_t free_bytes = 0, total_bytes = 0;
        if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess && total_bytes != 0) {
            const double free_mib = static_cast<double>(free_bytes) / 1048576.0;
            const bool heavy = options.enable_vision ||
                               options.speculative.backend == SpeculativeBackend::DFlash2;
            profile.auto_safe_heavy = heavy;
            profile.auto_safe_free_mib = static_cast<float>(free_mib);
            if (variant == ninfer::ControllerRecipeVariant::Q4Native) {
                const double light_full_below =
                    mib_env("NINFER_RECIPE_AUTO_SAFE_FULL_BELOW_MIB",
                            mib_env("NINFER_RECIPE_AUTO_SAFE_CHUNK_BELOW_MIB", 22750.0));
                const double heavy_full_below =
                    mib_env("NINFER_RECIPE_AUTO_SAFE_HEAVY_FULL_BELOW_MIB",
                            std::max(24300.0, light_full_below));
                const double near_floor =
                    mib_env("NINFER_RECIPE_AUTO_SAFE_NEAR_FLOOR_MIB",
                            mib_env("NINFER_RECIPE_AUTO_SAFE_GEOMETRY_BELOW_MIB", 22000.0));
                ninfer::ControllerRecipeAutoSafeThresholds thresholds;
                thresholds.full_below_mib = light_full_below;
                thresholds.heavy_full_below_mib = heavy_full_below;
                thresholds.near_floor_mib = near_floor;
                const auto tier = ninfer::controller_recipe_auto_safe_tier(
                    variant, mode, free_mib, heavy, thresholds);
                profile = ninfer::controller_recipe_apply_auto_safe(profile, tier);
                const std::string qsa_text =
                    profile.qsa_stream_slots == 0
                        ? std::string("auto")
                        : std::to_string(profile.qsa_stream_slots);
                std::fprintf(stderr,
                             "[recipe] auto-safe: free_gpu_mib=%.1f heavy=%d thresholds "
                             "full<%.0f (light %.0f heavy %.0f) near_floor=%.0f -> %s "
                             "(EC=%u qsa=%s state=%u chunk=%u)\n",
                             free_mib, heavy ? 1 : 0,
                             heavy ? heavy_full_below : light_full_below, light_full_below,
                             heavy_full_below, near_floor,
                             ninfer::controller_recipe_auto_safe_tier_name(tier),
                             profile.expert_cache_mb, qsa_text.c_str(),
                             profile.state_image_slots, profile.prefill_chunk);
            } else {
                const double chunk_below =
                    mib_env("NINFER_RECIPE_AUTO_SAFE_CHUNK_BELOW_MIB", 22750.0);
                const double geometry_below =
                    mib_env("NINFER_RECIPE_AUTO_SAFE_GEOMETRY_BELOW_MIB", 22500.0);
                const char* action = "none";
                if (free_mib < geometry_below && mode != ninfer::ControllerMode::Stable) {
                    profile.expert_cache_mb = 14000;
                    profile.qsa_stream_slots = 32768;
                    profile.state_image_slots = 1;
                    profile.prefill_chunk = 2048;
                    profile.allow_big_prefill_chunk = false;
                    profile.auto_safe = true;
                    profile.auto_safe_tier = ninfer::ControllerRecipeAutoSafeTier::Low;
                    action = "memory-geometry(EC14000,slots32768,state1,chunk2048)";
                } else if (free_mib < chunk_below && profile.prefill_chunk > 2048) {
                    profile.prefill_chunk = 2048;
                    profile.allow_big_prefill_chunk = false;
                    profile.auto_safe = true;
                    profile.auto_safe_tier = ninfer::ControllerRecipeAutoSafeTier::Near;
                    action = "chunk2048";
                }
                std::fprintf(stderr,
                             "[recipe] auto-safe: free_gpu_mib=%.1f thresholds chunk<%.0f "
                             "geometry<%.0f -> %s\n",
                             free_mib, chunk_below, geometry_below, action);
            }
            std::fflush(stderr);
        } else {
            std::fprintf(stderr, "[recipe] auto-safe: cudaMemGetInfo failed; profile unchanged\n");
            std::fflush(stderr);
        }
    }

    // Loop runtime (T>=2 mechanics) on C8 needs the capture point kept: the strict C8 throughput
    // recipe deliberately folds the near-tail capture group (KEEP_TAIL_CAPTURE=0), which leaves a
    // repeated loop prompt with cached=0 (docs 200: 35/43 vs 43/43 with keep-tail). This is a
    // startup-only profile choice; non-loop C8 stays 0 and set_env_default below still lets an
    // explicit operator NINFER_PREFILL_KEEP_TAIL_CAPTURE win. C1-C4/stable already keep the tail.
    profile = ninfer::controller_recipe_with_loop_capture(
        profile, ninfer::controller_recipe_loop_runtime_requested());
    if (profile.loop_capture_override) {
        std::fprintf(stderr,
                     "[recipe] loop runtime requested on C8 %s: KEEP_TAIL_CAPTURE=1 default "
                     "(startup-scoped; explicit env wins)\n",
                     ninfer::controller_mode_name(mode));
        std::fflush(stderr);
    }

    const auto env_defaults = ninfer::controller_recipe_env_defaults(profile);
    for (const auto& [name, value] : env_defaults) {
        set_env_default(name.c_str(), value.c_str());
    }
    // The tuned chunk is part of the profile, not an operator env. The gate is explicit, so the
    // profile owns prefill_chunk for this eligible scene (use another launch without the gate to
    // A/B a different chunk). This also bypasses the family clamp for the measured 4096 arms.
    if (profile.prefill_chunk != 0) {
        options.prefill_chunk = profile.prefill_chunk;
    }
    ninfer::controller_recipe_mark_applied(mode, options.max_concurrency, options.max_context,
                                           &profile);

    const std::string qsa_text =
        profile.qsa_stream_slots == 0 ? std::string("auto")
                                      : std::to_string(profile.qsa_stream_slots);
    std::fprintf(stderr,
                 "[recipe] gate=%s variant=%s family_policy=%s mode=%s C=%u context=%u profile=%s: %zu "
                 "env defaults (explicit env wins) chunk=%u EC=%uMiB qsa=%s state_images=%u "
                 "allow_big=%d keep_tail=%d live_quantum=%u auto_safe=%s heavy=%d "
                 "free_gpu_mib=%.1f mtp=%d\n",
                 ninfer::controller_recipe_gate_name(gate),
                 ninfer::controller_recipe_variant_name(variant), profile.family_policy,
                 ninfer::controller_mode_name(mode), options.max_concurrency, options.max_context,
                 profile.name, env_defaults.size(), options.prefill_chunk,
                 profile.expert_cache_mb, qsa_text.c_str(), profile.state_image_slots,
                 profile.allow_big_prefill_chunk ? 1 : 0, profile.keep_tail_capture ? 1 : 0,
                 profile.lane_quantum,
                 ninfer::controller_recipe_auto_safe_tier_name(profile.auto_safe_tier),
                 profile.auto_safe_heavy ? 1 : 0,
                 profile.auto_safe_free_mib >= 0.0f ? profile.auto_safe_free_mib : -1.0f,
                 profile.mtp_backend ? 1 : 0);
    for (const auto& [name, wanted] : env_defaults) {
        const char* actual = std::getenv(name.c_str());
        const bool overridden = actual != nullptr && std::strcmp(actual, wanted.c_str()) != 0;
        std::fprintf(stderr, "[recipe] %s=%s%s\n", name.c_str(),
                     actual != nullptr ? actual : wanted.c_str(),
                     overridden ? " (operator env wins)" : "");
    }
    std::fflush(stderr);
}

namespace {

std::string loop_artifact_key(std::string_view text) {
    std::string out;
    out.reserve(text.size());
    for (const unsigned char ch : text) {
        if (ch >= 'A' && ch <= 'Z') {
            out.push_back(static_cast<char>(ch - 'A' + 'a'));
        } else if ((ch >= 'a' && ch <= 'z') || (ch >= '0' && ch <= '9')) {
            out.push_back(static_cast<char>(ch));
        }
    }
    return out;
}

std::filesystem::path find_loop_safetensors(const std::filesystem::path& dir,
                                            std::string_view expected_name) {
    std::error_code ec;
    if (!std::filesystem::is_directory(dir, ec)) { return {}; }
    std::vector<std::filesystem::path> files;
    for (std::filesystem::directory_iterator it(dir, ec), end; !ec && it != end;
         it.increment(ec)) {
        if (!it->is_regular_file(ec)) { continue; }
        std::string ext = it->path().extension().string();
        for (char& ch : ext) {
            if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
        }
        if (ext == ".safetensors") { files.push_back(it->path()); }
    }
    if (files.empty()) { return {}; }
    std::sort(files.begin(), files.end());
    const auto key = loop_artifact_key(expected_name);
    if (!key.empty()) {
        for (const auto& file : files) {
            if (loop_artifact_key(file.stem().string()).rfind(key, 0) == 0) { return file; }
        }
    }
    if (files.size() == 1) { return files.front(); }
    // A pair of unrelated adapters in one looped/ directory (e.g. a per-family Qwen4 loop file
    // beside a generic ckpt_final) — only the 'loop' named one is unambiguous.
    std::filesystem::path loop_named;
    std::size_t loop_count = 0;
    for (const auto& file : files) {
        std::string name = file.filename().string();
        for (char& ch : name) {
            if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
        }
        if (name.find("loop") != std::string::npos) {
            loop_named = file;
            ++loop_count;
        }
    }
    if (loop_count == 1) { return loop_named; }
    return {};
}

// LOOP is default-on: discover a looped adapter from the artifact layout unless an explicit
// NINFER_LOOP_ADAPTER (even empty) is set or NINFER_LOOP_AUTOLOAD=0 opts out.
//
// Auto-loaded adapters start in stock T=1 bypass and default to T=1 (`auto` resolves to
// default_passes=1; explicit t2..tN still selects a looped depth). The startup plan still reserves
// the capacity (a second StateImage / KV table-row set and a 2x QSA host-tier). On large
// streamed-QSA C8 scenes the auto KV residency cap leaves the extra logical KV pages host-backed
// when the startup is T=1, so the stock plan keeps the v1.2.1 Device-resident QSA index and runs
// eager (the graph guard skips capture). A startup that actually requests a looped T>=2 schedule
// takes the mapped-host index planes, keeps those KV pages fully device-resident and trims the
// expert cache so T>=2 is graph-capturable. NINFER_LOOP_AUTOLOAD=0 restores the stock geometry
// opt-out.
void discover_loop_adapter_for_artifact(const std::filesystem::path& artifact_path) {
    if (std::getenv("NINFER_LOOP_ADAPTER") != nullptr || artifact_path.empty()) { return; }
    const char* autoload = std::getenv("NINFER_LOOP_AUTOLOAD");
    if (autoload != nullptr && autoload[0] == '0') { return; }
    const auto dir = artifact_path.parent_path();
    const auto dir_name = dir.filename().string();
    if (dir_name.empty()) { return; }
    std::filesystem::path found = find_loop_safetensors(dir / "looped", dir_name);
    if (found.empty()) {
        // <artifact_dir.parent>/loop/<artifact_dir-name-prefix>/ : longest existing prefix that
        // drops trailing variant/quant tokens (e.g. qwen4_35b_a3b_q4native -> qwen4_35b_a3b).
        for (std::size_t pos = dir_name.size();; ) {
            const auto prefix = dir_name.substr(0, pos);
            if (const auto candidate = dir.parent_path() / "loop" / prefix;
                !prefix.empty() && std::filesystem::is_directory(candidate)) {
                found = find_loop_safetensors(candidate, prefix);
                if (!found.empty()) { break; }
            }
            if (pos == 0) { break; }
            const auto underscore = dir_name.rfind('_', pos - 1);
            if (underscore == std::string::npos) { break; }
            pos = underscore;
        }
    }
    if (found.empty()) { return; }
    set_env_default("NINFER_LOOP_ADAPTER", found.string().c_str());
    set_env_default("NINFER_LOOP_BYPASS", "1");
    // task-35: auto-loaded LOOP is a base capability, but its startup memory must not turn a
    // stock 262k/C4 scene into a WDDM pressure case. Default the planned capacity to T=2 (one
    // extra pass set) instead of the adapter metadata maximum (3 for dual-coda, up to 8 for v3).
    // The default depth stays T=1; explicit t2..tN selects a looped pass. An explicit operator
    // NINFER_LOOP_PASSES / NINFER_LOOP_MAX_PASSES / NINFER_LOOP_DEFAULT_PASSES still wins.
    const bool explicit_passes = [] {
        const char* passes_env = std::getenv("NINFER_LOOP_PASSES");
        return passes_env != nullptr && *passes_env != '\0';
    }();
    int auto_cap = 2;
    if (const char* passes_env = std::getenv("NINFER_LOOP_PASSES");
        passes_env != nullptr && *passes_env != '\0') {
        const int parsed = std::atoi(passes_env);
        if (parsed > auto_cap) { auto_cap = std::min(parsed, 8); }
    }
    set_env_default("NINFER_LOOP_PASSES", "2");
    if (!explicit_passes) { set_env_default("NINFER_LOOP_DEFAULT_PASSES", "1"); }
    const std::string auto_cap_text = std::to_string(auto_cap);
    set_env_default("NINFER_LOOP_MAX_PASSES", auto_cap_text.c_str());
    // The mapped-host QSA index planes (cd081272f, v1.4.0) are ~1.6 GB at 262K and pay for the
    // looped T>=2 full-KV graph plan. The auto-loaded default starts in stock T=1 bypass, where
    // the v1.2.1 Device-resident index is both faster (no per-layer PCIe index reads) and fits
    // because the T=1 plan does not force full-KV residency. Request host index only when the
    // startup actually selects a looped T>=2 schedule; an explicit operator value still wins.
    if (ninfer::loop_startup_looped_requested()) {
        set_env_default("NINFER_QSA_INDEX_LEAF_HOST", "1");
        set_env_default("NINFER_QSA_INDEX_COARSE_HOST", "1");
    }
    std::fprintf(stderr,
                 "[loop] auto-discovered adapter %s (stock T=1 bypass by default; "
                 "default depth T=1, capacity T=%d; /control/loop can switch modes; "
                 "explicit NINFER_LOOP_ADAPTER/PASSES/DEFAULT_PASSES/MAX_PASSES wins)\n",
                 found.string().c_str(), auto_cap);
    std::fflush(stderr);
}

} // namespace

EngineOptions normalize_engine_options(EngineOptions options) {
    host_context_budget_was_derived = false;
    discover_loop_adapter_for_artifact(options.artifact_path);
    // Explicit NINFER_LOOP_ADAPTER launches skip discovery. Their startup depth defaults to
    // NINFER_LOOP_PASSES (>=2) unless NINFER_LOOP_BYPASS=1 or NINFER_LOOP_DEFAULT_PASSES=1, so
    // only a genuinely looped startup takes the mapped-host index default for the T>=2 graph
    // plan. An explicit operator value wins.
    if (const char* adapter = std::getenv("NINFER_LOOP_ADAPTER");
        adapter != nullptr && *adapter != '\0' &&
        ninfer::loop_startup_looped_requested()) {
        set_env_default("NINFER_QSA_INDEX_LEAF_HOST", "1");
        set_env_default("NINFER_QSA_INDEX_COARSE_HOST", "1");
    }
    apply_controller_recipe_defaults(options);
    // task-38: opt-in repeatable three-tier policy (NINFER_REPEATABLE=1/true; default OFF).
    // Runs AFTER the recipe's env defaults (set_env_default, where an explicit operator value
    // wins, so the repeatable guarantees must overwrite them here) and BEFORE the Ada MTP
    // SPEC_COST auto-default in construct_model_once (which only writes when the env is empty,
    // so the forced "0" below wins). Inactive: no env write, no option change, no log line.
    {
        const auto repeatable = ninfer::runtime::resolve_repeatable_policy(
            /*deterministic_flag=*/false, options.speculative.draft_tokens);
        if (repeatable.active) {
            (void)ninfer::runtime::apply_repeatable_overrides(repeatable);
            options.speculative.draft_tokens = repeatable.draft_tokens;
            const std::string banner = ninfer::runtime::format_repeatable_banner(repeatable);
            if (!banner.empty()) { std::fprintf(stderr, "%s\n", banner.c_str()); }
            const std::string conflict =
                ninfer::runtime::format_repeatable_spill_conflict_warning(repeatable);
            if (!conflict.empty()) { std::fprintf(stderr, "%s\n", conflict.c_str()); }
            std::fflush(stderr);
        }
    }
    // port (sm_89): a streamed expert bank uploads and synchronizes inside each layer, which a
    // captured graph cannot contain. The environment names the pool for command-line tools.
    if (const char* host = std::getenv("NINFER_EXPERT_HOST"); host != nullptr && *host && *host != 0x30) {
        options.expert_host_copy = true;
    }
    if (options.expert_cache_bytes == 0) {
        if (const char* value = std::getenv("NINFER_EXPERT_CACHE_MB"); value != nullptr && *value) {
            if (std::strcmp(value, "auto") == 0) {
                options.expert_cache_bytes = kExpertCacheAuto;
            } else {
                const auto mib = std::strtoull(value, nullptr, 10);
                options.expert_cache_bytes = static_cast<std::size_t>(mib) << 20;
            }
        }
    }
    // MoE weights and KV can both spill to the Host tier. With streamed QSA and multiple lanes
    // the resident-expert default spends the whole honest budget before the KV planner, which
    // then falls back to the WDDM evictable budget (free_after -> 0, slow window). Let the
    // controller mode choose the priority before plan_load() sees expert_cache_bytes:
    //   all modes -> 17000 MiB expert cache, measured: free_after 1280.1 MiB and the
    //              95k console-like request completes (auto 110.4s, performance 114.5s;
    //              the resident plan timed out). A larger 18000 MiB left only 160.7 MiB free
    //              even though it completed 108.6s, so 17000 is the max safe common value.
    // Using ONE expert-cache value for all modes also makes POST /control/mode memory-invariant:
    // switching mode cannot require a resize (the allocation is not mode-dependent).
    // An explicit NINFER_EXPERT_CACHE_MB still wins.
    if (options.expert_cache_bytes == 0 && options.max_concurrency >= 2 &&
        std::getenv("NINFER_EXPERT_CACHE_MB") == nullptr &&
        qsa_streamed_enabled(controller_mode(), options.max_context)) {
        const ControllerMode mode = controller_mode();
        const std::size_t cache_mib = std::size_t{17000};
        options.expert_cache_bytes = cache_mib << 20;
        std::fprintf(stderr,
                     "[defaults] streamed-QSA controller=%s: expert cache -> %zu MiB "
                     "(leaves KV headroom; NINFER_EXPERT_CACHE_MB overrides)\n",
                     controller_mode_name(mode), cache_mib);
        std::fflush(stderr);
    }
    // port (sm_89): whether a streamed expert tier can keep its captured graph depends on the pool
    // layout, which is not known until attach_expert_cache() has sized it. construct_model_once()
    // clears the flag only when the pool has to stream between layers.
    // port (sm_89): a streamed expert tier makes every request wait for its window to load, so
    // the queue drains at a fraction of the resident rate. Scale the pending deadline with the
    // number of requests instead of failing them at the resident-speed timeout.
    if (options.expert_cache_bytes != 0 && options.max_concurrency > 1) {
        options.pending_timeout_ms *= options.max_concurrency;
    }
    switch (options.purpose) {
    case EnginePurpose::Generation:
        break;
    case EnginePurpose::CausalScoring:
        options.max_concurrency      = 1;
        options.max_pending_requests = 1;
        options.prefill_chunk        = 1024;
        options.kv_capacity          = KvCapacityPolicy::explicit_capacity(options.max_context);
        options.speculative          = {};
        options.enable_vision        = false;
        options.use_cuda_graph       = false;
        // appendix FF (M3 3.2b): everything here is forced for CausalScoring except the Host KV
        // capacity, which a caller may legitimately ask for (that is how the demotion path is
        // exercised). Zero - what every existing caller leaves it at - keeps the old behaviour.
        // The field is read while the temporary is built, so no local (and no default: jump) is needed.
        options.context_cache = ContextCacheOptions{
            .enabled             = false,
            .device_state_slots  = 0,
            .host_capacity_bytes = options.context_cache.host_capacity_bytes.value_or(0)};
        break;
    default:
        throw std::invalid_argument("Engine purpose is invalid");
    }
    if (options.max_concurrency == 0 || options.max_concurrency > kMaximumConcurrency) {
        throw std::invalid_argument("Engine max_concurrency must be in [1,8]");
    }

    ContextCacheOptions& cache      = options.context_cache;
    const std::uint32_t concurrency = options.max_concurrency;
    cache.device_state_slots        = cache.device_state_slots.value_or(concurrency);
    // P1c: --host-context-mib is optional. Unset derives a Host arena budget from free physical
    // memory, because a tiered plan needs a real figure to be solved against and the fixed
    // "8 GiB + 8 StateImages" the layout used to invent was unrelated to the box it ran on. The
    // fraction is HALF of free physical RAM, floored at 4 GiB. It is a cap, not a commitment: since
    // the arena pins 64 MiB extents on demand (host_context_arena.cpp), a budget the run never uses
    // costs nothing. The old one-eighth assumed the arena was committed up front. Causal scoring
    // keeps its named 0 (no Host backing) and is therefore untouched.
    if (!cache.host_capacity_bytes.has_value() && options.purpose == EnginePurpose::Generation) {
        const auto free_host = current_free_host_bytes();
        if (free_host != 0) {
            constexpr std::size_t kFloor   = 4ULL << 30;
            // task-94 (round 17): the derived host-context budget must leave an explicit host-RAM
            // margin beside the pinned host expert arena. Live v1.4.8 derived 24,288 MiB (1/2 of
            // 48,577 MiB free) while the recipe separately pinned a 19,000 MiB expert arena ->
            // 43.3 GiB claimed, leaving ~5 GiB before long-run pinned extents grow. Cap the
            // derived budget at free_host - arena - reserve (default reserve 8 GiB; env
            // NINFER_HOST_RAM_RESERVE_MIB, 0 restores the legacy half-of-free value). An explicit
            // --host-context-mib never reaches this branch, and the budget stays a lazy cap.
            std::uint64_t host_arena_bytes = 0;
            if (const char* arena_mb = std::getenv("NINFER_EXPERT_HOST_ARENA_MB");
                arena_mb != nullptr && *arena_mb != '\0') {
                char* arena_end = nullptr;
                const unsigned long long mib = std::strtoull(arena_mb, &arena_end, 10);
                if (arena_end != arena_mb && mib <= (~0ULL >> 20)) {
                    host_arena_bytes = static_cast<std::uint64_t>(mib) << 20;
                }
            }
            const std::uint64_t host_ram_reserve_bytes = host_ram_reserve_bytes_from_env();
            std::size_t           budget               = static_cast<std::size_t>(
                host_context_budget_derived_bytes(free_host, host_arena_bytes,
                                                  host_ram_reserve_bytes,
                                                  static_cast<std::uint64_t>(kFloor)));
            constexpr double      kMib     = 1024.0 * 1024.0;
            // e24c03943 host KV pin ceiling: the derived default is capped by the host RAM left
            // after the OS reserve, the Windows commit limit and the WDDM shared-memory budget
            // with 3 GiB headroom. task-33: this is only the pre-arena figure. The unified
            // tier_budget.h plan in construct_model_once() re-solves it after subtracting the
            // pinned QSA window/slot table/host index, the prefill staging arena and the host
            // state replicas, and applies Strata's later_host_bytes rule for the host expert
            // arena by default (fit/spill ceiling). An explicit --host-context-mib never reaches
            // this branch or the later automatic cap.
            HostKvBudgetFacts kv_facts;
            kv_facts.avail_host_ram_bytes = free_host;
            kv_facts.total_phys_ram_bytes = current_total_physical_bytes();
            kv_facts.commit_avail_bytes   = current_commit_available_bytes();
#if defined(_WIN32)
            kv_facts.is_windows = true;
            const WddmSharedSegmentFacts shared = current_wddm_shared_segment_preferred();
            if (shared.measured) {
                kv_facts.wddm_shared_budget_bytes = shared.budget_bytes;
                kv_facts.wddm_shared_usage_bytes  = shared.usage_bytes;
            }
#endif
            const std::uint64_t ceiling = host_kv_budget_ceiling(kv_facts);
            if (ceiling < budget) {
                const std::size_t before = budget;
                budget                   = static_cast<std::size_t>(ceiling);
                std::fprintf(stderr,
                             "[host-context] budget capped: %.0f -> %.0f MiB (host RAM reserve / "
                             "Windows commit / WDDM shared-memory ceiling; --host-context-mib "
                             "overrides)\n",
                             static_cast<double>(before) / kMib,
                             static_cast<double>(budget) / kMib);
                std::fflush(stderr);
            }
            cache.host_capacity_bytes = budget;
            host_context_budget_was_derived = true;
            std::fprintf(stderr,
                         "[host-context] budget: %.0f MiB (derived: min(1/2 of %.0f MiB free "
                         "physical RAM, free - host expert arena %llu MiB - host RAM reserve "
                         "%llu MiB), floor %.0f MiB; pre-arena figure - the tier-plan re-solves it with "
                         "the host arena/QSA claims at construct; --host-context-mib overrides it)\n",
                         static_cast<double>(budget) / kMib,
                         static_cast<double>(free_host) / kMib,
                         static_cast<unsigned long long>(host_arena_bytes >> 20),
                         static_cast<unsigned long long>(host_ram_reserve_bytes >> 20),
                         static_cast<double>(kFloor) / kMib);
            std::fflush(stderr);
        }
    }
    const std::uint64_t total_device_state_slots =
        static_cast<std::uint64_t>(concurrency) + *cache.device_state_slots;
    if (total_device_state_slots > std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("context cache Device state capacity exceeds uint32");
    }
    return options;
}

ModelInstance::ModelInstance(std::unique_ptr<models::text_arch::Model> source,
                             const EngineOptions& options,
                             models::text_arch::execution::PleTableBinding ple)
    : model(std::move(source)), parameters(*model, std::move(ple)),
      frontend(models::text_arch::make_frontend(
          model->resources(), {.chat_template_path       = options.chat_template_path,
                               .grammar_cache_bytes      = options.grammar_cache_bytes,
                               .architecture             = model->config().text.architecture,
                               .vision_enabled           = options.enable_vision,
                               .max_context              = options.max_context,
                               .media_cache_bytes        = options.media_cache_bytes,
                               .media_live_bytes         = options.media_live_bytes,
                               .media_preprocess_threads = options.media_preprocess_threads})),
      capacity(options.max_context) {}

ModelInstance::~ModelInstance() {
    // port (sm_89): detach before any member is destroyed. release() stops and joins the read-ahead
    // worker, so no fill can be running while the arena, its reader or the CUDA context go away.
    // The weak reference in each job is the safety net; this is the ordering that makes the net
    // unnecessary on the normal path.
    if (expert_prefetch_retained) {
        models::text_arch::execution::ExpertPrefetchQueue::instance().release();
        expert_prefetch_retained = false;
    }
    // The captured-graph doorbell workers hold raw ExpertStream/HostExpertResidency pointers.
    // Join them before any member is destroyed; a later Engine restarts them on first graph use.
    models::text_arch::execution::shutdown_cpu_doorbell_graph_workers();
}

std::uint64_t ModelInstance::resize_expert_pool(std::uint64_t target_bytes,
                                                bool allow_graph_release,
                                                bool defer_graph_recapture) {
    if (!expert_cache) { return 0; }
    // A static host-seat plan is sized from the pool geometry: any resize in either direction
    // changes resident_capacity and needs the seat list replanned (this is the geometry the old
    // adaptive_pool_floor_mib refusal protected). The WDDM/vision path (allow_graph_release) and
    // an unpinned dial step use the shared reclaim/repivot helper; a pinned pool still gets the
    // strict refusal below when the caller did not allow releasing the decode graphs.
    static const bool dynamic_static_replan = [] {
        const char* value = std::getenv("NINFER_WDDM_STATIC_REPLAN");
        return value == nullptr || value[0] == '\0' || value[0] != '0';
    }();
    if (dynamic_static_replan && expert_host_residency && expert_host_residency->static_seats() &&
        (allow_graph_release || !expert_pool_pinned)) {
        const auto resized = resize_expert_pool_with_static_replan(
            target_bytes,
            /*recapture_decode_graphs=*/allow_graph_release && !defer_graph_recapture);
        if (resized == 0) {
            // A live host lease is a transient deferral: the engine catches this type and re-parks
            // the target for the next idle cycle (no capacity is noted back, so the dial keeps its
            // in-flight verdict instead of recording a measured refusal).
            if (expert_host_residency->slot_budget().in_flight != 0) {
                throw ExpertPoolLeaseBusy(
                    "expert pool static-seat replan deferred: host tier has in-flight leases");
            }
            // The helper uses 0 ("no resize happened") for the vision caller. The pool resize
            // contract, and the WDDM apply path that notes the returned MiB back into the bus,
            // need a refusal instead: after_mb == 0 would poison expert_pool_mb.
            throw std::runtime_error(
                "expert pool static-seat replan refused (seat rows or graph release unavailable)");
        }
        return resized;
    }
    if (expert_pool_pinned) {
        // A captured graph froze the window offsets; unmapping a window it reads would be a
        // use-after-free. The WDDM governor may release the captured whole-step graphs first (the
        // caller holds the idle contract and has synchronized): after that decode is eager for the
        // rest of this process and the pool is free to resize. Ordinary callers still get the
        // strict refusal.
        if (!allow_graph_release || !program) {
            throw std::invalid_argument(
                "expert pool cannot resize once a decode graph captured its offsets");
        }
        if (!program->release_decode_graphs_for_memory()) {
            throw std::runtime_error(
                "decode graph release failed; refusing expert pool resize (graphs may still "
                "reference the old pool)");
        }
        expert_pool_pinned = false;
    }
    const auto before = expert_cache->capacity_bytes();
    const auto after  = expert_cache->resize(target_bytes);
    // The WDDM governor released the old whole-step graphs before resizing because they baked the
    // old expert-pool offsets. Rebuild them here while the idle contract (execution+queue locks,
    // no outstanding requests) still holds, using the new pool layout. If recapture fails decode
    // remains eager; never leave stale executables around.
    if (allow_graph_release && program) {
        // Precision has no whole-step graphs (use_cuda_graph=false) but its GGML host-leg static
        // seats still bake the pool layout: repivot before the next request too. q4native's
        // recapture path does the same repivot just before prepare_graphs.
        program->repivot_experts_for_pool_resize();
        if (!defer_graph_recapture) {
            if (program->recapture_decode_graphs_for_memory()) {
                expert_pool_pinned = true;
            } else {
                expert_pool_pinned = false;
            }
        }
    }
    if (const char* debug = std::getenv("NINFER_EXPERT_DEBUG"); debug != nullptr && *debug) {
        std::size_t free_bytes = 0, total_bytes = 0;
        (void)cudaMemGetInfo(&free_bytes, &total_bytes);
        std::fprintf(stderr,
                     "[expert-pool] capacity %.1f -> %.1f MiB windows=%llu free=%.1f MiB\n",
                     static_cast<double>(before) / 1048576.0,
                     static_cast<double>(after) / 1048576.0,
                     static_cast<unsigned long long>(expert_cache->windows()),
                     static_cast<double>(free_bytes) / 1048576.0);
    }
    return after;
}

std::uint64_t ModelInstance::resize_expert_pool_with_static_replan(
    std::uint64_t target_bytes, bool recapture_decode_graphs) {
    if (!expert_cache) { return 0; }
    const auto before = expert_cache->capacity_bytes();
    auto* host = expert_host_residency.get();
    if (host == nullptr || !host->static_seats()) {
        if (target_bytes >= before) { return before; }
        return resize_expert_pool(target_bytes, /*allow_graph_release=*/true);
    }
    if (target_bytes == before) {
        // A deferred idle recapture re-enters the resize contract with the current capacity:
        // the static replan already happened when the graphs were released, so only rebuild the
        // partition and recapture the families now. The caller proved there are no live lanes
        // (capture zeroes all active StateImages in its dry run).
        if (recapture_decode_graphs && program && program->decode_graphs_released()) {
            program->repivot_experts_for_pool_resize();
            expert_pool_pinned = program->recapture_decode_graphs_for_memory();
        }
        return before;
    }
    // q4native/Qwen4Exp can own a static host complement sized from the startup pool seats. Any
    // pool resize changes resident_capacity and invalidates that seat plan (the geometry the old
    // adaptive_pool_floor_mib refusal protected). Free the captured graphs, resize the device
    // pool, rebuild the static seat lists from the same profile rows for the new per-bank
    // capacities and let the engine repivot. Used by the vision reclaim and WDDM pressure shrink.
    const std::uint32_t banks = host->static_profile_bank_count();
    const std::uint32_t experts = host->static_profile_expert_count(0);
    if (banks == 0 || experts == 0) { return 0; }
    std::vector<float> rows = adaptive_profile_rows_;
    if (rows.size() != static_cast<std::size_t>(banks) * experts) {
        const auto selection = ninfer::expert_profile_selection();
        if (selection.profile.size() > 4 &&
            selection.profile.compare(selection.profile.size() - 4, 4, ".bin") == 0) {
            if (std::FILE* file = std::fopen(selection.profile.c_str(), "rb")) {
                std::fseek(file, 0, SEEK_END);
                const auto bytes = static_cast<std::size_t>(std::ftell(file));
                std::fseek(file, 0, SEEK_SET);
                std::vector<float> loaded(bytes / sizeof(float));
                // Accept a 120-bank profile for a 123-bank MTP static plan here: the shared
                // extract/extension below adds the missing final draft block. Checking
                // banks*experts before that made every MTP vision reclaim refuse with rows=0.
                if (!loaded.empty() &&
                    std::fread(loaded.data(), sizeof(float), loaded.size(), file) ==
                        loaded.size()) {
                    rows = std::move(loaded);
                }
                std::fclose(file);
            }
        }
    }
    if (rows.size() != static_cast<std::size_t>(banks) * experts &&
        extend_profile_rows_for_mtp(rows, experts, banks)) {
        std::fprintf(stderr,
                     "[vision-reclaim] extended MTP profile rows from %zu to %u banks using "
                     "last complete layer same-role rows\n",
                     rows.size() / experts, banks);
        std::fflush(stderr);
    }
    if (rows.size() != static_cast<std::size_t>(banks) * experts) {
        std::fprintf(stderr,
                     "[vision-reclaim] refused: static seat rows unavailable (%zu vs %u*%u)\n",
                     rows.size(), banks, experts);
        std::fflush(stderr);
        return 0;
    }
    // Never re-seat under a live host lease: disable_static_seats_runtime() would silently
    // return without clearing the old table, and a resized device pool would then leave the
    // seat plan naming the wrong held counts. Refuse before any mutation; the WDDM caller
    // retries at its next idle window (resize_expert_pool turns this 0 into an exception).
    // task-29: an idle resize does not pass through a layer boundary where wait_for_progress()
    // normally queries the upload completion events and releases the per-slab host arena leases.
    // The device is already synchronized by the idle contract; this query-only pass lets landed
    // events drop their own lease tokens (it never clears a live lease wholesale).
    expert_cache->wait_for_progress(nullptr);
    // First give the uploader a brief chance to settle: the idle contract is real but the host
    // tier's own fill leases can trail the request count by a few milliseconds.
    for (int wait = 0; wait < 20 && host->slot_budget().in_flight != 0; ++wait) {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    const auto host_budget = host->slot_budget();
    if (host_budget.in_flight != 0) {
        std::fprintf(stderr,
                     "[vision-reclaim] refused: host static seats have %llu in-flight slot(s); "
                     "retry at the next idle window\n",
                     static_cast<unsigned long long>(host_budget.in_flight));
        std::fflush(stderr);
        return 0;
    }
    bool graphs_were_released = false;
    if (program) {
        if (!program->release_decode_graphs_for_memory()) {
            std::fprintf(stderr,
                         "[vision-reclaim] graph release failed; refusing expert-pool resize "
                         "(graphs may still bind the old pool)\n");
            std::fflush(stderr);
            return 0;
        }
        // use_cuda_graph=false variants (precision/e2) never had whole-step families: release is
        // a no-op and the flag stays false, so do not attempt/report a recapture for them.
        graphs_were_released = program->decode_graphs_released();
        expert_pool_pinned = false;
    }
    const auto after = expert_cache->resize(target_bytes);
    std::vector<std::uint32_t> held_by_bank(banks, 0);
    for (std::uint32_t b = 0; b < banks; ++b) {
        const auto count = host->static_profile_expert_count(b);
        const auto cache_bank =
            b < host_bank_cache_indices_.size() ? host_bank_cache_indices_[b] : b;
        held_by_bank[b] = std::min<std::uint32_t>(count, expert_cache->resident_capacity(cache_bank));
    }
    bool replanned = host->replan_static_seats_from_scores(rows, experts, held_by_bank);
    if (replanned) {
        adaptive_profile_rows_ = std::move(rows);
        for (auto* stream : expert_streams) {
            if (stream != nullptr) stream->refresh_host_static_mode();
        }
        host->set_seat_partition(true);
        for (std::uint32_t b = 0; b < banks; ++b) {
            std::vector<std::int32_t> complement;
            for (const auto expert : host->static_seat_experts(b)) {
                complement.push_back(static_cast<std::int32_t>(expert));
            }
            if (!complement.empty()) host->ensure(ExpertBankId{b}, complement, nullptr);
        }
        // Materialise the replanned device seat set in the cache before any graph recapture: a
        // verify pass that routes to a newly promoted device seat must not hit an upload wait while
        // the stream is capturing (the wait is illegal inside capture). The union of device held
        // and the host static complement covers every expert, so a fully materialised device set
        // leaves the capture with no upload leg at all.
        if (adaptive_profile_rows_.size() ==
            static_cast<std::size_t>(banks) * static_cast<std::size_t>(experts)) {
            for (std::uint32_t b = 0; b < banks; ++b) {
                const auto count = host->static_profile_expert_count(b);
                const auto keep_n = std::min<std::uint32_t>(count, held_by_bank[b]);
                if (keep_n == 0 || keep_n >= count) { continue; }
                std::vector<std::uint32_t> order(count);
                std::iota(order.begin(), order.end(), 0U);
                const float* row =
                    adaptive_profile_rows_.data() + static_cast<std::size_t>(b) * experts;
                std::partial_sort(order.begin(), order.begin() + keep_n, order.end(),
                                  [row](std::uint32_t a, std::uint32_t c) {
                                      return row[a] > row[c];
                                  });
                std::vector<std::uint32_t> ids(order.begin(), order.begin() + keep_n);
                const auto cache_bank =
                    b < host_bank_cache_indices_.size() ? host_bank_cache_indices_[b] : b;
                (void)expert_cache->preset_window(cache_bank, keep_n);
                (void)expert_cache->set_resident_experts(cache_bank, ids, keep_n);
            }
        }
    } else {
        // Never leave the old static tables pointing at a resized pool. The dynamic host-tier
        // fallback is safe (and logged); the next text request will not silently reuse stale
        // host-leg addresses.
        if (host->static_seats()) host->disable_static_seats_runtime();
        for (auto* stream : expert_streams) {
            if (stream != nullptr) stream->refresh_host_static_mode();
        }
    }
    bool graphed = false;
    if (program) {
        program->repivot_experts_for_pool_resize();
        if (recapture_decode_graphs && graphs_were_released && replanned) {
            // The recapture rebuilds the permanent host-leg partition for the replanned seat table
            // before recording (and again after the dry run). Its prepared capture is safe here:
            // the caller holds the idle contract and all live StateImages are quiescent.
            graphed = program->recapture_decode_graphs_for_memory();
        }
    }
    expert_pool_pinned = graphed;
    std::fprintf(stderr,
                 "[vision-reclaim] expert pool %.1f -> %.1f MiB, static_host_seats=%s, "
                 "graphs=%s, target=%.1f MiB\n",
                 static_cast<double>(before) / 1048576.0,
                 static_cast<double>(after) / 1048576.0,
                 replanned ? "replanned" : "dynamic-fallback",
                 !graphs_were_released
                     ? "none (no whole-step families)"
                      : recapture_decode_graphs
                            ? (graphed ? "recaptured"
                                       : (replanned ? "eager (recapture failed)"
                                                    : "eager (static host-leg unavailable)"))
                            : "eager (recapture deferred to idle)",
                 static_cast<double>(target_bytes) / 1048576.0);
    std::fflush(stderr);
    return after;
}

std::uint64_t ModelInstance::reclaim_expert_pool_for_vision(std::uint64_t target_bytes) {
    return resize_expert_pool_with_static_replan(target_bytes);
}

bool ModelInstance::apply_adaptive_hot_set_from_counts(const std::string& bucket,
                                                       std::uint64_t now_ms) {
    if (!expert_host_residency) return false;
    const auto selection = ninfer::expert_profile_selection();
    if (!selection.adaptive ||
        (selection.variant != "q4native" && selection.variant != "precision")) {
        return false;
    }
    auto& host = *expert_host_residency;
    const std::uint32_t banks = host.static_profile_bank_count();
    if (banks == 0) return false;
    const std::uint32_t experts = host.static_profile_expert_count(0);
    if (experts == 0 || experts > 512) return false;
    // A WDDM pool shrink can leave the static seat count inconsistent with the family geometry;
    // precision then runs the dynamic host-leg fallback. Do not attempt a hot-set re-seat until
    // the geometry matches again (restart / explicit layout).
    if (expert_cache != nullptr) {
        for (std::uint32_t b = 0; b < banks; ++b) {
            if (expert_cache->resident_capacity(b) != host.static_profile_held_count(b)) {
                return false;
            }
        }
    }
    auto snapshot = ninfer::expert_route_adaptive_snapshot();
    std::uint32_t layers = 0;
    for (std::uint32_t layer = 0; layer < snapshot.layers; ++layer) {
        for (std::uint32_t expert = 0; expert < experts; ++expert) {
            if (snapshot.counts[static_cast<std::size_t>(layer) * snapshot.experts + expert] != 0) {
                layers = layer + 1;
                break;
            }
        }
    }
    if (layers == 0) return false;
    std::uint64_t total = 0;
    for (std::uint32_t layer = 0; layer < layers; ++layer) {
        for (std::uint32_t expert = 0; expert < experts; ++expert) {
            total += snapshot.counts[static_cast<std::size_t>(layer) * snapshot.experts + expert];
        }
    }
    const auto env_u64 = [](const char* name, std::uint64_t fallback) {
        const char* text = std::getenv(name);
        if (text == nullptr || *text == '\0') return fallback;
        return static_cast<std::uint64_t>(std::strtoull(text, nullptr, 10));
    };
    const std::uint64_t min_samples = env_u64("NINFER_EXPERT_PROFILE_ADAPTIVE_MIN_SAMPLES",
                                              std::uint64_t{131072});
    const std::uint64_t min_per_layer = env_u64("NINFER_EXPERT_PROFILE_ADAPTIVE_MIN_PER_LAYER",
                                                std::uint64_t{2048});
    if (total < min_samples || total < min_per_layer * layers) return false;
    // Round 18 GPU A/B: the startup seat plan is seeded from the warmup/prefill heat, so a 60s
    // cooldown delayed the first decode-adapted round for almost every interactive pause. 3s lets
    // the next idle transition re-seat to the decode routes without waiting a minute (release k5
    // chat 126.6/131.5/119.4 -> 150.3/148.2/126.9 tok/s, same accept counts; MTP k3 188.5,
    // DFlash2 k12 143.8/149.7); explicit NINFER_EXPERT_PROFILE_ADAPTIVE_COOLDOWN_MS still wins.
    // A captured whole-step decode graph bakes the expert seat tables, so every seat transition
    // releases and recaptures the family; keep those configurations on the 60s cadence.
    const std::uint64_t default_cooldown_ms =
        (program != nullptr && program->has_captured_decode_graphs()) ? 60000 : 3000;
    const std::uint64_t cooldown_ms =
        env_u64("NINFER_EXPERT_PROFILE_ADAPTIVE_COOLDOWN_MS", default_cooldown_ms);
    if (selection.last_switch_ms != 0 && now_ms >= selection.last_switch_ms &&
        now_ms - selection.last_switch_ms < cooldown_ms) {
        return false;
    }
    std::vector<float> next(static_cast<std::size_t>(banks) * experts, 0.0F);
    const std::uint32_t replica = banks % layers == 0 ? banks / layers : 1U;
    for (std::uint32_t b = 0; b < banks; ++b) {
        const std::uint32_t layer = replica ? b / replica : b % layers;
        if (layer >= layers) continue;
        for (std::uint32_t expert = 0; expert < experts; ++expert) {
            next[static_cast<std::size_t>(b) * experts + expert] = static_cast<float>(
                snapshot.counts[static_cast<std::size_t>(layer) * snapshot.experts + expert]);
        }
    }
    std::vector<float> current = adaptive_profile_rows_;
    if (current.size() != next.size() && !selection.profile.empty()) {
        std::FILE* file = std::fopen(selection.profile.c_str(), "rb");
        if (file != nullptr) {
            std::fseek(file, 0, SEEK_END);
            const auto bytes = static_cast<std::size_t>(std::ftell(file));
            std::fseek(file, 0, SEEK_SET);
            const std::size_t floats = bytes / sizeof(float);
            current.resize(floats);
            if (floats != 0 &&
                std::fread(current.data(), sizeof(float), floats, file) != floats) {
                current.clear();
            }
            std::fclose(file);
        }
    }
    double overlap = 0.0;
    double old_coverage = 0.0;
    double new_coverage = 0.0;
    if (current.size() == next.size()) {
        double sum = 0.0;
        std::uint64_t old_hits = 0, new_hits = 0, covered_total = 0;
        std::uint32_t counted = 0;
        std::vector<std::uint32_t> order;
        for (std::uint32_t b = 0; b < banks; ++b) {
            const std::uint32_t held = host.static_profile_held_count(b);
            if (held == 0 || held > experts) continue;
            order.resize(experts);
            std::iota(order.begin(), order.end(), 0U);
            const float* old_row = current.data() + static_cast<std::size_t>(b) * experts;
            std::partial_sort(order.begin(), order.begin() + held, order.end(),
                              [old_row](std::uint32_t a, std::uint32_t c) {
                                  return old_row[a] > old_row[c];
                              });
            std::vector<std::uint8_t> old_top(experts, 0);
            for (std::uint32_t i = 0; i < held; ++i) old_top[order[i]] = 1;
            const float* new_row = next.data() + static_cast<std::size_t>(b) * experts;
            std::partial_sort(order.begin(), order.begin() + held, order.end(),
                              [new_row](std::uint32_t a, std::uint32_t c) {
                                  return new_row[a] > new_row[c];
                              });
            std::uint32_t hit = 0;
            for (std::uint32_t i = 0; i < held; ++i) hit += old_top[order[i]];
            std::uint64_t bank_total = 0;
            for (std::uint32_t e = 0; e < experts; ++e) {
                const auto count = static_cast<std::uint64_t>(new_row[e]);
                bank_total += count;
                if (old_top[e] != 0) old_hits += count;
                if (e < order.size() && [&] {
                        for (std::uint32_t i = 0; i < held; ++i) {
                            if (order[i] == e) return true;
                        }
                        return false;
                    }()) {
                    new_hits += count;
                }
            }
            covered_total += bank_total;
            sum += static_cast<double>(hit) / static_cast<double>(held);
            ++counted;
        }
        if (counted != 0) overlap = sum / static_cast<double>(counted);
        if (covered_total != 0) {
            old_coverage = static_cast<double>(old_hits) / static_cast<double>(covered_total);
            new_coverage = static_cast<double>(new_hits) / static_cast<double>(covered_total);
        }
    }
    const char* hysteresis_text = std::getenv("NINFER_EXPERT_PROFILE_ADAPTIVE_HYSTERESIS");
    const double hysteresis =
        hysteresis_text != nullptr && *hysteresis_text != '\0' ? std::atof(hysteresis_text)
                                                                : 0.90;
    const char* gain_text = std::getenv("NINFER_EXPERT_PROFILE_ADAPTIVE_GAIN");
    const double required_gain =
        gain_text != nullptr && *gain_text != '\0' ? std::atof(gain_text) : 0.005;
    const double coverage_gain = new_coverage - old_coverage;
    if (current.size() == next.size() && overlap >= hysteresis &&
        coverage_gain < required_gain) {
        ninfer::expert_route_adaptive_reset();
        return false;
    }
    if (!host.plan_static_seat_lists_from_scores(next, experts)) {
        ninfer::expert_route_adaptive_reset();
        return false;
    }
    // Install the new permanent pages before the pivot: pivot_install accepts only seats whose
    // arena snapshot already names the planned expert. Fill only the new host complement (the
    // profile generally keeps most of the previous set); this happens once at an idle boundary.
    host.set_seat_partition(true);
    for (std::uint32_t b = 0; b < banks; ++b) {
        std::vector<std::int32_t> complement;
        for (const auto expert : host.static_seat_experts(b)) {
            complement.push_back(static_cast<std::int32_t>(expert));
        }
        if (!complement.empty()) {
            host.ensure(ExpertBankId{b}, complement, nullptr);
        }
    }
    adaptive_profile_rows_ = std::move(next);
    ninfer::expert_route_adaptive_reset();
    ninfer::note_expert_profile_runtime_seat("adaptive://route-counts", total, now_ms, bucket);
    std::fprintf(stderr,
                 "[hot-set] adaptive re-seat from %llu route samples: bucket=%s layers=%u "
                 "banks=%u overlap=%.3f coverage=%.4f->%.4f (gain %.4f)\n",
                 static_cast<unsigned long long>(total), bucket.c_str(), layers, banks, overlap,
                 old_coverage, new_coverage, coverage_gain);
    std::fflush(stderr);
    return true;
}

bool ModelInstance::apply_expert_profile_runtime_request(
    const ninfer::ExpertProfileRuntimeRequest& request, const std::string& bucket,
    std::uint64_t now_ms) {
    if (!expert_host_residency || !expert_cache) return false;
    auto& host = *expert_host_residency;
    const auto selection = ninfer::expert_profile_selection();
    const std::string summary = ninfer::expert_profile_request_summary(request);
    auto next = selection;
    next.pending = false;
    next.pending_action.clear();
    next.applied = summary;
    const bool hot_variant =
        next.variant == "q4native" || next.variant == "precision" || next.variant == "e2" ||
        next.variant == "qwen4exp-iq3" || next.variant == "qwen4exp-e2" ||
        next.variant == "qwen4exp-native";
    if (!hot_variant) {
        next.reason = "runtime hot-set request ignored: variant has no adaptive hot-set";
        ninfer::mutate_expert_profile_state([&](auto& s) { s = next; });
        return false;
    }
    const std::uint32_t banks = host.static_profile_bank_count();
    const std::uint32_t experts = host.static_profile_expert_count(0);
    auto held_by_bank = [&]() {
        std::vector<std::uint32_t> held(banks, 0);
        for (std::uint32_t b = 0; b < banks; ++b) {
            const auto cache_bank =
                b < host_bank_cache_indices_.size() ? host_bank_cache_indices_[b] : b;
            held[b] = std::min<std::uint32_t>(
                host.static_profile_expert_count(b), expert_cache->resident_capacity(cache_bank));
        }
        return held;
    };
    auto refresh_streams = [&] {
        for (auto* stream : expert_streams) {
            if (stream != nullptr) stream->refresh_host_static_mode();
        }
    };
    auto preload_complement = [&] {
        host.set_seat_partition(true);
        for (std::uint32_t b = 0; b < banks; ++b) {
            std::vector<std::int32_t> complement;
            for (const auto expert : host.static_seat_experts(b)) {
                complement.push_back(static_cast<std::int32_t>(expert));
            }
            if (!complement.empty()) host.ensure(ExpertBankId{b}, complement, nullptr);
        }
    };
    const bool static_seat_variant =
        selection.variant == "q4native" || selection.variant == "precision" ||
        selection.variant == "qwen4exp-iq3";
    // IQ3 static seats may be unavailable at this runtime geometry (prefill-host-full reservoir
    // cannot match startup-static): keep learning by using the dynamic-resident adapter instead
    // of refusing the transition. q4native/precision retain the strict static refusal path.
    const bool iq3_dynamic_fallback =
        selection.variant == "qwen4exp-iq3" && !host.static_seats() &&
        !host.runtime_static_seats_supported();
    const bool use_static_seats = static_seat_variant && !iq3_dynamic_fallback;
    // Dynamic-resident adapter for e2 and Flash-Next: no permanent host seats. The device pool
    // keeps the learned top-held set per bank; the remaining experts stay dynamic/host-streamed.
    auto apply_dynamic_resident = [&](const std::vector<float>& rows,
                                      const std::vector<std::uint32_t>& held) {
        bool any = false;
        std::vector<std::uint32_t> order;
        for (std::uint32_t b = 0; b < banks; ++b) {
            const auto count = host.static_profile_expert_count(b);
            const auto keep = std::min<std::uint32_t>(held[b], count);
            if (keep == 0 || keep >= count) continue;
            const auto cache_bank =
                b < host_bank_cache_indices_.size() ? host_bank_cache_indices_[b] : b;
            order.resize(count);
            std::iota(order.begin(), order.end(), 0U);
            const float* row = rows.data() + static_cast<std::size_t>(b) * experts;
            std::partial_sort(order.begin(), order.begin() + keep, order.end(),
                              [row](std::uint32_t a, std::uint32_t c) {
                                  return row[a] > row[c];
                              });
            std::vector<std::uint32_t> ids(order.begin(), order.begin() + keep);
            (void)expert_cache->preset_window(cache_bank, keep);
            (void)expert_cache->set_resident_experts(cache_bank, ids, keep);
            any = true;
        }
        return any;
    };
    bool layout_changed = false;
    bool bump_switch = false;
    // 1) adaptive on/off
    if (request.adaptive_set) {
        next.adaptive = request.adaptive;
        ninfer::expert_route_adaptive_enable(next.adaptive);
        if (!next.adaptive) {
            next.reason = "runtime adaptive off: placement held, automatic loop paused";
        } else if (next.profile.empty()) {
            next.phase = "bootstrap";
            next.policy = next.policy == "off-runtime" ? "dynamic" : next.policy;
            next.reason = "runtime adaptive on: automatic loop resumed";
        } else {
            next.phase = "profiled";
            next.reason = "runtime adaptive on: monitoring/rebuild resumed";
        }
    }
    // 2) policy auto/off
    if (request.policy_set) {
        if (request.policy == "off") {
            next.adaptive = false;
            next.policy = "off-runtime";
            next.phase = "fixed";
            next.reason = "runtime policy=off: current placement fixed, automatic selection stopped";
            ninfer::expert_route_adaptive_enable(false);
        } else {
            next.adaptive = true;
            const bool dynamic_fallback = next.profile.empty() ||
                                          next.profile.rfind("dynamic://", 0) == 0;
            if (dynamic_fallback) {
                next.profile.clear();
                next.policy = "dynamic";
                next.phase = "bootstrap";
                next.fallback = false;
            } else {
                next.policy = next.policy == "fixed-runtime" ? "fixed-runtime" : "auto-seed";
                next.phase = "profiled";
            }
            next.reason = "runtime policy=auto: controller-managed selection";
            ninfer::expert_route_adaptive_enable(true);
        }
    }
    // 3) explicit profile from the discovered model list ("" clears back to auto/dynamic)
    if (request.profile_set) {
        if (request.profile.empty()) {
            if (host.static_seats()) {
                host.disable_static_seats_runtime();
                layout_changed = true;
            }
            refresh_streams();
            adaptive_profile_rows_.clear();
            ninfer::expert_route_adaptive_reset();
            next.profile.clear();
            next.policy = "dynamic";
            next.phase = "bootstrap";
            next.fallback = false;
            next.adaptive = true;
            next.reason = "runtime profile cleared: dynamic bootstrap";
            ninfer::expert_route_adaptive_enable(true);
        } else {
            std::string resolved;
            for (const auto& name : selection.available_profiles) {
                if (name == request.profile ||
                    std::filesystem::path(name).filename().string() ==
                        std::filesystem::path(request.profile).filename().string()) {
                    resolved = (std::filesystem::path(selection.profile_base_dir) / name).string();
                    break;
                }
            }
            std::vector<float> rows;
            if (!resolved.empty()) {
                if (std::FILE* file = std::fopen(resolved.c_str(), "rb")) {
                    std::fseek(file, 0, SEEK_END);
                    const auto bytes = static_cast<std::size_t>(std::ftell(file));
                    std::fseek(file, 0, SEEK_SET);
                    rows.resize(bytes / sizeof(float));
                    if (rows.empty() ||
                        std::fread(rows.data(), sizeof(float), rows.size(), file) != rows.size()) {
                        rows.clear();
                    }
                    std::fclose(file);
                }
            }
            bool installed = false;
            if (rows.size() == static_cast<std::size_t>(banks) * experts) {
                const auto held = held_by_bank();
                if (static_seat_variant) {
                    installed = host.static_seats()
                                    ? host.replan_static_seats_from_scores(rows, experts, held)
                                    : host.enable_static_seats_from_scores(rows, experts, held);
                } else {
                    installed = apply_dynamic_resident(rows, held);
                }
                if (installed) {
                    if (static_seat_variant) {
                        refresh_streams();
                        preload_complement();
                    }
                    adaptive_profile_rows_ = rows;
                    ninfer::expert_route_adaptive_reset();
                    next.profile = resolved;
                    next.policy = "fixed-runtime";
                    next.phase = "profiled";
                    next.fallback = false;
                    next.adaptive = true;
                    next.reason = "runtime explicit profile applied: " + request.profile;
                    ninfer::expert_route_adaptive_enable(true);
                    layout_changed = true;
                    bump_switch = true;
                }
            }
            if (!installed) {
                if (host.static_seats()) host.disable_static_seats_runtime();
                refresh_streams();
                adaptive_profile_rows_.clear();
                ninfer::expert_route_adaptive_reset();
                next.profile = "dynamic://fallback";
                next.policy = "dynamic";
                next.phase = "fallback_dynamic";
                next.reason = "runtime explicit profile rejected (not found or seat geometry); dynamic fallback";
                layout_changed = true;
                bump_switch = true;
            }
        }
    }
    // 4) actions: fallback dynamic, or force relearn/reprofile
    if (request.action_set) {
        if (request.action == "fallback") {
            if (host.static_seats()) {
                host.disable_static_seats_runtime();
                layout_changed = true;
            }
            refresh_streams();
            adaptive_profile_rows_.clear();
            ninfer::expert_route_adaptive_reset();
            next.profile = "dynamic://fallback";
            next.policy = "dynamic";
            next.phase = "fallback_dynamic";
            next.reason = "runtime action=fallback: dynamic placement";
            bump_switch = true;
        } else if (request.action == "relearn" || request.action == "reprofile") {
            ninfer::expert_route_adaptive_reset();
            next.phase = "learning";
            next.adaptive = true;
            ninfer::expert_route_adaptive_enable(true);
            if (next.policy == "off-runtime" || next.policy.empty()) next.policy = "dynamic";
            next.reason = "runtime action=" + request.action +
                          ": route counts reset; learning for a new profile";
        }
    }
    if (layout_changed) ++next.generation;
    if (bump_switch) ++next.switches;
    next.last_switch_ms = now_ms;
    ninfer::mutate_expert_profile_state([&](auto& s) { s = next; });
    std::fprintf(stderr, "[hot-set] runtime request applied: %s (phase=%s profile=%s)\n",
                 summary.c_str(), next.phase.c_str(), next.profile.c_str());
    std::fflush(stderr);
    return layout_changed;
}

bool ModelInstance::apply_adaptive_hot_set_state_machine(const std::string& bucket,
                                                          std::uint64_t now_ms,
                                                          int active_lanes_hint,
                                                          int running_peak_hint,
                                                          bool lanes_from_dynamic_state) {
    const auto runtime_request = ninfer::take_expert_profile_runtime_request();
    if (runtime_request.sequence != 0) {
        return apply_expert_profile_runtime_request(runtime_request, bucket, now_ms);
    }
    if (!expert_host_residency || !expert_cache) return false;
    const auto selection = ninfer::expert_profile_selection();
    const bool hot_set_variant =
        selection.variant == "q4native" || selection.variant == "precision" ||
        selection.variant == "e2" || selection.variant == "qwen4exp-iq3" ||
        selection.variant == "qwen4exp-e2" || selection.variant == "qwen4exp-native";
    if (!selection.adaptive || !hot_set_variant) {
        return false;
    }
    if (selection.phase == "fixed" || selection.phase == "off" ||
        selection.phase == "not-applicable") {
        return false; // explicit POLICY=off / adaptive opt-out is an override
    }
    // Strata R1/R2: the heat policy is the adaptive path's ranking/admission rule. A fixed profile
    // file is a seed for this same controller path (the loader marks named fixed profiles as
    // profiled when the heat policy is auto); NINFER_HEAT_POLICY=0 restores the legacy rule.
    const auto heat_cfg = ninfer::heat_policy::config_from_env();
    const bool heat_path = selection.adaptive && heat_cfg.enabled;
    if (heat_path) {
        ninfer::mutate_strata_heat_observation([&](auto& obs) {
            obs.state_lanes = static_cast<std::uint32_t>(std::max(0, active_lanes_hint));
            obs.running_peak = static_cast<std::uint32_t>(std::max(0, running_peak_hint));
            obs.prefetch_lanes = ninfer::current_dynamic_state_lanes();
            obs.lanes_source = lanes_from_dynamic_state ? "state-image"
                                                        : "running-peak-fallback";
        });
    }
    auto& host = *expert_host_residency;
    const std::uint32_t banks = host.static_profile_bank_count();
    if (banks == 0) return false;
    const std::uint32_t experts = host.static_profile_expert_count(0);
    if (experts == 0 || experts > 512) return false;
    std::vector<std::uint32_t> held_by_bank(banks, 0);
    for (std::uint32_t b = 0; b < banks; ++b) {
        const auto count = host.static_profile_expert_count(b);
        const auto cache_bank =
            b < host_bank_cache_indices_.size() ? host_bank_cache_indices_[b] : b;
        held_by_bank[b] =
            std::min<std::uint32_t>(count, expert_cache->resident_capacity(cache_bank));
    }
    // Seat-policy selection is performed after the candidate coverage is known below. Inputs
    // are runtime capabilities/cost measurements only (no variant or bucket names).
    // WDDM shrink can change per-bank resident capacities while a profile is active. Reconcile
    // the host seat geometry before any sampling threshold/cooldown gate: otherwise every
    // decode pivot sees the old complement count and refuses on every request (precision dynamic
    // bootstrap, docs 255).
    if (selection.phase == "profiled" && host.static_seats() &&
        adaptive_profile_rows_.size() != static_cast<std::size_t>(banks) * experts &&
        selection.profile.size() > 4 &&
        selection.profile.compare(selection.profile.size() - 4, 4, ".bin") == 0) {
        // Seeded startup profile: materialize its scores so geometry reconciliation and later
        // monitor/rebuild use the same adaptive state as a learned profile.
        if (std::FILE* file = std::fopen(selection.profile.c_str(), "rb")) {
            std::fseek(file, 0, SEEK_END);
            const auto bytes = static_cast<std::size_t>(std::ftell(file));
            std::fseek(file, 0, SEEK_SET);
            std::vector<float> rows(bytes / sizeof(float));
            if (!rows.empty() &&
                std::fread(rows.data(), sizeof(float), rows.size(), file) == rows.size()) {
                adaptive_profile_rows_ = std::move(rows);
            }
            std::fclose(file);
        }
    }
    // Generic seat policy (debug/test only; default remains legacy static unless the old
    // explicit test env is set). All inputs below are runtime capabilities/measurements: no
    // variant or bucket strings participate in the decision.
    const bool static_installed = host.static_seats();
    const bool static_available = static_installed || host.runtime_static_seats_supported();
    const bool static_feasible = host.static_host_leg_feasible();
    // With no policy env, preserve the previous safe default outcome exactly; the new
    // capability/cost choice is reachable only through NINFER_ADAPTIVE_SEAT_POLICY (debug/test).
    const bool legacy_static_seat_variant =
        selection.variant == "q4native" || selection.variant == "precision" ||
        selection.variant == "qwen4exp-iq3";
    const bool legacy_iq3_dynamic_fallback =
        selection.variant == "qwen4exp-iq3" && !host.static_seats() &&
        !host.runtime_static_seats_supported();
    const bool legacy_static_default = legacy_static_seat_variant && !legacy_iq3_dynamic_fallback;
    std::uint64_t held_total = 0;
    for (const auto held : held_by_bank) held_total += held;
    bool dynamic_supported =
        banks > 0 && experts > 0 && expert_cache != nullptr &&
        static_cast<std::uint32_t>(expert_cache->bank_count()) >= banks && held_total > 0 &&
        host.slot_bytes() > 0;
    const std::uint64_t slot_bytes = host.slot_bytes();
    std::uint64_t complement_experts = 0, pool_experts = 0;
    for (std::uint32_t b = 0; b < banks; ++b) {
        const auto count = host.static_profile_expert_count(b);
        const auto held = std::min<std::uint32_t>(held_by_bank[b], count);
        complement_experts += count - held;
        pool_experts += held;
    }
    // Calibrated from task43 IQ3 4k runs: ~40.2GB preload/4.25s and ~11.3GB pivot upload/2.55s.
    constexpr double kPreloadBytesPerMs = 10000000.0; // ~10 GB/s
    constexpr double kPivotBytesPerMs = 4000000.0;   // ~4 GB/s
    const double complement_bytes = static_cast<double>(complement_experts) * slot_bytes;
    const double pool_bytes = static_cast<double>(pool_experts) * slot_bytes;
    const double preload_estimate_ms = slot_bytes ? complement_bytes / kPreloadBytesPerMs : 0.0;
    const double pivot_estimate_ms = slot_bytes ? pool_bytes / kPivotBytesPerMs : 0.0;
    const double full_conversion_estimate_ms = preload_estimate_ms + pivot_estimate_ms;
    std::uint64_t incremental_delta_seats = 0;
    const bool incremental_delta_known =
        static_installed && adaptive_profile_rows_.size() ==
                               static_cast<std::size_t>(banks) * experts;
    if (incremental_delta_known && slot_bytes) {
        for (std::uint32_t b = 0; b < banks; ++b) {
            const auto count = host.static_profile_expert_count(b);
            const auto held = std::min<std::uint32_t>(held_by_bank[b], count);
            const auto seats = count - held;
            std::vector<std::uint32_t> order(count);
            std::iota(order.begin(), order.end(), 0U);
            const float* row = adaptive_profile_rows_.data() +
                                static_cast<std::size_t>(b) * experts;
            std::partial_sort(order.begin(), order.begin() + seats, order.end(),
                              [row](std::uint32_t a, std::uint32_t c) {
                                  return row[a] > row[c];
                              });
            std::vector<std::uint8_t> wanted(experts, 0);
            for (std::uint32_t i = 0; i < seats; ++i) {
                if (order[i] < experts) wanted[order[i]] = 1;
            }
            const auto current = host.static_seat_experts(b);
            for (const auto expert : current) {
                if (expert >= experts || wanted[expert] == 0) ++incremental_delta_seats;
            }
        }
    }
    const double incremental_bytes = static_cast<double>(incremental_delta_seats) * slot_bytes;
    const double incremental_estimate_ms =
        slot_bytes ? incremental_bytes / kPreloadBytesPerMs + incremental_bytes / kPivotBytesPerMs : 0.0;
    const double dynamic_estimate_ms = static_cast<double>(banks) * 0.01; // task43 ~1.4ms/144 banks
    const double coverage_gain = selection.coverage - selection.baseline_coverage;
    const bool static_benefit_known = false; // no runtime static-vs-dynamic benefit measurement yet
    const double memory_free_mb =
        static_cast<double>(current_free_host_bytes()) / (1024.0 * 1024.0);
    bool policy_choice_dynamic = false;
    bool policy_model_choice_dynamic = false;
    std::string policy_reason = "default-static";
    bool policy_active = false;
    const char* policy_env = std::getenv("NINFER_ADAPTIVE_SEAT_POLICY");
    const bool policy_env_set = policy_env != nullptr && *policy_env != '\0';
    const char* legacy_dynamic_env = std::getenv("NINFER_Q4X_IQ3_DYNAMIC_LEARN");
    const bool legacy_env_set =
        legacy_dynamic_env != nullptr && *legacy_dynamic_env != '\0';
    const bool legacy_dynamic_force =
        legacy_env_set && std::strcmp(legacy_dynamic_env, "0") != 0;
    // Task49: unset/empty NINFER_ADAPTIVE_SEAT_POLICY = generic auto default (runtime cost
    // policy). Explicit static/dynamic remain override/opt-out/debug; legacy IQ3 env is kept as
    // a compatibility explicit override (0=static, nonzero=dynamic). Invalid values fall back
    // to static below.
    std::string policy_mode = policy_env_set ? std::string(policy_env) : std::string("auto");
    if (!policy_env_set && legacy_env_set) {
        policy_mode = std::strcmp(legacy_dynamic_env, "0") == 0 ? "static" : "dynamic";
    }
    // Do not apply a seat-policy decision before any prompt/route evidence exists. Seeded
    // profiles (e.g. precision) have static seats installed at startup and warmup calls the
    // state machine with zero route samples; flipping them to dynamic there loses the seeded
    // static host-leg for the whole lifecycle. Gate on runtime route evidence (>0), not on a
    // model name or context bucket. Legacy default is unaffected when gated.
    const bool policy_ready = selection.route_samples > 0;
    if (!policy_mode.empty() && !policy_ready) {
        std::fprintf(stderr,
                     "[adaptive-seat-policy] mode=%s deferred=pre_prompt samples=0 "
                     "static_installed=%d static_available=%d\n",
                     policy_mode.c_str(), static_installed ? 1 : 0, static_available ? 1 : 0);
        std::fflush(stderr);
    }
    if (!policy_mode.empty() && policy_ready) {
        policy_active = true;
        if (policy_mode == "static") {
            policy_reason = "env:static";
        } else if (policy_mode == "dynamic") {
            if (dynamic_supported) {
                policy_choice_dynamic = true;
                policy_model_choice_dynamic = true;
                policy_reason = "env:dynamic";
            } else {
                policy_reason = "env:dynamic_unavailable_static_fallback";
            }
        } else if (policy_mode == "auto" || policy_mode == "cost" || policy_mode == "log") {
            bool auto_choice = false;
            std::string auto_reason;
            if (!dynamic_supported) {
                auto_reason = "dynamic_unsupported";
            } else if (!static_installed) {
                auto_choice = true;
                auto_reason = "no_static_seats_full_conversion_unproven_benefit";
            } else if (!static_benefit_known) {
                // Existing static seats are already installed. With no measured static-vs-dynamic
                // benefit, switching away is not justified by a tiny transition-cost comparison
                // (precision task46 dynamic regressed 139s vs 7.4s). Conservative keep static.
                auto_reason = "existing_static_benefit_unknown_keep_static";
            } else if (!incremental_delta_known) {
                auto_reason = "existing_static_delta_unknown_keep_static";
            } else if (incremental_delta_seats == 0) {
                auto_reason = "static_seats_unchanged";
            } else if (incremental_estimate_ms <= dynamic_estimate_ms * 1.25) {
                auto_reason = "existing_static_incremental_within_1.25x_dynamic";
            } else {
                auto_choice = true;
                auto_reason = "existing_static_incremental_above_1.25x_dynamic";
            }
            // cost/log are observation-only arms: keep the legacy outcome, but log the would-be
            // choice. auto is the only test arm that applies the cost-model choice.
            policy_model_choice_dynamic = auto_choice;
            policy_choice_dynamic = (policy_mode == "auto") ? auto_choice : false;
            policy_reason = policy_mode == "auto" ? auto_reason : ("log_only:" + auto_reason);
        } else {
            policy_reason = "env:unknown_policy_static_fallback";
        }
    } else if (legacy_dynamic_force && policy_ready) {
        policy_active = true;
        policy_choice_dynamic = true;
        policy_model_choice_dynamic = true;
        policy_reason = "legacy-env_force_dynamic";
    }
    const bool policy_effective_dynamic =
        policy_active ? (!static_available || policy_choice_dynamic) : !legacy_static_default;
    if (policy_active) {
        // task-77: this state machine runs on every idle scheduling pass; the decision is almost
        // always unchanged (mode=auto choice=static applied=static
        // reason=existing_static_benefit_unknown_keep_static ...) and used to fill the console
        // log (~80 MB / 139k lines in the live scene). Keep the first line and every
        // decision/reason/seat-geometry change for grep; an optional bounded refresh can be
        // enabled with NINFER_ADAPTIVE_SEAT_POLICY_LOG_PERIOD_MS (default 0 = change-only).
        // This is a logging throttle only: policy_active/choice/application are unchanged.
        struct AdaptiveSeatPolicyLogState {
            bool valid = false;
            std::string mode;
            std::string choice;
            std::string applied;
            std::string reason;
            bool static_installed = false;
            bool static_available = false;
            bool static_feasible = false;
            bool dynamic_supported = false;
            bool delta_known = false;
            bool benefit_known = false;
            std::uint64_t slot_bytes = 0;
            std::uint64_t complement_experts = 0;
            std::uint64_t delta_seats = 0;
            std::uint64_t last_log_ms = 0;
        };
        static thread_local AdaptiveSeatPolicyLogState last_seat_policy_log;
        static const std::uint64_t seat_policy_log_period_ms = [] {
            const char* value = std::getenv("NINFER_ADAPTIVE_SEAT_POLICY_LOG_PERIOD_MS");
            if (value == nullptr || *value == '\0') return std::uint64_t{0};
            char* end = nullptr;
            const unsigned long long parsed = std::strtoull(value, &end, 10);
            return (end != value && *end == '\0') ? static_cast<std::uint64_t>(parsed)
                                                  : std::uint64_t{0};
        }();
        const char* policy_mode_text = policy_mode.empty() ? "legacy" : policy_mode.c_str();
        const char* policy_choice_text = policy_model_choice_dynamic ? "dynamic" : "static";
        const char* policy_applied_text = policy_effective_dynamic ? "dynamic" : "static";
        const bool seat_policy_changed =
            !last_seat_policy_log.valid || last_seat_policy_log.mode != policy_mode_text ||
            last_seat_policy_log.choice != policy_choice_text ||
            last_seat_policy_log.applied != policy_applied_text ||
            last_seat_policy_log.reason != policy_reason ||
            last_seat_policy_log.static_installed != static_installed ||
            last_seat_policy_log.static_available != static_available ||
            last_seat_policy_log.static_feasible != static_feasible ||
            last_seat_policy_log.dynamic_supported != dynamic_supported ||
            last_seat_policy_log.delta_known != incremental_delta_known ||
            last_seat_policy_log.benefit_known != static_benefit_known ||
            last_seat_policy_log.slot_bytes != static_cast<std::uint64_t>(slot_bytes) ||
            last_seat_policy_log.complement_experts !=
                static_cast<std::uint64_t>(complement_experts) ||
            last_seat_policy_log.delta_seats !=
                static_cast<std::uint64_t>(incremental_delta_seats);
        const bool seat_policy_refresh =
            last_seat_policy_log.valid && seat_policy_log_period_ms != 0 &&
            now_ms >= last_seat_policy_log.last_log_ms &&
            now_ms - last_seat_policy_log.last_log_ms >= seat_policy_log_period_ms;
        if (seat_policy_changed || seat_policy_refresh) {
            std::fprintf(stderr,
                         "[adaptive-seat-policy] mode=%s choice=%s applied=%s reason=%s "
                         "static_installed=%d static_available=%d static_feasible=%d "
                         "dynamic_supported=%d slot_bytes=%llu complement_experts=%llu "
                         "complement_bytes=%.0f preload_ms=%.1f pivot_ms=%.1f "
                         "full_conversion_ms=%.1f delta_known=%d delta_seats=%llu "
                         "delta_bytes=%.0f incremental_ms=%.1f dynamic_ms=%.1f "
                         "static_benefit=%s static_benefit_ms=unknown memory_free_mb=%.1f "
                         "coverage=%.4f baseline_coverage=%.4f coverage_gain=%.4f "
                         "confidence=%.4f samples=%llu\n",
                         policy_mode_text, policy_choice_text, policy_applied_text,
                         policy_reason.c_str(), static_installed ? 1 : 0,
                         static_available ? 1 : 0, static_feasible ? 1 : 0,
                         dynamic_supported ? 1 : 0,
                         static_cast<unsigned long long>(slot_bytes),
                         static_cast<unsigned long long>(complement_experts), complement_bytes,
                         preload_estimate_ms, pivot_estimate_ms, full_conversion_estimate_ms,
                         incremental_delta_known ? 1 : 0,
                         static_cast<unsigned long long>(incremental_delta_seats),
                         incremental_bytes, incremental_estimate_ms, dynamic_estimate_ms,
                         static_benefit_known ? "known" : "unknown", memory_free_mb,
                         selection.coverage, selection.baseline_coverage, coverage_gain,
                         selection.confidence,
                         static_cast<unsigned long long>(selection.route_samples));
            std::fflush(stderr);
            last_seat_policy_log.valid = true;
            last_seat_policy_log.mode = policy_mode_text;
            last_seat_policy_log.choice = policy_choice_text;
            last_seat_policy_log.applied = policy_applied_text;
            last_seat_policy_log.reason = policy_reason;
            last_seat_policy_log.static_installed = static_installed;
            last_seat_policy_log.static_available = static_available;
            last_seat_policy_log.static_feasible = static_feasible;
            last_seat_policy_log.dynamic_supported = dynamic_supported;
            last_seat_policy_log.delta_known = incremental_delta_known;
            last_seat_policy_log.benefit_known = static_benefit_known;
            last_seat_policy_log.slot_bytes = static_cast<std::uint64_t>(slot_bytes);
            last_seat_policy_log.complement_experts =
                static_cast<std::uint64_t>(complement_experts);
            last_seat_policy_log.delta_seats =
                static_cast<std::uint64_t>(incremental_delta_seats);
            last_seat_policy_log.last_log_ms = now_ms;
        }
    }
    if (policy_choice_dynamic && host.static_seats()) {
        host.disable_static_seats_runtime();
        for (auto* stream : expert_streams) {
            if (stream != nullptr) stream->refresh_host_static_mode();
        }
    }
    const bool use_static_seats =
        policy_active ? (static_available && !policy_choice_dynamic) : legacy_static_default;

    if (selection.phase == "profiled" && host.static_seats() &&
        adaptive_profile_rows_.size() == static_cast<std::size_t>(banks) * experts) {
        bool geometry_changed = false;
        for (std::uint32_t b = 0; b < banks; ++b) {
            if (host.static_profile_held_count(b) != held_by_bank[b]) {
                geometry_changed = true;
                break;
            }
        }
        if (geometry_changed) {
            const bool ok =
                host.replan_static_seats_from_scores(adaptive_profile_rows_, experts, held_by_bank);
            if (ok) {
                for (auto* stream : expert_streams) {
                    if (stream != nullptr) stream->refresh_host_static_mode();
                }
                host.set_seat_partition(true);
                for (std::uint32_t b = 0; b < banks; ++b) {
                    std::vector<std::int32_t> complement;
                    for (const auto expert : host.static_seat_experts(b)) {
                        complement.push_back(static_cast<std::int32_t>(expert));
                    }
                    if (!complement.empty()) host.ensure(ExpertBankId{b}, complement, nullptr);
                }
                ninfer::note_expert_profile_runtime_seat(
                    "adaptive://route-counts", 0, now_ms, bucket, "profiled",
                    selection.coverage, selection.baseline_coverage, selection.confidence);
                std::fprintf(stderr,
                             "[hot-set] WDDM geometry reconciled: %u banks held %u -> %u, "
                             "seats replanned and complement preloaded\n",
                             banks, host.static_profile_held_count(0), held_by_bank[0]);
                std::fflush(stderr);
                return true;
            }
            if (host.static_seats()) host.disable_static_seats_runtime();
            for (auto* stream : expert_streams) {
                if (stream != nullptr) stream->refresh_host_static_mode();
            }
            adaptive_profile_rows_.clear();
            ninfer::expert_route_adaptive_reset();
            ninfer::note_expert_profile_runtime_seat(
                "dynamic://fallback", 0, now_ms, bucket, "fallback_dynamic",
                selection.coverage, 0.0, 0.0);
            std::fprintf(stderr,
                         "[hot-set] WDDM geometry reconcile failed: staying on dynamic fallback\n");
            std::fflush(stderr);
            return true;
        }
    }
    const char* state_diag_env = std::getenv("NINFER_Q4X_LEARN_DIAG");
    const bool state_diag =
        state_diag_env != nullptr && *state_diag_env != '\0' &&
        std::strcmp(state_diag_env, "0") != 0;
    const auto diag_scan0 = std::chrono::steady_clock::now();
    auto snapshot = ninfer::expert_route_adaptive_snapshot();
    std::uint32_t layers = 0;
    for (std::uint32_t layer = 0; layer < snapshot.layers; ++layer) {
        for (std::uint32_t expert = 0; expert < experts; ++expert) {
            if (snapshot.counts[static_cast<std::size_t>(layer) * snapshot.experts + expert] != 0) {
                layers = layer + 1;
                break;
            }
        }
    }
    if (layers == 0 && ninfer::expert_route_prefill_snapshot().total == 0) return false;
    std::uint64_t total = 0;
    for (std::uint32_t layer = 0; layer < layers; ++layer) {
        for (std::uint32_t expert = 0; expert < experts; ++expert) {
            total += snapshot.counts[static_cast<std::size_t>(layer) * snapshot.experts + expert];
        }
    }
    const auto diag_scan1 = std::chrono::steady_clock::now();
    // ---- Strata R1/R2: decaying heat table round -------------------------------------------
    // One round consumes the decode route counts accumulated since the previous round (the
    // existing counter is reset once a placement decision is made) and, only when the explicit
    // prompt-warm switch is on, adds the bounded normalized prefill prior to the heat table. The
    // legacy prompt-prior gate below is bypassed while the heat policy owns the ranking.
    const auto prompt_snap =
        heat_path ? ninfer::expert_route_prefill_snapshot()
                  : ninfer::ExpertRouteAdaptiveSnapshot{};
    std::uint32_t prompt_layers = 0;
    if (heat_path) {
        for (std::uint32_t layer = 0; layer < prompt_snap.layers; ++layer) {
            for (std::uint32_t expert = 0; expert < experts; ++expert) {
                if (prompt_snap.counts[static_cast<std::size_t>(layer) * prompt_snap.experts +
                                       expert] != 0) {
                    prompt_layers = layer + 1;
                    break;
                }
            }
        }
    }
    const auto heat_publish_infra = [&] {
        if (!heat_path) return;
        std::uint64_t region_slots = 0, routes = 0, hits = 0, ring_slots = 0, ring_depth = 0;
        std::uint64_t fill_ahead = 0;
        bool pred_ring = false, upload_stream = false;
        for (auto* stream : expert_streams) {
            if (stream == nullptr) continue;
            region_slots = std::max<std::uint64_t>(region_slots, stream->prefetch_region_slots());
            routes += stream->prefetch_route_samples_total();
            hits += stream->prefetch_hits_total();
            if (stream->pred_ring_armed()) pred_ring = true;
            ring_slots += static_cast<std::uint64_t>(stream->device_ring_slots()) +
                          stream->cache_ring_slots();
            ring_depth = std::max<std::uint64_t>(ring_depth, stream->pred_ring_depth());
            fill_ahead += stream->host_fill_ahead_outstanding();
            if (stream->upload_stream_created()) upload_stream = true;
        }
        const double pool_mib =
            expert_cache != nullptr ? static_cast<double>(expert_cache->capacity_bytes() >> 20) : 0.0;
        const std::uint64_t uploads = expert_cache != nullptr ? expert_cache->uploads() : 0;
        ninfer::mutate_strata_heat_observation([&](auto& obs) {
            obs.prefetch_region_slots_per_bank = region_slots;
            obs.prefetch_routes = routes;
            obs.prefetch_hits = hits;
            obs.prefetch_hit_rate =
                routes != 0 ? static_cast<double>(hits) / static_cast<double>(routes) : -1.0;
            obs.pred_ring_armed = pred_ring;
            obs.ring_slots = static_cast<std::uint32_t>(ring_slots);
            obs.ring_depth = static_cast<std::uint32_t>(ring_depth);
            obs.upload_pool_mib = pool_mib;
            obs.uploads = uploads;
            obs.fill_ahead_outstanding = fill_ahead;
            obs.async_upload = upload_stream;
        });
        ninfer::mutate_prediction_policy_observation([&](auto& prediction) {
            prediction.active_lanes = ninfer::current_dynamic_state_lanes();
        });
    };
    bool heat_prompt_consumed = false;
    auto heat_refresh = [&](bool include_decode) -> bool {
        if (!heat_path) return false;
        const bool seed_prompt = !heat_prompt_consumed && heat_cfg.prompt_warm &&
                                 prompt_snap.total != 0 &&
                                 !ninfer::expert_prompt_warm_warmup_active();
        if (!include_decode && !seed_prompt) return false;
        std::uint32_t heat_layers = heat_table_.layers;
        if (include_decode) heat_layers = std::max(heat_layers, layers);
        if (seed_prompt) heat_layers = std::max(heat_layers, prompt_layers);
        if (heat_layers == 0) return false;
        if (heat_table_.layers != heat_layers || heat_table_.experts != experts) {
            heat_table_.resize(heat_layers, experts);
        }
        if (heat_cooldown_.banks != banks || heat_cooldown_.experts != experts) {
            heat_cooldown_.resize(banks, experts);
        }
        if (heat_table_.layers != heat_layers || heat_table_.experts != experts) return false;
        heat_table_.begin_round(heat_cfg.decay);
        if (include_decode) {
            for (std::uint32_t layer = 0; layer < layers; ++layer) {
                for (std::uint32_t expert = 0; expert < experts; ++expert) {
                    const auto count = snapshot.counts[
                        static_cast<std::size_t>(layer) * snapshot.experts + expert];
                    if (count != 0) heat_table_.add_heat(layer, expert, static_cast<float>(count));
                }
            }
        }
        if (seed_prompt) {
            std::uint32_t seeded_layers = 0;
            for (std::uint32_t layer = 0; layer < prompt_layers; ++layer) {
                std::uint64_t layer_total = 0;
                for (std::uint32_t expert = 0; expert < experts; ++expert) {
                    layer_total += prompt_snap.counts[
                        static_cast<std::size_t>(layer) * prompt_snap.experts + expert];
                }
                if (layer_total == 0) continue;
                heat_table_.seed_prefill_layer(
                    layer,
                    &prompt_snap.counts[static_cast<std::size_t>(layer) * prompt_snap.experts],
                    experts, static_cast<std::int64_t>(layer_total), 1U, heat_cfg);
                ++seeded_layers;
            }
            ninfer::mutate_strata_heat_observation([&](auto& obs) {
                obs.prompt_samples += prompt_snap.total;
                obs.prompt_layers = prompt_layers;
                if (seeded_layers != 0) { ++obs.prompt_applied; }
            });
            heat_prompt_consumed = true;
        }
        ninfer::expert_route_prefill_reset();
        ninfer::mutate_strata_heat_observation([&](auto& obs) {
            obs.round = heat_table_.round;
            obs.heat_cells = heat_table_.heat.size();
            obs.heat_total = heat_table_.total();
        });
        return true;
    };
    // R1-1b independent prompt-prior gate. Separate from decode route_samples/min_samples and
    // from decode coverage/fallback statistics: with real prompt prefill routes, seed/replan
    // static seats at the idle boundary for bootstrap/learning or the first precision auto-seed
    // pass. Only q4native/precision static-seat variants are enabled first. Empty/short prefill
    // counts do nothing and never claim coverage; failure keeps the old placement.
    {
        const auto prefill = ninfer::expert_route_prefill_snapshot();
        const bool prompt_phase =
            selection.phase == "bootstrap" || selection.phase == "learning" ||
            selection.phase == "fallback_dynamic" ||
            (selection.phase == "profiled" && selection.policy == "auto-seed" &&
             selection.generation == 1);
        const bool prompt_variant =
            selection.variant == "q4native" || selection.variant == "precision";
        if (!heat_path && prompt_phase && prompt_variant && prefill.total != 0 &&
            ninfer::expert_prompt_warm_enabled() &&
            !ninfer::expert_prompt_warm_warmup_active()) {
            std::uint32_t prompt_layers = 0;
            for (std::uint32_t layer = 0; layer < prefill.layers; ++layer) {
                for (std::uint32_t expert = 0; expert < experts; ++expert) {
                    if (prefill.counts[static_cast<std::size_t>(layer) * prefill.experts + expert] != 0) {
                        prompt_layers = layer + 1;
                        break;
                    }
                }
            }
            if (prompt_layers != 0) {
                const std::uint32_t prompt_replica =
                    banks % prompt_layers == 0 ? banks / prompt_layers : 1U;
                std::vector<float> warm(static_cast<std::size_t>(banks) * experts, 0.0F);
                for (std::uint32_t b = 0; b < banks; ++b) {
                    const std::uint32_t layer =
                        prompt_replica ? b / prompt_replica : b % prompt_layers;
                    if (layer >= prompt_layers) continue;
                    std::uint64_t layer_total = 0;
                    for (std::uint32_t expert = 0; expert < experts; ++expert) {
                        layer_total += prefill.counts[
                            static_cast<std::size_t>(layer) * prefill.experts + expert];
                    }
                    if (layer_total == 0) continue;
                    float* row = warm.data() + static_cast<std::size_t>(b) * experts;
                    for (std::uint32_t expert = 0; expert < experts; ++expert) {
                        const double p = static_cast<double>(prefill.counts[
                                           static_cast<std::size_t>(layer) * prefill.experts +
                                           expert]) / static_cast<double>(layer_total);
                        row[expert] = static_cast<float>(
                            std::min(6.0, 0.5 * p * static_cast<double>(experts)));
                    }
                }
                double covered = 0.0, counted = 0.0;
                bool any_held = false;
                std::vector<std::uint32_t> order;
                for (std::uint32_t b = 0; b < banks; ++b) {
                    const auto count = host.static_profile_expert_count(b);
                    const auto held = std::min<std::uint32_t>(held_by_bank[b], count);
                    if (held == 0 || held > count) continue;
                    any_held = true;
                    order.resize(count);
                    std::iota(order.begin(), order.end(), 0U);
                    const float* row = warm.data() + static_cast<std::size_t>(b) * experts;
                    std::partial_sort(order.begin(), order.begin() + held, order.end(),
                                      [row](std::uint32_t a, std::uint32_t c) { return row[a] > row[c]; });
                    double all = 0.0, hit = 0.0;
                    for (std::uint32_t i = 0; i < held; ++i) hit += row[order[i]];
                    for (std::uint32_t e = 0; e < count; ++e) all += row[e];
                    covered += hit;
                    counted += all;
                }
                const double warm_coverage = counted != 0.0 ? covered / counted : 0.0;
                bool installed = false;
                if (any_held && warm_coverage > 0.0) {
                    installed = host.static_seats()
                                    ? host.replan_static_seats_from_scores(warm, experts, held_by_bank)
                                    : host.enable_static_seats_from_scores(warm, experts, held_by_bank);
                }
                if (installed) {
                    for (auto* stream : expert_streams) {
                        if (stream != nullptr) stream->refresh_host_static_mode();
                    }
                    host.set_seat_partition(true);
                    for (std::uint32_t b = 0; b < banks; ++b) {
                        std::vector<std::int32_t> complement;
                        for (const auto expert : host.static_seat_experts(b)) {
                            complement.push_back(static_cast<std::int32_t>(expert));
                        }
                        if (!complement.empty()) host.ensure(ExpertBankId{b}, complement, nullptr);
                    }
                    adaptive_profile_rows_ = std::move(warm);
                    ninfer::note_expert_profile_runtime_seat(
                        "adaptive://prompt-warm", total, now_ms, bucket, "profiled",
                        warm_coverage, 0.0, warm_coverage);
                    std::fprintf(stderr,
                                 "[hot-set] prompt-warm prior applied: prefill=%llu samples, coverage=%.4f, phase=%s\n",
                                 static_cast<unsigned long long>(prefill.total), warm_coverage,
                                 selection.phase.c_str());
                    std::fflush(stderr);
                    ninfer::expert_route_prefill_reset();
                    return true;
                }
            }
            ninfer::expert_route_prefill_reset();
        }
    }
    // R1 prompt-warm through the heat table: a bounded normalized prefill prior warms the initial
    // seat plan when the explicit NINFER_PROMPT_WARM=1 switch is on. Decode counts are not consumed
    // here (the decode learning thresholds stay separate); the prompt counts are consumed once.
    if (heat_path && heat_cfg.prompt_warm && prompt_snap.total != 0 &&
        !ninfer::expert_prompt_warm_warmup_active() && prompt_layers != 0 &&
        (selection.phase == "bootstrap" || selection.phase == "learning" ||
         selection.phase == "fallback_dynamic")) {
        if (heat_refresh(/*include_decode=*/false)) {
            const std::uint32_t prompt_replica =
                banks % prompt_layers == 0 ? banks / prompt_layers : 1U;
            std::vector<float> warm(static_cast<std::size_t>(banks) * experts, 0.0F);
            for (std::uint32_t b = 0; b < banks; ++b) {
                const std::uint32_t layer =
                    prompt_replica ? b / prompt_replica : b % prompt_layers;
                if (layer >= heat_table_.layers) continue;
                float* row = warm.data() + static_cast<std::size_t>(b) * experts;
                for (std::uint32_t expert = 0; expert < experts; ++expert) {
                    row[expert] = heat_table_.get(layer, expert);
                }
            }
            double covered = 0.0, counted = 0.0;
            std::vector<std::uint32_t> order;
            for (std::uint32_t b = 0; b < banks; ++b) {
                const auto count = host.static_profile_expert_count(b);
                const auto held = std::min<std::uint32_t>(held_by_bank[b], count);
                if (held == 0 || held > count || count > experts) continue;
                order.resize(count);
                std::iota(order.begin(), order.end(), 0U);
                const float* row = warm.data() + static_cast<std::size_t>(b) * experts;
                std::partial_sort(order.begin(), order.begin() + held, order.end(),
                                  [row](std::uint32_t a, std::uint32_t c) { return row[a] > row[c]; });
                double all = 0.0, hit = 0.0;
                for (std::uint32_t i = 0; i < held; ++i) hit += row[order[i]];
                for (std::uint32_t e = 0; e < count; ++e) all += row[e];
                covered += hit;
                counted += all;
            }
            const double warm_coverage = counted != 0.0 ? covered / counted : 0.0;
            bool installed = false;
            if (warm_coverage > 0.0) {
                if (use_static_seats) {
                    installed =
                        host.static_seats()
                            ? host.replan_static_seats_from_scores(warm, experts, held_by_bank)
                            : host.enable_static_seats_from_scores(warm, experts, held_by_bank);
                } else {
                    bool any = false;
                    for (std::uint32_t b = 0; b < banks; ++b) {
                        const auto count = host.static_profile_expert_count(b);
                        const auto keep = std::min<std::uint32_t>(held_by_bank[b], count);
                        if (keep == 0 || keep >= count) continue;
                        const auto cache_bank =
                            b < host_bank_cache_indices_.size() ? host_bank_cache_indices_[b] : b;
                        order.resize(count);
                        std::iota(order.begin(), order.end(), 0U);
                        const float* row = warm.data() + static_cast<std::size_t>(b) * experts;
                        std::partial_sort(order.begin(), order.begin() + keep, order.end(),
                                          [row](std::uint32_t a, std::uint32_t c) {
                                              return row[a] > row[c];
                                          });
                        std::vector<std::uint32_t> ids(order.begin(), order.begin() + keep);
                        (void)expert_cache->preset_window(cache_bank, keep);
                        (void)expert_cache->set_resident_experts(cache_bank, ids, keep);
                        any = true;
                    }
                    installed = any;
                }
            }
            if (installed) {
                if (use_static_seats) {
                    for (auto* stream : expert_streams) {
                        if (stream != nullptr) stream->refresh_host_static_mode();
                    }
                    host.set_seat_partition(true);
                    for (std::uint32_t b = 0; b < banks; ++b) {
                        std::vector<std::int32_t> complement;
                        for (const auto expert : host.static_seat_experts(b)) {
                            complement.push_back(static_cast<std::int32_t>(expert));
                        }
                        if (!complement.empty()) host.ensure(ExpertBankId{b}, complement, nullptr);
                    }
                }
                adaptive_profile_rows_ = std::move(warm);
                ninfer::note_expert_profile_runtime_seat(
                    "adaptive://prompt-warm", total, now_ms, bucket, "profiled", warm_coverage,
                    0.0, warm_coverage);
                ninfer::mutate_strata_heat_observation([&](auto& obs) {
                    obs.last_action = "prompt-warm-install";
                    obs.last_action_ms = now_ms;
                    obs.fallback = false;
                    obs.fallback_reason.clear();
                });
                std::fprintf(stderr,
                             "[hot-set] prompt-warm prior applied (heat policy): prefill=%llu "
                             "samples, layers=%u, coverage=%.4f, phase=%s round=%u\n",
                             static_cast<unsigned long long>(prompt_snap.total), prompt_layers,
                             warm_coverage, selection.phase.c_str(), heat_table_.round);
                std::fflush(stderr);
                return true;
            }
        }
    }
    const auto env_u64 = [](const char* name, std::uint64_t fallback) {
        const char* text = std::getenv(name);
        if (text == nullptr || *text == '\0') return fallback;
        return static_cast<std::uint64_t>(std::strtoull(text, nullptr, 10));
    };
    const auto env_double = [](const char* name, double fallback) {
        const char* text = std::getenv(name);
        return text != nullptr && *text != '\0' ? std::atof(text) : fallback;
    };
    const std::uint64_t min_samples =
        env_u64("NINFER_EXPERT_PROFILE_ADAPTIVE_MIN_SAMPLES", std::uint64_t{65536});
    const std::uint64_t min_per_layer =
        env_u64("NINFER_EXPERT_PROFILE_ADAPTIVE_MIN_PER_LAYER", std::uint64_t{1024});
    const std::uint64_t needed_samples =
        std::max(min_samples, min_per_layer * layers);
    if (total > 0) {
        ninfer::mutate_expert_profile_state([&](auto& s) {
            s.route_samples = total;
            if ((s.phase == "bootstrap" || s.phase == "learning") &&
                total < needed_samples) {
                s.phase = "learning";
                s.reason = "collecting route samples: total=" + std::to_string(total) +
                           " need=" + std::to_string(needed_samples);
            }
        });
    }
    if (total < min_samples || total < min_per_layer * layers) {
        if (selection.phase == "bootstrap" || selection.phase == "learning") {
            ninfer::note_expert_profile_metrics(
                "learning", 0.0, 0.0, 0.0, 0,
                "collecting route samples: total=" + std::to_string(total) +
                    " need=" + std::to_string(needed_samples));
        }
        return false;
    }
    const std::uint64_t default_cooldown_ms =
        (program != nullptr && program->has_captured_decode_graphs()) ? 60000 : 3000;
    const std::uint64_t cooldown_ms =
        env_u64("NINFER_EXPERT_PROFILE_ADAPTIVE_COOLDOWN_MS", default_cooldown_ms);
    if (selection.last_switch_ms != 0 && now_ms >= selection.last_switch_ms &&
        now_ms - selection.last_switch_ms < cooldown_ms) {
        return false;
    }
    if (layers == 0) return false;
    bool heat_ready = false;
    if (heat_path) { heat_ready = heat_refresh(/*include_decode=*/true); }
    std::vector<float> next(static_cast<std::size_t>(banks) * experts, 0.0F);
    const std::uint32_t replica = banks % layers == 0 ? banks / layers : 1U;
    if (heat_path && heat_ready) {
        for (std::uint32_t b = 0; b < banks; ++b) {
            const std::uint32_t layer = replica ? b / replica : b % layers;
            if (layer >= heat_table_.layers) continue;
            for (std::uint32_t expert = 0; expert < experts; ++expert) {
                next[static_cast<std::size_t>(b) * experts + expert] =
                    heat_table_.get(layer, expert);
            }
        }
    } else {
        for (std::uint32_t b = 0; b < banks; ++b) {
            const std::uint32_t layer = replica ? b / replica : b % layers;
            if (layer >= layers) continue;
            for (std::uint32_t expert = 0; expert < experts; ++expert) {
                next[static_cast<std::size_t>(b) * experts + expert] = static_cast<float>(
                    snapshot.counts[static_cast<std::size_t>(layer) * snapshot.experts + expert]);
            }
        }
    }
    const auto coverage_of = [&](const std::vector<float>& rows) {
        double covered = 0.0;
        std::uint64_t counted = 0;
        std::vector<std::uint32_t> order;
        for (std::uint32_t b = 0; b < banks; ++b) {
            const auto count = host.static_profile_expert_count(b);
            const auto held = std::min<std::uint32_t>(held_by_bank[b], count);
            if (held == 0 || held > count) continue;
            order.resize(count);
            std::iota(order.begin(), order.end(), 0U);
            const float* row = rows.data() + static_cast<std::size_t>(b) * experts;
            std::partial_sort(order.begin(), order.begin() + held, order.end(),
                              [row](std::uint32_t a, std::uint32_t c) {
                                  return row[a] > row[c];
                              });
            std::uint64_t all = 0, hit = 0;
            const float* counts = next.data() + static_cast<std::size_t>(b) * experts;
            for (std::uint32_t i = 0; i < held; ++i) {
                hit += static_cast<std::uint64_t>(counts[order[i]]);
            }
            for (std::uint32_t e = 0; e < count; ++e) {
                all += static_cast<std::uint64_t>(counts[e]);
            }
            covered += static_cast<double>(hit);
            counted += all;
        }
        return counted != 0 ? covered / static_cast<double>(counted) : 0.0;
    };
    const auto diag_cov0 = std::chrono::steady_clock::now();
    const double candidate_coverage = coverage_of(next);
    const auto diag_cov1 = std::chrono::steady_clock::now();
    if (state_diag) {
        std::fprintf(stderr,
                     "[q4x-learn] state-machine scan_ms=%.3f coverage_ms=%.3f banks=%u "
                     "experts=%u decode_samples=%llu\n",
                     std::chrono::duration<double, std::milli>(diag_scan1 - diag_scan0).count(),
                     std::chrono::duration<double, std::milli>(diag_cov1 - diag_cov0).count(),
                     banks, experts, static_cast<unsigned long long>(total));
        std::fflush(stderr);
    }
    // R1 prompt-warm usage prior (Strata seed_usage_from_prefill semantics): normalized per-layer
    // prefill usage, weight 0.5, add capped at 6. Decode counts/threshold/route_samples and
    // coverage/fallback statistics above are decode-only; the prior only adjusts candidate ranking
    // after those gates. R1-1 currently remains threshold-scoped (q4native no-seed needs an
    // independent prompt-prior gate, planned as R1-1b before Turn-1 claims).
    if (!heat_path) {
        const auto prefill = ninfer::expert_route_prefill_snapshot();
        if (prefill.total != 0 && ninfer::expert_prompt_warm_enabled() &&
            !ninfer::expert_prompt_warm_warmup_active()) {
            for (std::uint32_t b = 0; b < banks; ++b) {
                const std::uint32_t layer = replica ? b / replica : b % layers;
                if (layer >= layers) continue;
                std::uint64_t layer_total = 0;
                for (std::uint32_t expert = 0; expert < experts; ++expert) {
                    layer_total +=
                        prefill.counts[static_cast<std::size_t>(layer) * prefill.experts + expert];
                }
                if (layer_total == 0) continue;
                float* row = next.data() + static_cast<std::size_t>(b) * experts;
                for (std::uint32_t expert = 0; expert < experts; ++expert) {
                    const double p =
                        static_cast<double>(
                            prefill.counts[static_cast<std::size_t>(layer) * prefill.experts +
                                           expert]) /
                        static_cast<double>(layer_total);
                    const float prior = static_cast<float>(
                        std::min(6.0, 0.5 * p * static_cast<double>(experts)));
                    if (prior > 0.0F) row[expert] += prior;
                }
            }
        }
        ninfer::expert_route_prefill_reset();
    }
    const double min_coverage = env_double("NINFER_EXPERT_PROFILE_MIN_COVERAGE", 0.80);
    const double fallback_floor =
        env_double("NINFER_EXPERT_PROFILE_FALLBACK_COVERAGE", 0.70);
    const double required_gain =
        env_double("NINFER_EXPERT_PROFILE_ADAPTIVE_GAIN", 0.005);
    auto refresh_streams = [&] {
        for (auto* stream : expert_streams) {
            if (stream != nullptr) stream->refresh_host_static_mode();
        }
    };
    auto preload_complement = [&] {
        host.set_seat_partition(true);
        for (std::uint32_t b = 0; b < banks; ++b) {
            std::vector<std::int32_t> complement;
            for (const auto expert : host.static_seat_experts(b)) {
                complement.push_back(static_cast<std::int32_t>(expert));
            }
            if (!complement.empty()) host.ensure(ExpertBankId{b}, complement, nullptr);
        }
    };
    auto apply_dynamic_resident = [&](const std::vector<float>& rows,
                                      const std::vector<std::uint32_t>& held) {
        const char* diag_env = std::getenv("NINFER_Q4X_LEARN_DIAG");
        const bool diag =
            diag_env != nullptr && *diag_env != '\0' && std::strcmp(diag_env, "0") != 0;
        const auto t0 = std::chrono::steady_clock::now();
        double top_ms = 0.0, preset_ms = 0.0, set_ms = 0.0;
        std::uint32_t touched = 0;
        bool any = false;
        std::vector<std::uint32_t> order;
        for (std::uint32_t b = 0; b < banks; ++b) {
            const auto count = host.static_profile_expert_count(b);
            const auto keep = std::min<std::uint32_t>(held[b], count);
            if (keep == 0 || keep >= count) continue;
            const auto cache_bank =
                b < host_bank_cache_indices_.size() ? host_bank_cache_indices_[b] : b;
            const auto tb0 = std::chrono::steady_clock::now();
            order.resize(count);
            std::iota(order.begin(), order.end(), 0U);
            const float* row = rows.data() + static_cast<std::size_t>(b) * experts;
            std::partial_sort(order.begin(), order.begin() + keep, order.end(),
                              [row](std::uint32_t a, std::uint32_t c) {
                                  return row[a] > row[c];
                              });
            const auto tb1 = std::chrono::steady_clock::now();
            std::vector<std::uint32_t> ids(order.begin(), order.begin() + keep);
            (void)expert_cache->preset_window(cache_bank, keep);
            const auto tb2 = std::chrono::steady_clock::now();
            (void)expert_cache->set_resident_experts(cache_bank, ids, keep);
            const auto tb3 = std::chrono::steady_clock::now();
            top_ms += std::chrono::duration<double, std::milli>(tb1 - tb0).count();
            preset_ms += std::chrono::duration<double, std::milli>(tb2 - tb1).count();
            set_ms += std::chrono::duration<double, std::milli>(tb3 - tb2).count();
            ++touched;
            any = true;
        }
        if (diag) {
            const double total_ms = std::chrono::duration<double, std::milli>(
                                        std::chrono::steady_clock::now() - t0).count();
            std::fprintf(stderr,
                         "[q4x-learn] dynamic-resident banks=%u top_ms=%.3f preset_ms=%.3f "
                         "set_resident_ms=%.3f total_ms=%.3f\n",
                         touched, top_ms, preset_ms, set_ms, total_ms);
            std::fflush(stderr);
        }
        return any;
    };
    // ---- Strata R2: current resident set -> bounded heat-density swap install ----------------
    // The swap decision is made against the bank's actual resident set (not the last score file),
    // so coverage and victims reflect what the Device really holds. Static host-leg variants keep
    // the host complement in its existing seat indices (only vacated seats load new experts);
    // dynamic-resident variants change the pool's resident set directly, and the next step's
    // existing upload path (ExpertCache::prepare on the upload/compute stream) moves the bytes.
    std::vector<std::uint32_t> heat_bank_layer(banks, 0);
    std::vector<float> heat_bank_slot_bytes(banks, 0.0F);
    bool heat_uniform_banks = true;
    std::string heat_geometry_issue;
    if (heat_path) {
        for (std::uint32_t b = 0; b < banks; ++b) {
            heat_bank_layer[b] = replica ? b / replica : b % layers;
            if (host.static_profile_expert_count(b) != experts) {
                if (heat_uniform_banks) {
                    heat_geometry_issue = "bank " + std::to_string(b) + " expert count " +
                                          std::to_string(host.static_profile_expert_count(b)) +
                                          " != " + std::to_string(experts);
                }
                heat_uniform_banks = false;
            }
            const auto cache_bank =
                b < host_bank_cache_indices_.size() ? host_bank_cache_indices_[b] : b;
            heat_bank_slot_bytes[b] = static_cast<float>(expert_cache->slot_stride(cache_bank));
        }
    }
    std::string heat_seat_issue;
    const auto heat_current_seats =
        [&](std::vector<std::vector<std::uint32_t>>& out) -> bool {
        out.assign(banks, {});
        if (use_static_seats) {
            if (!host.static_seats()) {
                heat_seat_issue = "static seats not installed";
                return false;
            }
            for (std::uint32_t b = 0; b < banks; ++b) {
                const auto count = host.static_profile_expert_count(b);
                if (count == 0 || count != experts) {
                    heat_seat_issue = "bank " + std::to_string(b) + " static expert count " +
                                      std::to_string(count) + " != " + std::to_string(experts);
                    return false;
                }
                std::vector<std::uint8_t> in_host(count, 0);
                for (const auto expert : host.static_seat_experts(b)) {
                    if (expert >= count) {
                        heat_seat_issue = "bank " + std::to_string(b) + " seat expert out of range";
                        return false;
                    }
                    in_host[expert] = 1;
                }
                for (std::uint32_t e = 0; e < count; ++e) {
                    if (in_host[e] == 0) out[b].push_back(e);
                }
                if (out[b].size() != held_by_bank[b]) {
                    heat_seat_issue = "bank " + std::to_string(b) + " host complement " +
                                      std::to_string(out[b].size()) + " != held " +
                                      std::to_string(held_by_bank[b]);
                    return false;
                }
            }
        } else {
            for (std::uint32_t b = 0; b < banks; ++b) {
                const auto count = host.static_profile_expert_count(b);
                if (count == 0 || count != experts) {
                    heat_seat_issue = "bank " + std::to_string(b) + " dynamic expert count " +
                                      std::to_string(count) + " != " + std::to_string(experts);
                    return false;
                }
                const auto cache_bank =
                    b < host_bank_cache_indices_.size() ? host_bank_cache_indices_[b] : b;
                for (std::uint32_t e = 0; e < count; ++e) {
                    if (expert_cache->expert_slot(cache_bank, e).has_value()) {
                        out[b].push_back(e);
                    }
                }
                const auto keep = std::min<std::uint32_t>(held_by_bank[b], count);
                // The pool keeps extra residents when it has spare class-mate seats (set_resident
                // only evicts when it must seat the new set), so the actual resident set can be a
                // superset of the bank's hot-set width. Track the `keep` hottest residents as the
                // managed set; the supernumerary seats stay untracked and cannot break the pivot.
                if (keep == 0) {
                    out[b].clear();
                    continue;
                }
                if (out[b].size() < keep) {
                    heat_seat_issue = "bank " + std::to_string(b) + " resident seats " +
                                      std::to_string(out[b].size()) + " != keep " +
                                      std::to_string(keep) + " (count=" + std::to_string(count) +
                                      ")";
                    return false;
                }
                if (out[b].size() > keep) {
                    const auto layer = b < heat_bank_layer.size() ? heat_bank_layer[b] : 0;
                    std::sort(out[b].begin(), out[b].end(),
                              [&](std::uint32_t a, std::uint32_t c) {
                                  const auto ha = heat_table_.get(layer, a);
                                  const auto hc = heat_table_.get(layer, c);
                                  if (ha != hc) return ha > hc;
                                  return a < c;
                              });
                    out[b].resize(keep);
                }
            }
        }
        return true;
    };
    const auto heat_coverage_of_seats =
        [&](const std::vector<float>& rows,
            const std::vector<std::vector<std::uint32_t>>& seats) -> double {
        double covered = 0.0, counted = 0.0;
        for (std::uint32_t b = 0; b < banks; ++b) {
            const auto count = host.static_profile_expert_count(b);
            if (count == 0 || count > experts) continue;
            const float* row = rows.data() + static_cast<std::size_t>(b) * experts;
            for (std::uint32_t e = 0; e < count; ++e) counted += std::max(0.0F, row[e]);
            for (const auto e : seats[b]) {
                if (e < count) covered += std::max(0.0F, row[e]);
            }
        }
        return counted > 0.0 ? covered / counted : 0.0;
    };
    const auto heat_apply_swaps =
        [&](const ninfer::heat_policy::Selection& sel,
            const std::vector<std::vector<std::uint32_t>>& targets) -> bool {
        if (use_static_seats) {
            std::vector<std::vector<std::uint32_t>> host_plan(banks);
            std::vector<std::uint8_t> in_device(experts, 0);
            for (std::uint32_t b = 0; b < banks; ++b) {
                const auto count = host.static_profile_expert_count(b);
                if (count != experts) return false;
                std::fill(in_device.begin(), in_device.end(), std::uint8_t{0});
                for (const auto e : targets[b]) {
                    if (e >= experts) return false;
                    in_device[e] = 1;
                }
                const auto old = host.static_seat_experts(b);
                host_plan[b].assign(old.size(), 0xffffffffu);
                std::vector<std::uint8_t> used(experts, 0);
                std::vector<std::size_t> missing;
                for (std::size_t i = 0; i < old.size(); ++i) {
                    const auto e = old[i];
                    if (e < experts && in_device[e] == 0) {
                        host_plan[b][i] = e;
                        used[e] = 1;
                    } else {
                        missing.push_back(i);
                    }
                }
                std::vector<std::uint32_t> host_new;
                for (std::uint32_t e = 0; e < experts; ++e) {
                    if (in_device[e] == 0 && used[e] == 0) host_new.push_back(e);
                }
                if (host_new.size() != missing.size()) return false;
                for (std::size_t i = 0; i < missing.size(); ++i) {
                    host_plan[b][missing[i]] = host_new[i];
                }
            }
            if (!host.plan_static_seat_lists(host_plan)) return false;
            refresh_streams();
            preload_complement();
        } else {
            std::vector<std::uint8_t> changed(banks, 0);
            for (const auto& swap : sel.swaps) {
                if (swap.bank < banks) changed[swap.bank] = 1;
            }
            for (std::uint32_t b = 0; b < banks; ++b) {
                if (changed[b] == 0) continue;
                const auto count = host.static_profile_expert_count(b);
                if (count != experts) return false;
                const auto keep = std::min<std::uint32_t>(held_by_bank[b], count);
                if (targets[b].size() != keep) return false;
                const auto cache_bank =
                    b < host_bank_cache_indices_.size() ? host_bank_cache_indices_[b] : b;
                (void)expert_cache->preset_window(cache_bank, keep);
                (void)expert_cache->set_resident_experts(cache_bank, targets[b], keep);
            }
        }
        for (const auto& swap : sel.swaps) {
            if (swap.bank < heat_cooldown_.banks && swap.in_expert < heat_cooldown_.experts) {
                heat_cooldown_.mark_promoted(swap.bank, swap.in_expert, heat_table_.round);
            }
        }
        return true;
    };
    // ---- Dynamic prediction region -----------------------------------------------------------
    // The region used to be sized once at ExpertCache construction from the startup profile's cold
    // share; a run whose startup profile looked hot therefore never grew one even after the live
    // hot set drifted. This keeps the same controller cost model but feeds it the measured coverage
    // of the current seats at every idle R2 round and resizes the region here, at the idle boundary.
    // Growth takes seats from the pool's free list first and, if needed, evicts the lowest-ranked
    // residents outside the new top-held keep set; shrink returns trailing region slots to the free
    // list so the hot set can use them again. Explicit prefetch overrides still win.
    const auto maintain_dynamic_prefetch = [&](double coverage_now,
                                               const std::vector<float>& rows) -> bool {
        if (!expert_cache || expert_top_k_ == 0 || banks == 0) { return false; }
        if (!prefetch_dynamic_opt_in()) { return false; }
        const auto asked = [](const char* name) {
            const char* value = std::getenv(name);
            return value != nullptr && *value != '\0' && value[0] != '0';
        };
        const auto asked_off = [](const char* name) {
            const char* value = std::getenv(name);
            return value != nullptr &&
                   (std::strcmp(value, "0") == 0 || std::strcmp(value, "off") == 0);
        };
        if (asked_off("NINFER_PREFETCH") || asked_off("NINFER_PREFETCH_AUTO")) { return false; }
        if (asked("NINFER_PRED_RING") || asked("NINFER_PREFETCH_SIGNAL") ||
            asked("NINFER_PREFETCH_PREDICT") || asked("NINFER_PREFETCH_MODE")) {
            return false;
        }
        if (const char* slots = std::getenv("NINFER_PREFETCH_SLOTS");
            slots != nullptr && *slots != '\0' && std::strtoul(slots, nullptr, 10) != 0) {
            return false;
        }
        const double cold_now = std::clamp(1.0 - coverage_now, 0.0, 1.0);
        if (!prefetch_cold_ema_valid_) {
            prefetch_cold_ema_ = cold_now;
            prefetch_cold_ema_valid_ = true;
        } else {
            prefetch_cold_ema_ = 0.5 * prefetch_cold_ema_ + 0.5 * cold_now;
        }
        std::uint64_t pref_routes = 0, pref_hits = 0;
        for (auto* stream : expert_streams) {
            if (stream == nullptr) { continue; }
            pref_routes += stream->prefetch_route_samples_total();
            pref_hits += stream->prefetch_hits_total();
        }
        const double hit_rate =
            pref_routes != 0 ? static_cast<double>(pref_hits) / static_cast<double>(pref_routes)
                             : -1.0;
        const std::uint32_t current = expert_cache->prefetch_slots_per_bank();
        // Size the probe by the lanes actually observed in this idle window, not the configured
        // state-image ceiling: an idle boot with C8 configured has not run eight concurrent lanes
        // yet, and charging the pool for eight lanes before the first request is a pure cost.
        const int observed_peak = std::max(1, running_peak_hint);
        const int lanes = std::max(1, std::min(active_lanes_hint, observed_peak));
        models::text_arch::execution::PrefetchSizingQuery query;
        query.top_k               = static_cast<int>(expert_top_k_);
        query.pool_slots_per_bank = static_cast<int>(expert_cache->slots_per_bank());
        query.lanes               = lanes;
        query.cold_share          = prefetch_cold_ema_;
        query.hit_rate            = hit_rate;
        query.staging_reachable   = true;
        const int cost_slots =
            models::text_arch::execution::decide_prefetch_slots(query).slots_per_bank;
        std::uint32_t desired = static_cast<std::uint32_t>(std::max(0, cost_slots));
        constexpr double kEnableCold = 0.05; // same threshold as the construction-time auto gate
        constexpr double kQuietCold  = 0.02;
        constexpr std::uint64_t kLowHitRoutes = 4096;
        if (cold_now >= kEnableCold) {
            ++prefetch_cold_windows_;
        } else {
            prefetch_cold_windows_ = 0;
        }
        if (cold_now < kQuietCold) {
            ++prefetch_quiet_windows_;
        } else {
            prefetch_quiet_windows_ = 0;
        }
        const bool hit_known = pref_routes >= kLowHitRoutes && hit_rate >= 0.0;
        if (hit_known && hit_rate < 0.005) {
            ++prefetch_lowhit_windows_;
        } else {
            prefetch_lowhit_windows_ = 0;
        }
        std::string release_reason;
        if (current == 0) {
            if (prefetch_enable_backoff_ > 0) {
                --prefetch_enable_backoff_;
                return false;
            }
            // Require two consecutive uncovered idle rounds: one round can be the transient just
            // after a swap batch, and a region carved for that transient only taxes the hot set.
            if (cold_now < kEnableCold || prefetch_cold_windows_ < 2) { return false; }
            desired = std::max<std::uint32_t>(desired, 1);
        } else {
            if (prefetch_quiet_windows_ >= 3) {
                desired = 0;
                release_reason = "coverage recovered for 3 idle rounds";
            } else if (prefetch_lowhit_windows_ >= 1) {
                desired = 0;
                release_reason = "measured prefetch hit rate below 0.5% over >=4096 routes";
                prefetch_enable_backoff_ = 8; // do not immediately re-carve a region that missed
                prefetch_lowhit_windows_ = 0;
                prefetch_quiet_windows_ = 0;
            } else if (prefetch_cold_ema_ < kQuietCold) {
                desired = current; // hold through the quiet hysteresis window
            } else if (desired == 0) {
                // The cost model sized the region to zero from its measured rate before the
                // fixed low-hit rule fired. That is still a deliberate release: say so and use
                // the same backoff instead of falling through to the misleading cold-share text.
                char why[160];
                std::snprintf(why, sizeof(why),
                              "rate-sized to 0 slots: measured hit rate %.4f%% below cost-model "
                              "floor",
                              hit_rate * 100.0);
                release_reason = why;
                prefetch_enable_backoff_ = 8;
                prefetch_lowhit_windows_ = 0;
                prefetch_quiet_windows_ = 0;
            } else if (desired > current && prefetch_cold_ema_ < kEnableCold) {
                desired = current;
            }
        }
        if (desired == current) { return false; }
        const std::uint32_t pool = expert_cache->slots_per_bank();
        desired = std::min(desired, std::max<std::uint32_t>(1, pool / 4));
        // Replanning the host static seats refuses while any arena lease is in flight. The engine
        // reaches this at an idle boundary, but the last request's DMA leases can trail by a few
        // milliseconds; give them the same brief settle window the pool-resize path uses rather
        // than failing the grow and immediately rolling it back.
        for (int wait = 0; wait < 50 && host.slot_budget().in_flight != 0; ++wait) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        if (host.slot_budget().in_flight != 0) { return false; }
        const bool have_rows =
            rows.size() == static_cast<std::size_t>(banks) * static_cast<std::size_t>(experts);
        std::vector<std::vector<std::uint32_t>> keep;
        bool keep_ready = false;
        if (desired > current && have_rows) {
            const std::uint32_t grow = desired - current;
            keep.resize(banks);
            for (std::uint32_t b = 0; b < banks; ++b) {
                const auto count = host.static_profile_expert_count(b);
                if (count != experts) { continue; }
                const auto cache_bank =
                    b < host_bank_cache_indices_.size() ? host_bank_cache_indices_[b] : b;
                const auto held_now = std::min<std::uint32_t>(
                    count, expert_cache->resident_capacity(cache_bank));
                const auto keep_n = held_now > grow ? held_now - grow : 0U;
                std::vector<std::uint32_t> order(count);
                std::iota(order.begin(), order.end(), 0U);
                const float* row = rows.data() + static_cast<std::size_t>(b) * experts;
                if (keep_n > 0) {
                    std::partial_sort(order.begin(), order.begin() + keep_n, order.end(),
                                      [row](std::uint32_t a, std::uint32_t c) {
                                          return row[a] > row[c];
                                      });
                }
                keep[b].assign(order.begin(), order.begin() + keep_n);
            }
            keep_ready = true;
        }
        const std::uint32_t before = current;
        const std::uint32_t after =
            expert_cache->reconfigure_prefetch_region(desired, keep_ready ? &keep : nullptr);
        if (after == before) { return false; }
        std::vector<std::uint32_t> new_held(banks, 0);
        for (std::uint32_t b = 0; b < banks; ++b) {
            const auto count = host.static_profile_expert_count(b);
            const auto cache_bank =
                b < host_bank_cache_indices_.size() ? host_bank_cache_indices_[b] : b;
            new_held[b] =
                std::min<std::uint32_t>(count, expert_cache->resident_capacity(cache_bank));
        }
        bool seat_ok = true;
        if (have_rows) {
            const bool static_form = use_static_seats && host.static_seats();
            if (static_form) {
                seat_ok = host.replan_static_seats_from_scores(rows, experts, new_held);
                if (seat_ok) {
                    held_by_bank = new_held;
                    refresh_streams();
                    preload_complement();
                    // Materialise the newly replanned device seats in the cache so a capture does
                    // not meet an expert upload wait while the stream is capturing.
                    std::vector<std::uint32_t> order(experts);
                    for (std::uint32_t b = 0; b < banks; ++b) {
                        const auto count = host.static_profile_expert_count(b);
                        const auto keep_n = std::min<std::uint32_t>(count, new_held[b]);
                        if (keep_n == 0 || keep_n >= count) { continue; }
                        std::iota(order.begin(), order.begin() + count, 0U);
                        const float* row = rows.data() + static_cast<std::size_t>(b) * experts;
                        std::partial_sort(order.begin(), order.begin() + keep_n, order.end(),
                                          [row](std::uint32_t a, std::uint32_t c) {
                                              return row[a] > row[c];
                                          });
                        std::vector<std::uint32_t> ids(order.begin(), order.begin() + keep_n);
                        const auto cache_bank =
                            b < host_bank_cache_indices_.size() ? host_bank_cache_indices_[b] : b;
                        (void)expert_cache->preset_window(cache_bank, keep_n);
                        (void)expert_cache->set_resident_experts(cache_bank, ids, keep_n);
                    }
                }
            } else {
                std::vector<std::uint32_t> order(experts);
                bool any = false;
                for (std::uint32_t b = 0; b < banks; ++b) {
                    const auto count = host.static_profile_expert_count(b);
                    const auto keep_n = std::min<std::uint32_t>(new_held[b], count);
                    if (keep_n == 0 || keep_n >= count) { continue; }
                    std::iota(order.begin(), order.begin() + count, 0U);
                    const float* row = rows.data() + static_cast<std::size_t>(b) * experts;
                    std::partial_sort(order.begin(), order.begin() + keep_n, order.end(),
                                      [row](std::uint32_t a, std::uint32_t c) {
                                          return row[a] > row[c];
                                      });
                    std::vector<std::uint32_t> ids(order.begin(), order.begin() + keep_n);
                    const auto cache_bank =
                        b < host_bank_cache_indices_.size() ? host_bank_cache_indices_[b] : b;
                    (void)expert_cache->preset_window(cache_bank, keep_n);
                    (void)expert_cache->set_resident_experts(cache_bank, ids, keep_n);
                    any = true;
                }
                if (any) { held_by_bank = new_held; }
            }
        }
        if (!seat_ok) {
            (void)expert_cache->reconfigure_prefetch_region(before, nullptr);
            return false;
        }
        const std::uint32_t region_now = expert_cache->prefetch_slots_per_bank();
        ninfer::note_prediction_cold_prior(prefetch_cold_ema_);
        ninfer::note_prediction_auto_flags(region_now != 0, false, false);
        ninfer::mutate_prediction_policy_observation([&](auto& obs) {
            obs.prefetch_region_enabled = region_now != 0;
            obs.prefetch_region_slots = region_now;
            obs.cold_share_estimate = prefetch_cold_ema_;
            obs.active_lanes = ninfer::current_dynamic_state_lanes();
            obs.prefetch_decision = region_now != 0 ? "auto-on" : "auto-off";
            obs.prefetch_reason =
                region_now != 0
                    ? ("dynamic hot-set cold share " + std::to_string(prefetch_cold_ema_) +
                       " >= auto threshold 0.05; region resized " + std::to_string(before) + " -> " +
                       std::to_string(region_now) +
                       " slot(s)/bank from measured seat coverage")
                    : ("region released to 0 slot(s)/bank at idle boundary: " +
                       (release_reason.empty() ? std::string("dynamic cold share fell below threshold")
                                               : release_reason));
            obs.source = region_now != 0 ? "prev" : "off";
            obs.source_decision = region_now != 0 ? "auto-on" : "auto-off";
            obs.source_reason =
                region_now != 0
                    ? "controller selected previous-step host history (dynamic prefetch region)"
                    : "no prediction region carved";
            obs.pred_ring_enabled = false;
            obs.pred_ring_decision = "auto-off";
            obs.pred_ring_reason =
                region_now != 0
                    ? "source=prev uses host history; device hand-off ring not required"
                    : "no prediction region/source selected";
            if (region_now == 0) {
                obs.plan_armed = false;
                obs.plan_slots_per_bank = 0;
                obs.plan_cutoff_layers = 0;
                obs.plan_delta_per_layer = 0;
                obs.plan_reason = "not evaluated (no region carved)";
            }
        });
        tier_plan.set(core::Budget::DevicePrefetch,
                      static_cast<std::uint64_t>(region_now) * expert_cache->bank_count() *
                          expert_cache->slot_bytes());
        std::fprintf(stderr,
                     "[prefetch-dyn] region %u -> %u slot(s)/bank | coverage=%.4f cold_ema=%.4f "
                     "lanes=%d hit_rate=%.4f routes=%llu quiet=%u lowhit=%u\n",
                     before, region_now, coverage_now, prefetch_cold_ema_, lanes, hit_rate,
                     static_cast<unsigned long long>(pref_routes), prefetch_quiet_windows_,
                     prefetch_lowhit_windows_);
        std::fflush(stderr);
        return true;
    };
    if (selection.phase == "bootstrap" || selection.phase == "learning" ||
        selection.phase == "fallback_dynamic") {
        if (candidate_coverage < min_coverage) {
            ninfer::note_expert_profile_metrics(
                selection.phase == "fallback_dynamic" ? "fallback_dynamic" : "learning",
                candidate_coverage, 0.0, candidate_coverage, 0,
                "candidate coverage below bootstrap gate: " +
                    std::to_string(candidate_coverage));
            ninfer::expert_route_adaptive_reset();
            return false;
        }
        if (!policy_active && legacy_static_seat_variant && !host.static_seats() &&
            !host.runtime_static_seats_supported()) {
            if (selection.variant == "qwen4exp-iq3") {
                // Old fallback: IQ3 stays dynamic when runtime static enable is unavailable.
            } else {
                ninfer::note_expert_profile_metrics(
                    "fallback_dynamic", candidate_coverage, 0.0, candidate_coverage, 0,
                    "runtime static enable refused: prefill host-full reservoir cannot match "
                    "static geometry; staying dynamic");
                ninfer::expert_route_adaptive_reset();
                return false;
            }
        }
        const auto diag_install0 = std::chrono::steady_clock::now();
        bool installed = false;
        if (!use_static_seats) {
            installed = apply_dynamic_resident(next, held_by_bank);
            if (installed) {
                adaptive_profile_rows_ = std::move(next);
                if (heat_path) {
                    const double round_ms = std::chrono::duration<double, std::milli>(
                                                std::chrono::steady_clock::now() - diag_scan0)
                                                .count();
                    ninfer::mutate_strata_heat_observation([&](auto& obs) {
                        obs.last_action = "install";
                        obs.last_action_ms = now_ms;
                        obs.last_round_ms = round_ms;
                        obs.fallback = false;
                        obs.fallback_reason.clear();
                    });
                }
                ninfer::expert_route_adaptive_reset();
                ninfer::note_expert_profile_runtime_seat(
                    "adaptive://dynamic-resident", total, now_ms, bucket, "profiled",
                    candidate_coverage, candidate_coverage, candidate_coverage);
                std::fprintf(stderr,
                             "[hot-set] dynamic-resident state %s -> profiled: %llu samples, "
                             "bucket=%s coverage=%.4f\n",
                             selection.phase.c_str(),
                             static_cast<unsigned long long>(total), bucket.c_str(),
                             candidate_coverage);
                std::fflush(stderr);
                return true;
            }
        } else if (!host.static_seats()) {
            installed = host.enable_static_seats_from_scores(next, experts, held_by_bank);
        } else {
            installed = host.plan_static_seat_lists_from_scores(next, experts);
        }
        if (!installed) {
            ninfer::note_expert_profile_metrics(
                "fallback_dynamic", candidate_coverage, 0.0, candidate_coverage, 0,
                "learned profile could not become static seats; staying dynamic");
            ninfer::expert_route_adaptive_reset();
            return false;
        }
        const auto diag_install1 = std::chrono::steady_clock::now();
        refresh_streams();
        const auto diag_install2 = std::chrono::steady_clock::now();
        preload_complement();
        const auto diag_install3 = std::chrono::steady_clock::now();
        if (state_diag) {
            std::fprintf(stderr,
                         "[q4x-learn] static-seat install_ms=%.3f refresh_ms=%.3f "
                         "preload_ms=%.3f\n",
                         std::chrono::duration<double, std::milli>(diag_install1 - diag_install0)
                             .count(),
                         std::chrono::duration<double, std::milli>(diag_install2 - diag_install1)
                             .count(),
                         std::chrono::duration<double, std::milli>(diag_install3 - diag_install2)
                             .count());
            std::fflush(stderr);
        }
        adaptive_profile_rows_ = std::move(next);
        if (heat_path) {
            const double round_ms =
                std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - diag_scan0)
                    .count();
            ninfer::mutate_strata_heat_observation([&](auto& obs) {
                obs.last_action = "install";
                obs.last_action_ms = now_ms;
                obs.last_round_ms = round_ms;
                obs.fallback = false;
                obs.fallback_reason.clear();
            });
        }
        ninfer::expert_route_adaptive_reset();
        ninfer::note_expert_profile_runtime_seat(
            "adaptive://route-counts", total, now_ms, bucket, "profiled",
            candidate_coverage, candidate_coverage, candidate_coverage);
        std::fprintf(stderr,
                     "[hot-set] state %s -> profiled: %llu samples, bucket=%s coverage=%.4f\n",
                     selection.phase.c_str(), static_cast<unsigned long long>(total),
                     bucket.c_str(), candidate_coverage);
        std::fflush(stderr);
        return true;
    }
    if (selection.phase != "profiled") return false;
    // ---- Strata R2 profiled-phase decision: bounded heat-density swaps ----------------------
    // The candidate set is the current resident set's complement, the victim set is the current
    // residents ranked by heat density, and only one smooth-budgeted batch of swaps is installed
    // per idle round. A swap has to clear min_heat + the 1.25x heat-density margin, and a slot
    // promoted within the cooldown rounds is never offered as a victim. Nothing changes when the
    // budget/geometry is not satisfiable; the existing safety fallback still runs.
    if (heat_path) {
        const auto round_begin = std::chrono::steady_clock::now();
        std::vector<std::vector<std::uint32_t>> current_seats;
        std::vector<std::vector<std::uint32_t>> target_seats;
        heat_seat_issue.clear();
        const bool seats_ok =
            heat_ready && heat_uniform_banks && heat_table_.experts == experts &&
            heat_current_seats(current_seats);
        if (seats_ok) {
            const auto slot_bytes = static_cast<std::uint64_t>(expert_cache->slot_bytes());
            auto sel = ninfer::heat_policy::select_swaps(
                heat_table_, heat_bank_layer, current_seats, slot_bytes, heat_bank_slot_bytes,
                std::max(1, active_lanes_hint), heat_cfg, heat_cooldown_, target_seats);
            const double current_cov = heat_coverage_of_seats(next, current_seats);
            const auto round_ms = [&] {
                return std::chrono::duration<double, std::milli>(
                           std::chrono::steady_clock::now() - round_begin)
                    .count();
            };
            ninfer::mutate_strata_heat_observation([&](auto& obs) {
                obs.candidates = sel.stats.candidates;
                obs.victims = sel.stats.victims;
                obs.swap_budget_last = sel.stats.budget;
                obs.swaps_last = sel.swaps.size();
                obs.deferred = sel.stats.deferred;
                obs.cooldown_protected = sel.stats.protected_skipped;
                obs.saturated = sel.stats.saturated;
                obs.fallback = false;
                obs.fallback_reason.clear();
            });
            if (candidate_coverage >= min_coverage && !sel.swaps.empty()) {
                const bool applied = heat_apply_swaps(sel, target_seats);
                if (applied) {
                    adaptive_profile_rows_ = std::move(next);
                    ninfer::expert_route_adaptive_reset();
                    const double new_cov =
                        heat_coverage_of_seats(adaptive_profile_rows_, target_seats);
                    ninfer::note_expert_profile_runtime_seat(
                        use_static_seats ? "adaptive://heat-policy"
                                         : "adaptive://heat-policy-dynamic",
                        total, now_ms, bucket, "profiled", new_cov, current_cov,
                        candidate_coverage);
                    ninfer::mutate_strata_heat_observation([&](auto& obs) {
                        obs.swaps_total += sel.swaps.size();
                        obs.last_action = "swap";
                        obs.last_action_ms = now_ms;
                        obs.last_round_ms = round_ms();
                        obs.fallback = false;
                        obs.fallback_reason.clear();
                    });
                    heat_publish_infra();
                    std::fprintf(stderr,
                                 "[hot-set] heat policy swaps=%zu candidates=%u victims=%u "
                                 "budget=%u deferred=%u round=%u active_lanes=%d coverage=%.4f->%.4f "
                                 "static=%d\n",
                                 sel.swaps.size(), sel.stats.candidates, sel.stats.victims,
                                 sel.stats.budget, sel.stats.deferred, heat_table_.round,
                                 active_lanes_hint, current_cov, new_cov, use_static_seats ? 1 : 0);
                    std::fflush(stderr);
                    return true;
                }
                const double elapsed = round_ms();
                ninfer::expert_route_adaptive_reset();
                ninfer::mutate_strata_heat_observation([&](auto& obs) {
                    obs.last_action = "install-failed";
                    obs.last_action_ms = now_ms;
                    obs.last_round_ms = elapsed;
                    obs.fallback_reason = "heat swap install failed; keeping current seats";
                });
                ninfer::note_expert_profile_metrics(
                    "profiled", current_cov, selection.baseline_coverage, candidate_coverage,
                    selection.low_windows,
                    "heat policy: swap install failed; keeping current seats");
                const bool region_changed = maintain_dynamic_prefetch(current_cov, next);
                heat_publish_infra();
                return region_changed;
            }
            // No applicable swap (or candidate coverage below the existing gate): keep the seats
            // and let the existing low-window / coverage-floor fallback decide whether to drop
            // the static plan. Coverage is the current resident set's coverage of this round's
            // heat, not the previous score file's.
            const std::uint32_t max_low_windows = static_cast<std::uint32_t>(
                env_u64("NINFER_EXPERT_PROFILE_LOW_WINDOWS", std::uint64_t{2}));
            std::uint32_t low_windows = selection.low_windows;
            const bool below_baseline = selection.baseline_coverage > 0.0 &&
                                        current_cov + 0.10 < selection.baseline_coverage &&
                                        candidate_coverage < min_coverage;
            if (current_cov < fallback_floor || below_baseline) {
                ++low_windows;
            } else {
                low_windows = 0;
            }
            if (current_cov < fallback_floor || low_windows >= max_low_windows) {
                if (host.static_seats()) host.disable_static_seats_runtime();
                refresh_streams();
                adaptive_profile_rows_.clear();
                ninfer::expert_route_adaptive_reset();
                ninfer::note_expert_profile_runtime_seat(
                    "dynamic://fallback", total, now_ms, bucket, "fallback_dynamic", current_cov,
                    0.0, candidate_coverage);
                const double elapsed = round_ms();
                ninfer::mutate_strata_heat_observation([&](auto& obs) {
                    obs.fallback = true;
                    obs.fallback_reason = "coverage below floor or low-window limit";
                    obs.last_action = "fallback";
                    obs.last_action_ms = now_ms;
                    obs.last_round_ms = elapsed;
                });
                (void)maintain_dynamic_prefetch(current_cov, next);
                heat_publish_infra();
                std::fprintf(stderr,
                             "[hot-set] heat policy fallback_dynamic: coverage=%.4f floor=%.2f "
                             "low_windows=%u\n",
                             current_cov, fallback_floor, low_windows);
                std::fflush(stderr);
                return true;
            }
            const std::string reason =
                sel.swaps.empty()
                    ? "heat policy: no eligible swaps (min_heat/hysteresis/cooldown/budget)"
                    : "heat policy: coverage gate held; keeping seats";
            ninfer::note_expert_profile_metrics(
                "profiled", current_cov, selection.baseline_coverage, candidate_coverage,
                low_windows, reason);
            ninfer::expert_route_adaptive_reset();
            const double elapsed = round_ms();
            ninfer::mutate_strata_heat_observation([&](auto& obs) {
                obs.last_action = sel.swaps.empty() ? "no-swap" : "coverage-gate";
                obs.last_action_ms = now_ms;
                obs.last_round_ms = elapsed;
                obs.fallback = false;
                obs.fallback_reason.clear();
            });
            const bool region_changed = maintain_dynamic_prefetch(current_cov, next);
            heat_publish_infra();
            return region_changed;
        }
        ninfer::mutate_strata_heat_observation([&](auto& obs) {
            obs.last_action = "geometry-fallback";
            obs.last_action_ms = now_ms;
            obs.fallback_reason = "heat policy skipped: " +
                                  (!heat_ready ? std::string("heat table not ready")
                                   : heat_table_.experts != experts
                                       ? std::string("heat table expert width mismatch")
                                   : !heat_uniform_banks ? ("non-uniform banks: " + heat_geometry_issue)
                                                         : heat_seat_issue);
        });
        std::fprintf(stderr, "[hot-set] heat policy geometry fallback: ready=%d uniform=%d "
                             "table_experts=%u experts=%u issue=%s\n",
                     heat_ready ? 1 : 0, heat_uniform_banks ? 1 : 0, heat_table_.experts, experts,
                     heat_seat_issue.c_str());
        std::fflush(stderr);
    }
    std::vector<float> current = adaptive_profile_rows_;
    if (current.size() != next.size()) {
        current.clear();
        if (!selection.profile.empty() && selection.profile.rfind("adaptive://", 0) != 0) {
            std::FILE* file = std::fopen(selection.profile.c_str(), "rb");
            if (file != nullptr) {
                std::fseek(file, 0, SEEK_END);
                const auto bytes = static_cast<std::size_t>(std::ftell(file));
                std::fseek(file, 0, SEEK_SET);
                const std::size_t floats = bytes / sizeof(float);
                current.resize(floats);
                if (floats != 0 &&
                    std::fread(current.data(), sizeof(float), floats, file) != floats) {
                    current.clear();
                }
                std::fclose(file);
            }
        }
    }
    if (current.size() != next.size()) {
        ninfer::expert_route_adaptive_reset();
        return false;
    }
    const double current_coverage = coverage_of(current);
    if (candidate_coverage >= min_coverage &&
        candidate_coverage >= current_coverage + required_gain) {
        bool rebuilt = false;
        if (use_static_seats) {
            rebuilt = host.plan_static_seat_lists_from_scores(next, experts);
            if (rebuilt) {
                refresh_streams();
                preload_complement();
            }
        } else {
            rebuilt = apply_dynamic_resident(next, held_by_bank);
        }
        if (!rebuilt) {
            ninfer::expert_route_adaptive_reset();
            return false;
        }
        adaptive_profile_rows_ = std::move(next);
        ninfer::expert_route_adaptive_reset();
        ninfer::note_expert_profile_runtime_seat(
            use_static_seats ? "adaptive://route-counts" : "adaptive://dynamic-resident",
            total, now_ms, bucket, "profiled",
            candidate_coverage, candidate_coverage, candidate_coverage);
        std::fprintf(stderr,
                     "[hot-set] profiled rebuild: %llu samples coverage %.4f -> %.4f\n",
                     static_cast<unsigned long long>(total), current_coverage,
                     candidate_coverage);
        std::fflush(stderr);
        return true;
    }
    const std::uint32_t max_low_windows = static_cast<std::uint32_t>(
        env_u64("NINFER_EXPERT_PROFILE_LOW_WINDOWS", std::uint64_t{2}));
    std::uint32_t low_windows = selection.low_windows;
    const bool below_baseline = selection.baseline_coverage > 0.0 &&
                                current_coverage + 0.10 < selection.baseline_coverage &&
                                candidate_coverage < min_coverage;
    if (current_coverage < fallback_floor || below_baseline) {
        ++low_windows;
    } else {
        low_windows = 0;
    }
    if (current_coverage < fallback_floor || low_windows >= max_low_windows) {
        if (host.static_seats()) host.disable_static_seats_runtime();
        refresh_streams();
        adaptive_profile_rows_.clear();
        ninfer::expert_route_adaptive_reset();
        ninfer::note_expert_profile_runtime_seat(
            "dynamic://fallback", total, now_ms, bucket, "fallback_dynamic",
            current_coverage, 0.0, candidate_coverage);
        std::fprintf(stderr,
                     "[hot-set] fallback_dynamic: coverage=%.4f floor=%.2f low_windows=%u\n",
                     current_coverage, fallback_floor, low_windows);
        std::fflush(stderr);
        return true;
    }
    ninfer::note_expert_profile_metrics(
        "profiled", current_coverage, selection.baseline_coverage, candidate_coverage,
        low_windows, "monitoring coverage; distribution stable");
    ninfer::expert_route_adaptive_reset();
    return false;
}

std::uint64_t ModelInstance::expert_pool_capacity() const noexcept {
    return expert_cache ? expert_cache->capacity_bytes() : 0;
}

std::uint64_t ModelInstance::expert_pool_limit() const noexcept {
    return expert_pool_limit_bytes_;
}

double ModelInstance::adaptive_pool_floor_mib() const noexcept {
    if (!expert_cache || !expert_host_residency) return 0.0;
    const auto selection = ninfer::expert_profile_selection();
    const auto& host = *expert_host_residency;
    const double current_mb = static_cast<double>(expert_pool_capacity() >> 20);
    if (selection.variant != "precision") {
        // A captured whole-step decode graph bakes the static host-leg seat plan and the device
        // expert-pool offsets into its node parameters.  Shrinking the pool after that point moves
        // held_by_bank, so the host complement no longer fits its static seats and the captured
        // bodies can no longer run.  When that geometry is actually in use, the seat plan is a
        // hard lower bound just like the adaptive precision floor below: keep the pool at its
        // current capacity and let the governor use its non-structural relief (retained caches,
        // QSA geometry, KV) instead of shrinking the pool out from under the graphs.
        const auto graph_feature_requested = [](const char* name) {
            const char* value = std::getenv(name);
            return value != nullptr && value[0] != '\0' && value[0] != '0';
        };
        const bool static_host_leg_graphs =
            program && program->has_captured_decode_graphs() &&
            graph_feature_requested("NINFER_HOST_LEG_GRAPH") &&
            graph_feature_requested("NINFER_STATIC_PLACEMENT") &&
            graph_feature_requested("NINFER_HOST_STATIC_SEATS") &&
            graph_feature_requested("NINFER_HOST_FULL_PIN") &&
            host.static_seats() && host.static_host_leg_feasible();
        if (static_host_leg_graphs) { return current_mb; }
        // All other generation variants (q4native, q4 e2, Qwen4Exp IQ3/e2/native) may have a
        // host tier whose preheated/static complement is sized from the pool seats. The old rule
        // returned `current_mb` here, which made the WDDM governor unable to shrink at all (live:
        // "capacity=14800 floor=14800 (adaptive seat geometry floor)"). The WDDM resize path now
        // goes through resize_expert_pool_with_static_replan: it rebuilds the seat list for the
        // new held_by_bank (or falls back to dynamic placement if the complement no longer fits).
        // Hand the floor back to the governor's own safety bound (wddm_pool_floor_mib, default
        // 1024 MiB). No static seats on the tier is the plain elastic resize case anyway.
        static const bool dynamic_static_replan = [] {
            const char* value = std::getenv("NINFER_WDDM_STATIC_REPLAN");
            return value == nullptr || value[0] == '\0' || value[0] != '0';
        }();
        if (!dynamic_static_replan) { return current_mb; }
        return 0.0;
    }
    if (!selection.adaptive) return 0.0;
    const std::uint32_t banks = host.static_profile_bank_count();
    const std::uint32_t count = host.static_profile_expert_count(0);
    if (banks == 0 || count == 0) return 0.0;
    const std::uint32_t window_per_bank = host.routed_capacity() / banks;
    if (window_per_bank >= count) return 0.0;
    // Two experts of margin: the MiB->per-bank rounding can land one held expert below the
    // nominal window boundary, after which the next governor pass must not shrink any further.
    const std::uint32_t need_held = count - window_per_bank + 2;
    const std::uint32_t current_held = expert_cache->resident_capacity(0);
    if (current_held <= need_held) return current_mb;
    return current_mb * static_cast<double>(need_held) /
           static_cast<double>(current_held);
}

std::uint32_t ModelInstance::resize_kv_capacity(std::uint32_t target_pages) {
    if (!program) { return 0; }
    const auto after = program->resize_kv_capacity(target_pages);
    if (const char* debug = std::getenv("NINFER_KV_DEBUG"); debug != nullptr && *debug) {
        std::fprintf(stderr, "[kv-pool] capacity -> %u page(s) (target %u)\n", after,
                     target_pages);
        std::fflush(stderr);
    }
    return after;
}

// T131: the control plane's freeze half. One policy for every bank, because the placement of a
// bank is per-bank: applying it to bank 0 alone would leave the other layers on their startup
// values and the console would show a policy only one fortieth of the model obeys.
void ModelInstance::set_expert_freeze_policy(std::uint32_t freeze_after,
                                             std::uint32_t reselect_after,
                                             bool thaw_on_request) {
    models::text_arch::execution::ExpertStream::FreezePolicy policy;
    policy.freeze_after    = freeze_after;
    policy.reselect_after  = reselect_after;
    policy.thaw_on_request = thaw_on_request;
    for (auto* stream : expert_streams) {
        if (stream != nullptr) { stream->set_freeze_policy(policy); }
    }
    if (!expert_streams.empty()) {
        std::fprintf(stderr,
                     "[ctl] freeze policy: freeze_after=%u reselect_after=%u thaw_on_request=%d "
                     "banks=%zu\n",
                     freeze_after, reselect_after, int(thaw_on_request), expert_streams.size());
        std::fflush(stderr);
    }
}

bool ModelInstance::expert_freeze_armed() const noexcept {
    return std::any_of(expert_streams.begin(), expert_streams.end(),
                       [](const models::text_arch::execution::ExpertStream* stream) {
                           return stream != nullptr && stream->freeze_armed();
                       });
}

bool ModelInstance::expert_frozen() const noexcept {
    return std::any_of(expert_streams.begin(), expert_streams.end(),
                       [](const models::text_arch::execution::ExpertStream* stream) {
                           return stream != nullptr && stream->frozen();
                       });
}

namespace {

// port (sm_89): the KV storage the run will actually use.
//
// The perplexity app defaults to fp8 because the low-bit routes are what it measures, and a Qwen4Exp
// artifact runs its indexed layers through qsa_sparse_gqa, whose low-bit profiles are still behind
// NINFER_QSA_SPARSE_GQA_QUANT_KV on this port. The default therefore used to end at
//   "error: qsa_sparse_gqa: invalid cache storage (NINFER_QSA_SPARSE_GQA_QUANT_KV)"
// after the run had already printed the storage it was going to use. BF16 is the one profile this
// port has qualified, so that is what an inadmissible request becomes - printed with the reason, and
// only for a model that has QSA layers (no QSA layer, no QSA storage constraint). The knob is still
// the way to ask for a low-bit run, so an operator who sets it is not overruled by this.
void resolve_kv_storage(EngineOptions& options, const models::text_arch::TextConfig& text) {
    if (text.indexed_attention_layers == 0) { return; }
    if (models::qsa::qsa_kv_storage_admitted(options.kv_cache)) { return; }
    const auto requested = options.kv_cache;
    options.kv_cache     = KvCacheStorage::BFloat16;
    std::fprintf(stderr,
                 "[kv] this artifact's indexed layers do not admit '%s' on this port "
                 "(NINFER_QSA_SPARSE_GQA_QUANT_KV=0 pins bf16; unset admits every implemented "
                 "storage); using bf16 for this run\n",
                 models::qsa::qsa_kv_storage_name(requested));
    std::fflush(stderr);
}

// port (sm_89): whether a budget for the routed experts was NAMED. Unset is the controller's
// decision; "0" is a named budget (it asks for the weights resident), and so is any MiB value or
// "auto" - normalize_engine_options has already turned those into expert_cache_bytes.
[[nodiscard]] bool expert_budget_unnamed(const EngineOptions& options) noexcept {
    if (options.expert_cache_bytes != 0) { return false; }
    const char* value = std::getenv("NINFER_EXPERT_CACHE_MB");
    return value == nullptr || *value == '\0';
}

// The resident weight plan is priced before a byte is allocated (materializer.cpp), so "will it fit"
// is answerable here instead of by a cudaMalloc failure halfway through the upload. The startup
// allowance is the caller's own figure; the KV arena is NOT subtracted because it is planned from
// what is left AFTER the weights, and a plan that leaves too little for it is the existing
// "Engine runtime reservation requires ..." fallback's case, not this one.
[[nodiscard]] bool resident_plan_fits(std::uint64_t plan_bytes, std::size_t free_bytes,
                                      std::size_t headroom_bytes) noexcept {
    return plan_bytes <= free_bytes && free_bytes - plan_bytes >= headroom_bytes;
}

// port (sm_89): the released Qwen4 decode recipe as the family default. A bare
// `ninfer <artifact>` run used to need a whole NINFER_* block to reach the documented
// numbers; these are the flags the decode campaign measured (static placement, the
// mapped host tier, static seats, the one-window graph, the 8-turn upload ring, the
// 64-row MoE block, the low-fill workers). NINFER_FAMILY_DEFAULTS=0 restores the old
// "everything off" behaviour so an A/B can still be run from one binary.
bool set_env_default(const char* name, const char* value) {
    if (std::getenv(name) != nullptr) { return false; }
#if defined(_WIN32)
    _putenv_s(name, value);
#else
    setenv(name, value, 0);
#endif
    return true;
}

std::string discover_expert_profile(const std::filesystem::path& artifact) {
    std::error_code ec;
    const auto dir = artifact.parent_path();
    const std::filesystem::path candidates[] = {
        dir / "expert-profile.bin",
        dir / (artifact.stem().string() + ".profile.bin"),
        dir / "profile.bin",
        dir / "profile_long.bin",
    };
    for (const auto& candidate : candidates) {
        if (std::filesystem::is_regular_file(candidate, ec) && !ec) { return candidate.string(); }
        ec.clear();
    }
    return {};
}

// The routed experts of a K-quant (GGML block) artifact are the one family whose prefill needs the
// host-leg recipe: grouped prefill with the route-inner MMA16 kernels decodes each expert's K-quant
// row once and is 7.6x faster than the token path on the 4K prompt (measured 728.9 -> 5,577.9 tok/s,
// bench pp4096, audit 200/201). Until now that recipe required NINFER_HOST_LEG_PREFILL to be set by
// hand; the artifacts whose experts are groupwise int8 already run resident at 11.3k and must keep
// the default they have. The artifact's tensor formats answer which one this is.
// NOTE: Qwen4Exp/Flash-Next also answers true here because it carries ggml_q4_k/q5_k/q6_k in its
// shared expert and attention projections, although its routed experts are IQ2/IQ3/IQ4. That is
// fine for the placement recipe (static placement + mapped tier alias are shared), but the
// host-leg prefill recipe is gated to the Qwen4-35B family below.
bool artifact_has_ggml_expert_banks(const artifact::Reader& reader,
                                   const models::text_arch::TextConfig& text) noexcept {
    const auto* moe = std::get_if<models::text_arch::MoeConfig>(&text.ffn);
    if (moe == nullptr || moe->num_experts == 0) { return false; }
    for (const auto& object : reader.directory().objects) {
        const auto* tensor = std::get_if<artifact::TensorObject>(&object);
        if (tensor == nullptr) { continue; }
        if (tensor->format == "ggml_q4_k" || tensor->format == "ggml_q5_k" ||
            tensor->format == "ggml_q6_k") {
            return true;
        }
    }
    return false;
}

// Model facts for the family expert-budget default: the routed expert banks the text component
// binds, measured in the artifact's actual per-format bytes. The names mirror bind_moe(): a fused
// bank is `text/layers/<L>/moe/experts/{gate,up,down}` bound to one whole object; a per-expert
// object layout uses nested `.../experts/<e>/<role>` bindings and returns before the budget
// default is chosen. Optional MTP banks (mtp/... /moe/experts/...) are not part of the text
// routed set; the engine already prices them separately when a draft backend loads them.
// Returns false on anything unexpected so the caller leaves the existing framework default alone
// rather than guessing a budget from a partial walk.
[[nodiscard]] bool routed_expert_budget_facts(
    const artifact::Reader& reader, const models::text_arch::TextConfig& text,
    ninfer::runtime::RoutedExpertBudgetFacts& out) noexcept {
    try {
        const auto* moe = std::get_if<models::text_arch::MoeConfig>(&text.ffn);
        if (moe == nullptr || moe->num_experts == 0) { return false; }
        const auto& directory = reader.directory();
        std::set<std::size_t> seen;
        ninfer::runtime::RoutedExpertBudgetFacts facts{};
        facts.experts_per_bank = moe->num_experts;
        for (const auto& [name, binding] : directory.bindings) {
            if (name.rfind("text/", 0) != 0) { continue; }
            const auto marker = name.find("/experts/");
            if (marker == std::string::npos) { continue; }
            const auto role = name.substr(marker + 9);
            if (role != "gate" && role != "up" && role != "down") { continue; }
            if (!binding.whole_object || binding.parts.size() != 1) { continue; }
            const auto handle = binding.parts.front().object;
            if (!seen.insert(handle.index).second) { continue; }
            const auto& object = directory.object(handle);
            const auto* tensor  = std::get_if<artifact::TensorObject>(&object);
            if (tensor == nullptr || tensor->bytes == 0) { continue; }
            facts.expert_bytes += tensor->bytes;
            facts.banks += 1;
            const auto experts = static_cast<std::uint64_t>(facts.experts_per_bank);
            const auto slot    = (tensor->bytes + experts - 1) / experts;
            facts.slot_bytes   = std::max(facts.slot_bytes, slot);
        }
        if (facts.expert_bytes == 0 || facts.slot_bytes == 0 || facts.banks == 0) {
            return false;
        }
        out = facts;
        return true;
    } catch (...) {
        return false;
    }
}

// Streamed-QSA automatic profile for both the default 262k ceiling and the opt-in 1m ceiling
// (NINFER_QSA_VISIBLE_TOKENS). The controller decides whether the scene uses streamed storage
// (auto: from 128k, stable: from 262k, performance: from 64k; NINFER_QSA_STREAMED overrides),
// then the proven combination becomes the default instead of requiring six more flags:
//   int8 index keys + coarse superblock screen + host tier; leaf keys on mapped host for
//   multi-concurrency (>=4 lanes) where the device index plane does not fit; the existing
//   4-image auto default plus 8192 slots at 8 lanes leave room for prefix reuse.
//   Any explicit NINFER_QSA_* value still wins.
// This is shared by the fused-expert families and the per-expert native artifacts (e2/e2v5/native
// full): the per-expert family skips the resident-expert defaults, but the streamed-QSA host tier
// is a KV capability (VRAM -> host RAM with page-in), not a resident-expert tuning, and every
// artifact must get it at long context. Explicit env still wins on all paths.
void apply_qsa_streamed_profile_defaults(EngineOptions& options) {
    // Loop adapter (T>=2): every extra pass rebinds its own QSA table row (pass * max_concurrency),
    // which the legacy paged layout has no table for (load exits with "QSA table row count is not
    // divisible by the pass count"). A configured loop adapter therefore turns the streamed-QSA
    // scene on below the usual context thresholds, so a small-context loop run works without a
    // second env switch. Only NINFER_LOOP_ADAPTER arms this; stock scenes are untouched, and an
    // explicit NINFER_QSA_STREAMED=0/1 still wins.
    // The streamed-QSA fork only has bf16 and rk4v4 storage; for other KV dtypes (e.g. the
    // 24-id/PPL fp8 gate) auto-loading the loop adapter must not force this default or the stock
    // T=1 path fails at startup ("streamed fork supports only bf16 and rk4v4"). Such a scene
    // can still run T1; a later tN switch needs a supported KV dtype.
    const bool loop_adapter_requested = [] {
        const char* const value = std::getenv("NINFER_LOOP_ADAPTER");
        return value != nullptr && *value != '\0';
    }();
    const bool loop_streamed_kv =
        options.kv_cache == KvCacheStorage::BFloat16 ||
        options.kv_cache == KvCacheStorage::RotatedInt8KeyInt4ValueGroup64;
    if (loop_adapter_requested && loop_streamed_kv && qsa_streamed_env_override() < 0) {
        set_env_default("NINFER_QSA_STREAMED", "1");
    }
    const bool qsa_stream_profile =
        qsa_streamed_enabled(controller_mode(), options.max_context);
    if (!qsa_stream_profile) { return; }
    // Small-context loop scenes below four lanes have no explicit QSA slot default. The loop
    // table rows double n_blocks: at C2 / 4K the runtime default is 16384 slots (1536 MiB),
    // while a single lane at the same context already uses 8192 (768 MiB). With two lanes the
    // doubled QSA state plus KV/StateImage leaves only ~4.1 GiB free after startup; WDDM graph
    // capture then stalls the seat-upload worker inside a CUDA API call and the engine never
    // finishes its startup warmup. The idle governor already targets 8192 slots, so start there
    // for small-context C1/C2 loop scenes and let memory pressure resize down further if needed.
    // Explicit NINFER_QSA_STREAM_SLOTS still wins; larger contexts keep the 32768 pool default.
    if (loop_adapter_requested && loop_streamed_kv &&
        options.max_concurrency <= 2 && options.max_context <= 8192U &&
        std::getenv("NINFER_QSA_STREAM_SLOTS") == nullptr) {
        if (set_env_default("NINFER_QSA_STREAM_SLOTS", "8192")) {
            set_env_default("NINFER_QSA_STREAM_SLOTS_DEFAULTED", "1");
        }
        std::fprintf(stderr,
                     "[defaults] loop small-context C%u/%uK: QSA stream slots -> 8192 "
                     "(startup headroom; NINFER_QSA_STREAM_SLOTS env wins)\n",
                     options.max_concurrency,
                     (options.max_context + 1023U) / 1024U);
        std::fflush(stderr);
    }
    // Leave KvCapacityMode::Automatic intact. The old override set an explicit
    // max_concurrency*max_context here, which bypassed the automatic planner and its
    // kv_sizing_headroom_mib (default 1 GiB). At the vision+mtp console config that produced
    // [kv-tier] REFUSED on the honest budget, free_after_mib=0.0, and a request stuck in
    // materializing for minutes. Automatic lets plan_context_capacity subtract the headroom
    // and choose the largest capacity that fits, so loading keeps ~1 GiB of device headroom.
    // A max_context above the 262k default is exactly the opt-in 1m scene: let the compiled
    // visible-token envelope follow it automatically instead of requiring another env flag.
    if (options.max_context > 262144U &&
        std::getenv("NINFER_QSA_VISIBLE_TOKENS") == nullptr) {
        const std::uint32_t ceiling =
            std::min<std::uint32_t>(options.max_context, 1048576U);
        set_env_default("NINFER_QSA_VISIBLE_TOKENS", std::to_string(ceiling).c_str());
    }
    set_env_default("NINFER_QSA_HOST_TIER", "1");
    bool q8 = std::getenv("NINFER_QSA_INDEX_Q8") != nullptr;
    const bool q4 = std::getenv("NINFER_QSA_INDEX_Q4") != nullptr;
    const bool fp8 = std::getenv("NINFER_QSA_INDEX_FP8") != nullptr;
    if (!q8 && !q4 && !fp8) {
        set_env_default("NINFER_QSA_INDEX_Q8", "1");
        q8 = true;
    }
    if (q8 && !q4 && !fp8) set_env_default("NINFER_QSA_INDEX_COARSE", "1");
    if (q8 && !q4 && !fp8 && options.max_concurrency >= 4)
        set_env_default("NINFER_QSA_INDEX_LEAF_HOST", "1");
    // 1m geometry (2026-12-17): the coarse superblock index plane is ~660 MiB of Device memory
    // at max_context > 262144. Measured on the 8-lane, 1M scene: startup free_after = 0.0 and
    // the streamed sparse-GQA kernel flips into a 10-100x slow state (one pass 2.9 ms on one
    // layer, 160 ms on the next; power 102 W vs 290 W); 512k/262k (free 347/646) stay fast,
    // and holding 300 MiB from another process at 512k reproduces the slow state (free -> 0),
    // releasing it restores the fast window. Moving the coarse plane to mapped pinned host
    // memory raises free_after to ~458 MiB (no vision) and removes the slow state (8/8 runs);
    // under vision it leaves ~252 MiB, so the 1m vision scene also drops Device StateImages
    // to 2 (~386 MiB free, 6/6 runs fast). Explicit env still wins.
    if (options.max_context > 262144U && q8 && !q4 && !fp8)
        set_env_default("NINFER_QSA_INDEX_COARSE_HOST", "1");
    // 8-lane 1m: 32768 slots left the card at ~0 free bytes (WDDM slow regime), and 16384
    // still ran out during prefix-reuse sessions (prefix contexts hold extra Device memory).
    // 8192 slots + 4 state images leave ~715 MiB free and passed 40 waves with prefix reuse
    // on (320 requests) and 20 waves with it off, so prefer them unless the operator named
    // either count.
    // c4 262k vision (console default, measured 2026-12-17 16:05): without this the runtime
    // default n_slots = min(n_blocks, 32768) = 32768 at 262k = 680 MiB of slot storage;
    // together with 4 StateImages the process started at free_after 0.0 and ran in the
    // 10-100x slow window (prefill 409 tok/s, 102 W, hang lines). The c>=8 scenes already
    // used these caps; apply them to every streamed auto profile (c1/c2 keep the large
    // pool default below four lanes).
    // 2026-12-17 16:34: vision + c4 with 4096 slots made a 100k-context decode verify
    // (13 columns) overflow the resolver ("QSA demand resolver overflow even at a 64-query
    // group", HTTP 500 after ~2 min of generation; 13 queries x 512 selected blocks can be
    // up to 6656 > 4096). c4..7 get 8192; c>=8 vision keeps the 4096 profile that was
    // validated for the 1m silhouette (free_after 446 MiB there).
    // 2026-12-26: the validated q4native C4/262k scene instead takes its measured 16K knee
    // (16384 in Auto/Performance/Stable) from controller_recipe_qsa_stream_slots_default();
    // every other tier, context and variant keeps the 8192/4096 caps below.
    // task-56: the q4native C8 262k vision true-8 auto-safe near scene (state_images=8, EC12800)
    // takes its own measured 16K knee (controller_recipe_c8_qsa_stream_slots_default). An
    // operator state-slot override below 8 no longer opts out of that knee: the first prefill
    // still runs at 16384/32768 and the state-profile small-band growth later raises it to
    // 32768/131072. Its low, full, non-vision and other-context forms keep the 4096/8192/auto
    // logic below.
    // The 32768-block host-tier window is owned by qsa_host_tier_policy and is unchanged.
    {
        const auto recipe = ninfer::controller_recipe_startup();
        const std::uint32_t effective_state_slots =
            models::text_arch::detail::device_state_image_slots(options.max_concurrency);
        // task-102/R5: unified q4native 262k QSA slot default for every ladder concurrency.
        // C3/C4 -> 16384; C5..C7 -> vision 16384 / non-vision 8192; C8 keeps the task-56 rule
        // (near vision -> 16384 even with an operator state-slot override below 8, else vision
        // 4096 / non-vision 8192). Returns 0 outside the applied recipe; the legacy c>=4 fallback
        // below is then byte-for-byte unchanged.
        const std::uint32_t q4_default =
            ninfer::controller_recipe_q4native_stream_slots_default(
                recipe, options.max_concurrency, options.max_context, options.enable_vision,
                effective_state_slots);
        if (options.max_concurrency >= 4) {
            const bool vision_large_team = options.enable_vision && options.max_concurrency >= 8;
            const std::uint32_t qsa_slots =
                q4_default != 0U ? q4_default : (vision_large_team ? 4096U : 8192U);
            if (q4_default != 0U) {
                std::fprintf(stderr,
                             "[defaults] q4native C%u/262k %s%s: QSA stream slots -> %u "
                             "(task-102/R5 ladder%s; NINFER_QSA_STREAM_SLOTS env wins)\n",
                             options.max_concurrency,
                             controller_mode_name(controller_mode()),
                             options.enable_vision ? "/vision" : "/nonvision", qsa_slots,
                             (options.max_concurrency == 8U && qsa_slots == 16384U)
                                 ? " / task-56 16K knee"
                                 : "");
                std::fflush(stderr);
            }
            if (set_env_default("NINFER_QSA_STREAM_SLOTS", std::to_string(qsa_slots).c_str())) {
                set_env_default("NINFER_QSA_STREAM_SLOTS_DEFAULTED", "1");
            }
        } else if (options.max_concurrency == 3 && q4_default != 0U) {
            std::fprintf(stderr,
                         "[defaults] q4native C3/262k %s: QSA stream slots -> %u "
                         "(task-102/R5 C4 16K knee; NINFER_QSA_STREAM_SLOTS env wins)\n",
                         controller_mode_name(controller_mode()), q4_default);
            std::fflush(stderr);
            if (set_env_default("NINFER_QSA_STREAM_SLOTS", std::to_string(q4_default).c_str())) {
                set_env_default("NINFER_QSA_STREAM_SLOTS_DEFAULTED", "1");
            }
        }
    }
    // At the 1m ceiling vision leaves ~252 MiB free even with the coarse plane on host
    // (borderline: 2 fast runs, 1 slow). Two Device StateImages raise it to ~386 MiB but
    // 1 of 4 runs still showed an 88 ms gqa; one Device StateImage leaves ~447 MiB and
    // 4/4 runs stayed fast (max gqa 4.6-4.8 ms).
    //
    // 2026-12-17 22:xx (after a reboot): the console scene MAX_CONTEXT=262144,
    // max_concurrency=4, vision also needs the single-image profile. With the auto default
    // 4 images (state_images=299565056) it timed out 5/5 at 95,594 prompt tokens: the
    // sparse_gqa_mma_kernel pass at visible=47104 jumped from 58.7 ms (fast run) to
    // 680.7 ms odd avg 155 ms and stayed 310-326 ms, then throughput 409 tok/s.
    // With STATE_IMAGE_DEVICE_SLOTS=1 (state_images=74891264) 4/4 runs finished in
    // 35.5-48.8 s; SI=1 alone (no coarse-host) was fast 35.5 s, while coarse-host alone
    // with the default 4 images was slow (60 s timeout) -> the image count is the cause.
    // Keep 4 below the streamed/262k scene; use 1 for vision at >=262144 and c>=4.
    // The user's console now starts without --vision (config lost on reboot): the
    // 262k/c4 no-vision scene also benefits from the same 1-image profile (measured
    // 49.1 s vs 50.5 s with 4; the slow state was observed after reboot at 4).
    // Apply 1 to every streamed >=262144 c>=4 profile, vision or not.
    if (options.max_concurrency >= 4 && options.max_context >= 262144U)
        set_env_default("NINFER_STATE_IMAGE_DEVICE_SLOTS", "1");
    else if (options.enable_vision && options.max_concurrency >= 8)
        set_env_default("NINFER_STATE_IMAGE_DEVICE_SLOTS", "4");
    if (options.enable_vision) {
        // At the 1m ceiling the vision encode workspace is planned for 16k merged tokens
        // (~430 MiB more than the text plan). Cap the planned item to 4096 merged tokens in
        // the streamed scene so vision stays enabled while the c8 footprint keeps headroom;
        // larger image items are rejected by request planning.
        set_env_default("NINFER_VISION_MAX_MERGED_TOKENS", "4096");
        if (options.max_concurrency > 4) {
            // c is the configured maximum (buffers/state images sized for it); a memory-tight
            // vision scene runs at four active lanes through the controller's admission gate.
            // Excess requests stay queued in pending until a lane below the limit is free.
            set_env_default("NINFER_CONTROLLER_ACTIVE_CONCURRENCY", "4");
        }
    }
    // Streamed QSA stores the real QSA KV in its own host tier; the legacy paged-KV plane is only
    // a tiny 64-token page plane (2560 B/page at rk4v4: 8 x 262k is ~80 MiB, 8 x 1M is ~366 MiB).
    // The automatic lane heuristic (32k tokens for every lane beyond the first) was measured for
    // the dense KV scene and would cap a C8/1M streamed deployment at ~1.28M aggregate tokens even
    // though its QSA host tier allocates the full 8 x 1M geometry. When the controller-selected
    // streamed QSA profile is active, let automatic capacity cover max_context for every lane, so
    // C8+1M no longer needs the operator-only NINFER_KV_AUTO_LANE_TOKENS=1048576 env. Explicit
    // capacity, explicit env, and non-streamed dense scenes keep their previous sizing.
    const char* const auto_lane_env = std::getenv("NINFER_KV_AUTO_LANE_TOKENS");
    if (options.kv_capacity.mode == KvCapacityMode::Automatic && options.max_concurrency > 1 &&
        (auto_lane_env == nullptr || *auto_lane_env == '\0')) {
        set_env_default("NINFER_KV_AUTO_LANE_TOKENS", "max");
        std::fprintf(stderr,
                     "[defaults] streamed QSA auto KV: per-extra-lane budget -> full max_context "
                     "(%u tokens; explicit NINFER_KV_AUTO_LANE_TOKENS wins)\n",
                     options.max_context);
        std::fflush(stderr);
    }
}

void apply_family_decode_defaults(EngineOptions& options,
                                  const models::text_arch::TextConfig& text,
                                  const std::filesystem::path& artifact,
                                  const artifact::Reader& reader,
                                  bool ggml_expert_banks, bool per_expert_objects = false,
                                  ninfer::runtime::ExpertBudgetDefault* budget_out = nullptr) {
    if (budget_out != nullptr) { *budget_out = {}; }
    if (const char* off = std::getenv("NINFER_FAMILY_DEFAULTS"); off != nullptr && off[0] == '0') {
        return;
    }
    // A loaded loop runtime multiplies every Device StateImage by its planned pass capacity. For
    // dense models without expert banks (Qwen3.8-27B: 153,954,304 B per image) the Auto default of
    // four snapshot images made C4 T4 request 5.24 GB against 4.90 GB available and fail startup.
    // One physical image keeps the active row resident and moves idle/checkpoint replicas through
    // the Host arena; this runs before the Qwen4-only family defaults and any explicit env wins.
    if (options.max_concurrency > 1 && !ggml_expert_banks &&
        std::getenv("NINFER_STATE_IMAGE_DEVICE_SLOTS") == nullptr) {
        const char* loop_path = std::getenv("NINFER_LOOP_ADAPTER");
        if (loop_path != nullptr && *loop_path != '\0') {
            set_env_default("NINFER_STATE_IMAGE_DEVICE_SLOTS", "1");
        }
    }
    const auto family = text.architecture;
    if (family != models::Architecture::Qwen4Exp && family != models::Architecture::Qwen4_35B) { return; }
    if (per_expert_objects) {
        // Native e2 (one q4_g64/q5_g64 object per expert per bank) is a streaming artifact, not the
        // fused resident-expert q4native line these defaults were measured for. The resident
        // profile's static-placement pivot preloads the whole pool from the artifact while holding
        // the host complement and the first prefill dies "every slot is in flight"; its chunk-2048
        // concurrency clamp also drops the e2 prefill from ~1.7k to ~0.7k tok/s. Keep standard
        // framework defaults for e2 and let the family defaults apply only to ggml/fused banks.
        std::fprintf(stderr,
                     "[defaults] family=Qwen4ExpForCausalLM: per-expert native experts (e2); "
                     "resident-expert family defaults skipped (native e2 streams the complement).\n");
        std::fflush(stderr);
        // The resident-expert defaults stay skipped, but the streamed-QSA host tier is a KV
        // overflow capability and must be there for per-expert artifacts too: apply the same
        // auto profile (host tier, Q8 + coarse index, slot/state-image caps) the fused artifacts
        // get. The controller-mode/max_context policy and an explicit NINFER_QSA_STREAMED=0/1
        // (and every other explicit NINFER_QSA_*) still win.
        apply_qsa_streamed_profile_defaults(options);
        // Per-expert native artifacts (q4 e2 / Q4X e2 v5 / Q4X native) return before the fused
        // route-profile policy below. Give them the same controller state-machine identity and
        // dynamic-resident candidate state; no static seat plan is installed for this family.
        {
            using namespace ninfer;
            ExpertProfileSelection selection;
            selection.variant = controller_recipe_variant_name(
                controller_recipe_variant_from_artifact(artifact.filename().string()));
            selection.kv_dtype = expert_profile_kv_name(options.kv_cache);
            selection.mode = controller_mode_name(controller_mode());
            const bool adaptive_explicit =
                std::getenv("NINFER_EXPERT_PROFILE_ADAPTIVE") != nullptr;
            const bool adaptive_explicit_off =
                adaptive_explicit && std::strcmp(std::getenv("NINFER_EXPERT_PROFILE_ADAPTIVE"), "0") == 0;
            const char* policy_env = std::getenv("NINFER_EXPERT_PROFILE_POLICY");
            const char* named = std::getenv("NINFER_EXPERT_PROFILE");
            const bool policy_off =
                policy_env != nullptr && std::strcmp(policy_env, "off") == 0;
            selection.env_locked =
                (named != nullptr && *named != '\0') ||
                (policy_env != nullptr && *policy_env != '\0') || adaptive_explicit;
            if (selection.env_locked) {
                selection.env_lock_reason =
                    (named != nullptr && *named != '\0') ? "NINFER_EXPERT_PROFILE"
                    : (policy_env != nullptr && *policy_env != '\0')
                        ? "NINFER_EXPERT_PROFILE_POLICY"
                        : "NINFER_EXPERT_PROFILE_ADAPTIVE";
            }
            // Do not materialise the default into the environment: apply_family_decode_defaults is
            // called more than once, and a defaulted env var would look like an operator lock on
            // the second call (q4native hot_set returned 409 on every POST at maxctx8192).
            const auto heat_cfg = ninfer::heat_policy::config_from_env();
            const bool heat_auto_seed = heat_cfg.enabled && !policy_off && !adaptive_explicit_off;
            selection.adaptive =
                adaptive_explicit
                    ? (std::strcmp(std::getenv("NINFER_EXPERT_PROFILE_ADAPTIVE"), "0") != 0)
                    : ((!selection.env_locked && !policy_off) ||
                       ((named != nullptr && *named != '\0') && heat_auto_seed));
            if (named != nullptr && *named != '\0') {
                selection.profile = named;
                selection.policy = "fixed-env";
                if (selection.adaptive) {
                    selection.phase = "profiled";
                    selection.reason = "explicit NINFER_EXPERT_PROFILE seed; controller heat policy active";
                } else {
                    selection.phase = "fixed";
                    selection.reason = "explicit NINFER_EXPERT_PROFILE wins";
                }
            } else if (policy_off || !selection.adaptive) {
                selection.policy = policy_off ? "off" : "disabled";
                selection.phase = "fixed";
                selection.reason = policy_off ? "NINFER_EXPERT_PROFILE_POLICY=off"
                                              : "NINFER_EXPERT_PROFILE_ADAPTIVE=0";
            } else {
                selection.policy = "dynamic";
                selection.phase = "bootstrap";
                selection.reason = "per-expert dynamic hot-set bootstrap placement";
            }
            std::error_code ec;
            const auto root = std::filesystem::path(artifact).parent_path();
            selection.profile_base_dir = root.string();
            const auto pdir = root / "profiles";
            if (std::filesystem::is_directory(pdir, ec) && !ec) {
                std::vector<std::string> names;
                for (const auto& entry : std::filesystem::directory_iterator(pdir, ec)) {
                    if (ec) break;
                    if (!entry.is_regular_file(ec) || ec) continue;
                    if (entry.path().extension() != ".bin") continue;
                    names.push_back("profiles/" + entry.path().filename().string());
                }
                std::sort(names.begin(), names.end());
                selection.available_profiles.insert(selection.available_profiles.end(),
                                                    names.begin(), names.end());
            }
            if (std::filesystem::is_regular_file(root / "expert-profile.bin", ec) && !ec) {
                selection.available_profiles.push_back("expert-profile.bin");
            }
            selection.key = selection.variant + "/" + selection.bucket + "/" +
                            selection.kv_dtype + "/" + selection.mode + "/" + selection.profile;
            note_expert_profile_selection(selection);
            expert_route_adaptive_enable(selection.adaptive);
        }
        return;
    }

    const auto fam_variant = ninfer::controller_recipe_variant_from_artifact(
        artifact.filename().string());
    const bool q4x_dynamic_scene =
        family == models::Architecture::Qwen4Exp &&
        (fam_variant == ninfer::ControllerRecipeVariant::Qwen4ExpE2 ||
         fam_variant == ninfer::ControllerRecipeVariant::Qwen4ExpNative);
    if (q4x_dynamic_scene) {
        // Native/e2v5 long-context scenes cannot hold an exact static partition: host tier is a
        // lazy pageable dynamic window, no whole-block pin, no static placement. QSA host tier is
        // independent of static placement.
        set_env_default("NINFER_EXPERT_HOST_MODE", "pageable");
    }
    // Static placement + mapped tier alias are the GGML/host-leg resident recipe (precision and
    // Flash-Next). A native e2 (per-expert q4_g64/q5_g64 objects) artifact must NOT pivot its
    // device pool at startup: its host tier is the complement (not a mapped staging arena), and
    // the first-start pivot preloads every pool expert from the artifact while every host slot is
    // held, which makes the first prefill fail with "every slot is in flight". Scope these two
    // defaults to ggml_expert_banks; carry the rest of the family defaults for both encodings.
    if (ggml_expert_banks && !q4x_dynamic_scene) {
        set_env_default("NINFER_STATIC_PLACEMENT", "1");
        set_env_default("NINFER_TIER_ALIAS", "1");
    }
    if (ggml_expert_banks && family == models::Architecture::Qwen4Exp) {
        // The 12-09 Qwen4Exp recipe published the tier's Device alias (the host tier was a mapped
        // pinned block) but kept the host-leg prefill form off. The pinned-prefix allocator now
        // withholds the alias unless the full block is requested; without it the first decode's
        // host-leg pivot cannot run and the static seat plan falls back to the slow dynamic path.
        // NINFER_HOST_FULL_PIN restores the measured mapped arena without enabling the freeze /
        // prefill recipe that only the Qwen4-35B host-leg form should use. The legacy marker is
        // read by the seat partition and by the host tier's missing-seat fallback, both strictly
        // for this family; Qwen4-35B/q4native defaults and outcomes stay identical.
        if (!q4x_dynamic_scene) {
            set_env_default("NINFER_HOST_FULL_PIN", "1");
            set_env_default("NINFER_QWEN4EXP_LEGACY_STATIC_SEATS", "1");
        } else {
            // Native/e2v5 host complements exceed host slot capacity at long context: a
            // whole-block pin would reserve ~29.7GiB for a partition that cannot be static.
            // Use the same-grant pageable block and dynamic window placement (QSA host tier is
            // independent of static placement; task-17/task-18 proven).
            set_env_default("NINFER_EXPERT_HOST_MODE", "pageable");
        }
        // Audit 247 (4K prefill, Flash-Next, final2 exe): the per-layer ensure_split host span is
        // mostly work that does not change a decision.
        //  - NINFER_ENSURE_SKIP_RESID: the 40500-route x 3-run residency STATISTICS loop (only the
        //    [host]/[spl] report reads it; the covered check below it still scans every route) -
        //    measured ~1.0 ms/layer of the `resid` bucket.
        //  - NINFER_PREFILL_FAST_SET(_STATIC): build the upload key list from the already-deduped
        //    distinct set (distinct x runs) instead of pushing 3 x 40500 route values, sorting 121k
        //    keys and uniquing them. Same set and order (route first-occurrence, capped like the
        //    generic loop); `set` 0.65 ms + the required_ build (inside `fill`) 2.49 ms -> ~0.04 ms.
        // A/B on the frozen final2 exe, 4K prompt max-new1, interleaved: base 1980/2010/1920/2000,
        // knobs 2100/2080/1980/2080 tok/s (4/4 pairs positive, mean +4.2%); [spl] set+fill
        // ~3.2 ms -> ~0.1 ms/layer. Qwen4-35B is untouched (scoped to this family + ggml banks).
        set_env_default("NINFER_ENSURE_SKIP_RESID", "1");
        set_env_default("NINFER_PREFILL_FAST_SET", "1");
        set_env_default("NINFER_PREFILL_FAST_SET_STATIC", "1");
        // Audit 249: skip the wide prefill chunk's host-tier fill (it contends with the upload's
        // arena_image() calls on the tier mutex; [op] 6.67 -> 1.26 us/key, 4K prefill
        // 2070/2120 -> 2630/2610 tok/s, +25%). Prefill chunks only - decode steps unchanged.
        set_env_default("NINFER_PREFILL_SKIP_HOST_FILL", "1");
    }
    set_env_default("NINFER_UPLOAD_TURNS", "8");
    set_env_default("NINFER_UPLOAD_STAGE", "1");
    // task-57 P2p: DFlash2 with a wide draft (draft_tokens > 8 -> the verify rectangle exceeds
    // kSplitSetUpdateTokens=8) measured window-off 76.3 -> 89.3 tok/s at C1 and 17.96 -> 16.12 s
    // wall at C4 with identical hashes/acceptance, while k3/k6 and MTP are unchanged and no-spec
    // hashes drift (a8bbefed... vs 6e423d03...). Scope the off default to the DFlash2 backend with
    // draft_tokens > 8 only; an explicit NINFER_EXPERT_LAYER_WINDOW still wins (set_env_default).
    const bool window_off_scoped = options.speculative.backend == SpeculativeBackend::DFlash2 &&
                                   options.speculative.draft_tokens > 8;
    set_env_default("NINFER_EXPERT_LAYER_WINDOW", window_off_scoped ? "0" : "1");
    // task-112: the DFlash2 pack-block CUDA graph is an exact, draft-only optimization validated
    // on k12/k6 C1/C4 (same hashes/acceptance, draft phase -15.6%, decode +3.1% on k12 C1).
    // It is the normal decode default for the DFlash2 backend, independent of the controller
    // recipe gate and mode. An explicit NINFER_DFLASH2_PACK_GRAPH=0 remains the operator debug
    // opt-out (set_env_default never overwrites a named value); other backends leave it alone.
    if (options.speculative.backend == SpeculativeBackend::DFlash2) {
        set_env_default("NINFER_DFLASH2_PACK_GRAPH", "1");
    }
    // task-112: the token-owned arena lease direct-DMA upload path is exact with a snapshot
    // fallback (task-95/98: C4 snapshot 30.74s -> lease 27.55s, 12/12 exact; 24-id/PPL pass).
    // It only engages for pinned/DMA-ready slots and falls back for pageable/capture turns; make
    // it the general default rather than a tuned-console-only knob. Explicit
    // NINFER_UPLOAD_ARENA_LEASE=0 remains the debug opt-out.
    set_env_default("NINFER_UPLOAD_ARENA_LEASE", "1");
    set_env_default("NINFER_MOE_ROW_BLOCK", "64");
    // port (sm_89): the per-layer frozen expert placement. Verified numerically identical on the
    // Qwen4-35B precision artifact (the 24-id gate is bit-identical and PPL stays
    // 2.671788/14.465805 - freezing changes addressing, not arithmetic) and measured at +5% decode,
    // +10% 4K prefill and +19% decode at a 4K context in the host-leg resident configuration. The
    // freeze mode also implies the host tier and direct modes, so it is scoped to the configuration
    // it was measured in; other streaming configurations keep their own defaults. NINFER_HOST_FREEZE
    // =0 disables it.
    // User decision (2026-12-11): the f16 tensor-core MoE is the default for Qwen4-35B. The grouped
    // prefill path and its mma16 arm are the measured 4K-prefill recipe (+35%: 2.82k -> 3.82k
    // tok/s); the cost is the f16 arithmetic contract, so the group's old bit-exact 24-id gate no
    // longer applies to prefill and PPL moves from 14.465805 to 14.093349. Scoped to the host-leg
    // resident configuration the campaign measured; NINFER_GGML_GROUPED_MMA16=0 keeps the f32
    // grouped kernel available for an A/B, and NINFER_GGML_GROUPED=0 leaves the token path.
    //
    // Qwen4Exp (Qwen3.8-Flash-Next) keeps the 12-09 family recipe (static placement + mapped host
    // tier + upload-turn prefill): its routed experts are IQ2/IQ3/IQ4 and the host-leg prefill
    // recipe (grouped MMA16 + frozen host placement) was measured for the Qwen4-35B K-quant
    // artifact only. Enabling it here turned Flash-Next 4K prefill from ~2.0k to ~0.39k tok/s
    // and, with host freeze's read-ahead + second-chance defaults, starved the static host seats
    // until the first verify failed ("no seat in bank"). Keep the family decision, not the format
    // name. An explicit NINFER_HOST_LEG_PREFILL still opts this family into the host-leg block.
    const bool host_leg_prefill_family =
        ggml_expert_banks && family == models::Architecture::Qwen4_35B;
    if (host_leg_prefill_family) {
        // Auto-enable the measured host-leg prefill recipe for the Qwen4-35B K-quant artifact. The
        // block below then sets the rest of its configuration from this one switch, so an operator
        // no longer has to know the env name to get the documented 4K prefill.
        set_env_default("NINFER_HOST_LEG_PREFILL", "1");
        // task-95: the validated token-owned arena-lease direct-DMA upload path. It is used only
        // when the arena is pinned and DMA-ready; pageable tiers and capture turns keep the
        // snapshot path. Explicit NINFER_UPLOAD_ARENA_LEASE=0 still opts out (set_env_default).
        set_env_default("NINFER_UPLOAD_ARENA_LEASE", "1");
    }
    if (std::getenv("NINFER_HOST_LEG_PREFILL") != nullptr) {
        if (std::getenv("NINFER_HOST_LEG_NO_FREEZE") == nullptr) {
            set_env_default("NINFER_HOST_FREEZE", "1");
        }
        set_env_default("NINFER_GGML_GROUPED", "1");
        set_env_default("NINFER_GGML_GROUPED_MMA16", "1");
        // The route-inner arm decodes the tile weights once per pass and runs the route passes
        // inside it. Measured 2026-12-11 (quiet box, 4K prompt, 19028 MiB pool): 3.12k -> 3.96-3.96k
        // at chunk 1024 and 4.00-4.02k at chunk 2048, numerically identical to the plain mma16 arm
        // (same 24-token ids and PPL 14.093349) because it only reorders the passes.
        set_env_default("NINFER_GGML_GROUPED_MMA16_RT", "1");
    }
    set_env_default("NINFER_WINDOW_GRAPH", "1");
    // Concurrency profile: the whole-step graph's verify buffers are sized by the column count,
    // and at 8 lanes they no longer fit next to a resident 19.8 GiB expert set (measured:
    // text/layers/1 verify columns=2: cudaMalloc failed). Eager decode keeps c=8 workable for
    // both artifacts; single-request keeps the graph. NINFER_DECODE_GPU_GRAPH overrides.
    const auto host_leg_graph_env = [](const char* name) {
        const char* const value = std::getenv(name);
        return value != nullptr && value[0] != '\0' && value[0] != '0';
    };
    if (options.max_concurrency > 1 && !ggml_expert_banks &&
        std::getenv("NINFER_DECODE_GPU_GRAPH") == nullptr &&
        !host_leg_graph_env("NINFER_HOST_LEG_GRAPH")) {
        options.use_cuda_graph = false;
    }
    // 4096 is the measured optimum for both artifact encodings (bench pp4096: precision chunk 2048
    // -> 5.19k, 4096 -> 6.32k; groupwise-int8 chunk 2048 -> 11.41k, 4096 -> 12.09k; 8192 collapses
    // on both), so it is the family default when the caller did not name a chunk and the context can
    // hold it. An explicit --prefill-chunk still wins.
    // NINFER_PREFILL_CHUNK_KEEP=1 (default off): keep an explicitly named 1024-column chunk instead
    // of promoting it to the 2048 concurrency default. Used by the prefill-union experiments: the
    // smaller chunk keeps each layer's route union under the 188-slot/bank pool (no host spill) and
    // halves the per-layer GPU work in exchange for twice the number of host ensure turns.
    if (options.prefill_chunk == 1024 && options.max_context >= 4096 &&
        std::getenv("NINFER_PREFILL_CHUNK_KEEP") == nullptr &&
        options.purpose == EnginePurpose::Generation) {
        // Concurrency profile: 8 lanes measured 11.5-12.1k prefill at chunk 2048 and collapsed to
        // 185-515 tok/s at chunk 4096 (the 831 MiB workspace sits on the edge of the 24 GB card, so
        // WDDM pages during the prefill). Single-request keeps the 4096 chunk.
        // 1024 for the resident-expert artifact under concurrency: it is both the fastest
        // measured chunk there (12.1k vs 11.5k at 2048) and 227 MiB less workspace, which is what
        // keeps the 19.8 GiB resident expert set inside the card at 8 lanes (the 2048 chunk made
        // serve fall back to streamed experts, whose warmup prefill then ran out of host slots).
        options.prefill_chunk = (options.max_concurrency > 1 && !ggml_expert_banks) ? 2048 : 4096;
    }
    // The resident-expert artifact spends its device budget on the 19.8 GiB expert set, so the
    // default 1024 MiB startup allowance is what turns 8 lanes into "resident no longer fits"
    // and a streamed fallback. 768 MiB is the measured prefill-safe floor and it is only lowered
    // when the caller did not name one.
    if (options.max_concurrency > 1 && !ggml_expert_banks &&
        (options.startup_planning_headroom_bytes == 0 ||
         options.startup_planning_headroom_bytes == kDefaultStartupPlanningHeadroomBytes)) {
        options.startup_planning_headroom_bytes = 768ULL << 20;
    }
    // Resident-expert artifact under concurrency: the auto residency policy keeps its full
    // Device StateImage set, and at 8 lanes that is what pushed the 19.8 GiB resident expert
    // set over the card, so serve fell back to streamed experts and died in warmup. The
    // performance policy keeps 4 Device StateImages (host replicas cover the rest): measured
    // serve c=8 resident - prefill aggregate 13.7k, decode aggregate 290 t/s. An explicit
    // --controller-mode or NINFER_CONTROLLER_MODE still wins.
    if (options.max_concurrency > 1 && !ggml_expert_banks && options.context_cache.enabled) {
        set_env_default("NINFER_CONTROLLER_MODE", "performance");
    }
    // 24 GB overcommit guard for the resident-expert artifact under concurrency. The campaign
    // measured this artifact at 262k/c=4: weights 20.1 GiB + runtime/state/workspace left the
    // card at the WDDM paging edge (16k context warmup already stalled, 8k was 775 ms), and a
    // 4096-token prefill chunk's 831 MiB workspace was the last straw: warmup went from 17 s to
    // a stalled prefill step. 2048 halves the workspace (audit 228 already chose 2048 for c>1;
    // the console preset kept passing 4096 and defeated the family default only because the
    // caller had "named" it). Clamp it here for the resident-expert concurrency profile; an
    // explicit NINFER_ALLOW_BIG_PREFILL_CHUNK=1 keeps the requested chunk for A/B.
    if (options.max_concurrency > 1 && !ggml_expert_banks &&
        options.purpose == EnginePurpose::Generation && options.prefill_chunk > 2048 &&
        std::getenv("NINFER_ALLOW_BIG_PREFILL_CHUNK") == nullptr) {
        std::fprintf(stderr,
                     "[defaults] resident-expert concurrency: prefill chunk %u -> 2048 (the 831 MiB "
                     "workspace at 4096 overcommits a 24 GB card with resident experts; "
                     "NINFER_ALLOW_BIG_PREFILL_CHUNK=1 keeps the request)\n",
                     options.prefill_chunk);
        std::fflush(stderr);
        options.prefill_chunk = 2048;
    }
    // Resident-expert artifact under concurrency: the automatic KV residency slack (device/12,
    // ~2 GiB on this card) is priced out of the budget before the resident plan is tested, and at
    // 8 lanes that is the last gigabyte keeping the 19.8 GiB resident expert set from fitting next
    // to 4 Device StateImages. 512 MiB is the clamp floor the tier accepts; measured q4native
    // serve c=8 then starts resident (prefill aggregate 13.6k, decode 234-290 t/s).
    if (options.max_concurrency > 1 && !ggml_expert_banks) {
        set_env_default("NINFER_KV_RESIDENCY_SLACK_MB", "512");
    }
    apply_qsa_streamed_profile_defaults(options);
    // Same overcommit guard for the auto policy's eight physical StateImages: on this artifact
    // the four extra images cost ~300 MiB that the 262k/c=4 plan does not have (measured: 8
    // images/599 MB vs 4/300 MB on a card already paging). Auto keeps its 3:1 decode quota, its
    // 3% revert rule and its evidence-based bet; only the physical Device image count is capped
    // to 4 for this artifact class. An explicit NINFER_STATE_IMAGE_DEVICE_SLOTS still wins and
    // stable's two-image policy is never raised.
    if (options.max_concurrency > 1 && !ggml_expert_banks &&
        controller_mode() == ControllerMode::Auto &&
        std::getenv("NINFER_STATE_IMAGE_DEVICE_SLOTS") == nullptr) {
        set_env_default("NINFER_STATE_IMAGE_DEVICE_SLOTS", "4");
    }
    set_env_default("NINFER_HOST_FILL_THREADS", "2");
    set_env_default("NINFER_HOST_FILL_DEPTH", "8");
    // Model-derived expert budget. The old family default named 19000 MiB for both Qwen4Exp and
    // Qwen4_35B; that is the Qwen4-35B q4native routed-set size (17600 MiB of q4/q5 banks), not a
    // property of Qwen3.8-Flash-Next's 48 x 512 routed experts (40925 MiB of IQ3_XXS/IQ2 banks).
    // The ask is now chosen from the artifact's actual routed-expert bytes and the device size:
    //   * routed set fits (bytes + startup headroom + steady band + one window <= device): ask =
    //     routed bytes rounded up to GiB, capped by what the device leaves after the same
    //     reservations. q4native: 17600 MiB -> 18432 MiB ask; the existing planner clamp still
    //     gives the same achieved pool as the old 19000 MiB ask on this device.
    //   * routed set does not fit: ask is resolved at attach_expert_cache() from the measured
    //     device-fit pool minus two full expert windows (the model-scaled runtime margin), so the
    //     pool never fills the device to its absolute clamp and leaves the standard band intact.
    // Explicit NINFER_BUDGET_EXPERT_MB (and any named NINFER_EXPERT_CACHE_MB) still wins.
    {
        const char* named_budget = std::getenv("NINFER_BUDGET_EXPERT_MB");
        const bool budget_env_absent = named_budget == nullptr || *named_budget == '\0';
        ninfer::runtime::ExpertBudgetDefault local_budget{};
        auto& budget = budget_out != nullptr ? *budget_out : local_budget;
        if (expert_budget_unnamed(options) && budget_env_absent) {
            ninfer::runtime::RoutedExpertBudgetFacts facts{};
            std::size_t probe_free = 0, probe_total = 0;
            if (routed_expert_budget_facts(reader, text, facts) &&
                cudaMemGetInfo(&probe_free, &probe_total) == cudaSuccess && probe_total != 0) {
                (void)probe_free;
                const auto window = ninfer::runtime::expert_budget_window_bytes(facts);
                budget.derive             = true;
                budget.expert_bytes       = facts.expert_bytes;
                budget.window_bytes       = window;
                budget.slot_bytes         = facts.slot_bytes;
                budget.experts_per_bank   = facts.experts_per_bank;
                budget.banks              = facts.banks;
                budget.device_total_bytes = probe_total;
                // The next block raises a sub-768 MiB request to the framework default; classify
                // against the headroom this run will actually plan with.
                const bool small_headroom_raised =
                    options.startup_planning_headroom_bytes < (768ULL << 20) &&
                    std::getenv("NINFER_ALLOW_SMALL_HEADROOM") == nullptr;
                const auto budget_headroom =
                    small_headroom_raised ? kDefaultStartupPlanningHeadroomBytes
                                          : options.startup_planning_headroom_bytes;
                if (ninfer::runtime::routed_experts_fit_device(
                        facts, probe_total, budget_headroom,
                        kTierVramBandHighBytes)) {
                    const auto bytes = ninfer::runtime::all_experts_budget_bytes(
                        facts, probe_total, budget_headroom,
                        kTierVramBandHighBytes);
                    if (bytes != 0) {
                        const auto mib      = bytes >> 20;
                        const auto mib_text = std::to_string(mib);
                        if (set_env_default("NINFER_BUDGET_EXPERT_MB", mib_text.c_str())) {
                            budget.budget_bytes = bytes;
                        } else {
                            // The operator named NINFER_BUDGET_EXPERT_MB between the check above
                            // and here; treat it as explicit and do not publish a derived value.
                            budget.derive = false;
                        }
                    } else {
                        budget.derive = false;
                    }
                } else if (window == 0) {
                    budget.derive = false;
                } else {
                    // Resolved in attach_expert_cache() with the measured free-after-weights count,
                    // the settled KV reservation and the startup headroom.
                    budget.runtime_capped = true;
                }
            }
        }
    }
    // The startup allowance is NOT lowered for these families: 256 MiB measured +1.5 tok/s on
    // decode but collapses the same binary's 4K prefill from 2.02k to 123-174 tok/s (pool
    // 17267 / 45300 host seats against 16499 / 46752 at the 1024 MiB default; the [ffn] route
    // leg went 17-25 -> 310 ms/layer). That is a measured prefill cliff, not an opinion, so a
    // request below 768 MiB is raised to the framework default unless the operator explicitly
    // asks for it with NINFER_ALLOW_SMALL_HEADROOM=1 (decode-only A/B).
    constexpr std::size_t kPrefillSafeHeadroomBytes = 768ULL << 20;
    if (options.startup_planning_headroom_bytes < kPrefillSafeHeadroomBytes &&
        std::getenv("NINFER_ALLOW_SMALL_HEADROOM") == nullptr) {
        std::fprintf(stderr,
                     "[defaults] startup headroom %llu MiB is below 768 MiB, where the measured 4K "
                     "prefill collapses (2.02k -> 123-174 tok/s); raising it to %llu MiB "
                     "(NINFER_ALLOW_SMALL_HEADROOM=1 keeps the request)\n",
                     static_cast<unsigned long long>(options.startup_planning_headroom_bytes >> 20),
                     static_cast<unsigned long long>(kDefaultStartupPlanningHeadroomBytes >> 20));
        options.startup_planning_headroom_bytes = kDefaultStartupPlanningHeadroomBytes;
    }

    // Task-11 route-profile policy (docs section 238): q4native hot sets are keyed by context
    // bucket and KV dtype. The file is selected at startup from the launch context ceiling; once
    // the controller observes an actual request frontier it can re-seat the tier at an idle
    // boundary (ModelInstance::apply_hot_set_profile). Explicit NINFER_EXPERT_PROFILE still wins;
    // NINFER_EXPERT_PROFILE_POLICY=off restores the old discovery path. Other variants keep their
    // family's own profile (e2 has no static seats and returned above).
    std::string profile;
    {
        using namespace ninfer;
        ExpertProfileSelection selection;
        selection.variant = controller_recipe_variant_name(
            controller_recipe_variant_from_artifact(artifact.filename().string()));
        selection.kv_dtype = expert_profile_kv_name(options.kv_cache);
        selection.mode = controller_mode_name(controller_mode());
        const bool adaptive_env_explicit =
            std::getenv("NINFER_EXPERT_PROFILE_ADAPTIVE") != nullptr;
        const bool adaptive_env_off =
            adaptive_env_explicit &&
            std::strcmp(std::getenv("NINFER_EXPERT_PROFILE_ADAPTIVE"), "0") == 0;
        const bool hot_set_variant =
            selection.variant == "q4native" || selection.variant == "precision" ||
            selection.variant == "e2" || selection.variant == "qwen4exp-iq3" ||
            selection.variant == "qwen4exp-e2" || selection.variant == "qwen4exp-native";
        const char* policy_env = std::getenv("NINFER_EXPERT_PROFILE_POLICY");
        const char* named = std::getenv("NINFER_EXPERT_PROFILE");
        const bool policy_off = policy_env != nullptr && std::strcmp(policy_env, "off") == 0;
        selection.env_locked =
            (named != nullptr && *named != '\0') ||
            (policy_env != nullptr && *policy_env != '\0') || adaptive_env_explicit;
        if (selection.env_locked) {
            selection.env_lock_reason =
                (named != nullptr && *named != '\0') ? "NINFER_EXPERT_PROFILE"
                : (policy_env != nullptr && *policy_env != '\0') ? "NINFER_EXPERT_PROFILE_POLICY"
                : "NINFER_EXPERT_PROFILE_ADAPTIVE";
        }
        // Task-11 controller state machine: automatic hot-set is independent of
        // NINFER_CONTROLLER_RECIPE (that gate only owns the recipe's other perf defaults). Unless
        // the operator names a fixed profile or disables the policy, bootstrap always starts in
        // dynamic placement and route collection is enabled for q4native/precision.
        // Same rule: remember the default in selection.adaptive, not in the environment. A
        // second defaults pass must not misclassify our own default as an explicit startup lock.
        const auto heat_cfg = ninfer::heat_policy::config_from_env();
        const bool heat_auto_seed =
            heat_cfg.enabled && hot_set_variant && !policy_off && !adaptive_env_off;
        selection.adaptive =
            adaptive_env_explicit
                ? (std::strcmp(std::getenv("NINFER_EXPERT_PROFILE_ADAPTIVE"), "0") != 0)
                : ((named == nullptr && !policy_off && hot_set_variant) || heat_auto_seed);
        if (!hot_set_variant) {
            selection.policy = "not-applicable";
            selection.phase = "fixed";
            selection.reason = "variant uses its own family profile/geometry";
            profile = discover_expert_profile(artifact);
        } else if (named != nullptr && *named != '\0') {
            profile = named;
            selection.policy = "fixed-env";
            if (selection.adaptive) {
                selection.phase = "profiled";
                selection.reason = "explicit NINFER_EXPERT_PROFILE seed; controller heat policy active";
            } else {
                selection.phase = "fixed";
                selection.reason = "explicit NINFER_EXPERT_PROFILE wins";
            }
        } else if (policy_off) {
            profile = discover_expert_profile(artifact);
            selection.policy = "off";
            selection.phase = "fixed";
            selection.reason = "NINFER_EXPERT_PROFILE_POLICY=off";
        } else if ((policy_env == nullptr || *policy_env == '\0') &&
                   selection.variant != "precision" &&
                   // Qwen4Exp-iq3 ships a static-seat profile beside the artifact. Its host
                   // complement does not fit the dynamic bootstrap's unfilled 128 KiB
                   // alignment on a 64 GB host (ask 29419 MiB > guard allowance), so start
                   // from the shipped profile; the controller heat policy still adapts it at
                   // idle. q4native/precision keep their dynamic bootstrap seeds.
                   !(selection.variant == "qwen4exp-iq3" &&
                     !discover_expert_profile(artifact).empty())) {
            // Default controller state machine: bootstrap in dynamic placement (no static-seat
            // profile file), learn from actual decode route counts, then enable static seats at an
            // idle boundary. This keeps canonical clean-env decode at dynamic ~177 tok/s and does
            // not depend on NINFER_CONTROLLER_RECIPE (docs section 247).
            selection.policy = "dynamic";
            selection.phase = "bootstrap";
            selection.reason = "auto hot-set state machine: dynamic bootstrap placement";
            // Dynamic bootstrap may need the mapped host fill fallback on the first warmup (the
            // static-seat path can rely on its planted seats; a dynamic tier cannot). The env is
            // only a default: an operator NINFER_HOST_FILL_STRICT=1 still wins.
            set_env_default("NINFER_HOST_FILL_STRICT", "0");
            // Keep the compact 32 KiB slot packing that a startup-static profile uses, so a
            // later runtime seat plan (and prefill-full reservoir) fits the same host tier.
            // Geometry only: static seats remain off until the learned profile is applied.
            const char* prefill_full_env = std::getenv("NINFER_PREFILL_HOST_FULL");
            if (prefill_full_env != nullptr && *prefill_full_env != '\0' &&
                prefill_full_env[0] != '0' && controller_recipe_enabled() &&
                controller_recipe_startup().applied) {
                set_env_default("NINFER_HOST_STATIC_GEOMETRY", "1");
            }
        } else {
            selection.policy =
                policy_env != nullptr && *policy_env != '\0' ? policy_env : "auto";
            // Startup cannot know a future prompt length. A server whose ceiling is <=8k/<=32k
            // has an unambiguous small bucket; a 262k-ceiling server starts with the measured
            // general 4k route profile (good at 4k and 262k) and the runtime adaptive policy
            // switches on the actual frontier bucket. NINFER_EXPERT_PROFILE_BUCKET seeds it.
            std::string bucket;
            if (const char* named_bucket = std::getenv("NINFER_EXPERT_PROFILE_BUCKET");
                named_bucket != nullptr && *named_bucket != '\0') {
                bucket = named_bucket;
            } else if (options.max_context <= 8192U) {
                bucket = "4k";
            } else if (options.max_context <= 32768U) {
                bucket = "32k";
            } else {
                bucket = "4k";
            }
            selection.bucket = bucket;
            std::filesystem::path dir =
                std::filesystem::path(artifact).parent_path() / "profiles";
            if (const char* override_dir = std::getenv("NINFER_EXPERT_PROFILE_DIR");
                override_dir != nullptr && *override_dir != '\0') {
                dir = override_dir;
            }
            std::error_code ec;
            for (const auto& name : expert_profile_candidates(bucket, selection.kv_dtype,
                                                                selection.mode)) {
                const auto candidate = dir / name;
                if (std::filesystem::is_regular_file(candidate, ec) && !ec) {
                    profile = candidate.string();
                    selection.reason = "policy candidate " + name;
                    selection.fallback = selection.bucket != "4k" &&
                                         name.find("-4k-") != std::string::npos;
                    break;
                }
                ec.clear();
            }
            if (profile.empty() && selection.variant == "precision") {
                // A precision artifact whose KV dtype has no measured profile (e.g. bf16 at a
                // 64K ceiling: profiles/ only ships fp8/int8/rk4v4) used to fall through to the
                // zero legacy root expert-profile.bin, which the precision-seed policy then
                // rejects, leaving dynamic bootstrap. Without a prior the host-only experts are
                // fetched from the host tier every step (measured 24-token prompt prefill
                // 7.4 tok/s instead of the 3.5-5.2k tok/s static host-leg path), so a long
                // spill-test prompt looks hung. Seed from the nearest measured bucket profile in
                // profiles/ (fp8, int8, rk4v4) instead of the zero root file; the controller
                // still adapts/rebuilds seats at runtime.
                for (const char* alt_kv : {"fp8", "int8", "rk4v4"}) {
                    if (selection.kv_dtype == alt_kv) { continue; }
                    for (const auto& name :
                         expert_profile_candidates(bucket, alt_kv, selection.mode)) {
                        const auto candidate = dir / name;
                        if (std::filesystem::is_regular_file(candidate, ec) && !ec) {
                            profile = candidate.string();
                            selection.fallback = true;
                            selection.reason = "policy candidate " + name +
                                               " (measured kv fallback for " +
                                               selection.kv_dtype + ")";
                            break;
                        }
                        ec.clear();
                    }
                    if (!profile.empty()) { break; }
                }
            }
            if (profile.empty()) {
                for (const char* legacy : {"expert-profile-legacy.bin", "expert-profile.bin"}) {
                    const auto candidate = std::filesystem::path(artifact).parent_path() / legacy;
                    if (std::filesystem::is_regular_file(candidate, ec) && !ec) {
                        profile = candidate.string();
                        selection.fallback = true;
                        selection.reason = std::string("bucket profile missing; fallback ") + legacy;
                        break;
                    }
                    ec.clear();
                }
            }
            if (profile.empty()) {
                profile = discover_expert_profile(artifact);
                selection.fallback = !profile.empty();
                if (!profile.empty()) {
                    selection.reason = "policy directory miss; legacy discovery fallback";
                }
            }
            selection.phase = profile.empty() ? "fallback_dynamic" : "profiled";
            if (policy_env == nullptr || *policy_env == '\0') {
                const bool precision_seed = selection.variant == "precision";
                if (precision_seed) {
                    // Only a real profiles/ candidate is a controller seed; don't use the zero
                    // root fallback/discovery as a precision seed.
                    const bool from_policy_dir =
                        selection.reason.rfind("policy candidate", 0) == 0;
                    if (from_policy_dir && !profile.empty()) {
                        selection.policy = "auto-seed";
                        selection.phase = "profiled";
                        selection.reason = "controller precision seed: " + selection.reason;
                    } else {
                        profile.clear();
                        selection.policy = "dynamic";
                        selection.phase = "bootstrap";
                        selection.reason = "precision seed unavailable; dynamic bootstrap placement";
                        selection.fallback = false;
                    }
                }
            }
        }
        selection.profile = profile;
        selection.profile_base_dir = std::filesystem::path(artifact).parent_path().string();
        // Discovered model profiles for the runtime console (relative to the artifact directory).
        {
            std::error_code ec;
            const auto root = std::filesystem::path(artifact).parent_path();
            const auto pdir = root / "profiles";
            if (std::filesystem::is_directory(pdir, ec) && !ec) {
                std::vector<std::string> names;
                for (const auto& entry : std::filesystem::directory_iterator(pdir, ec)) {
                    if (ec) break;
                    if (!entry.is_regular_file(ec) || ec) continue;
                    if (entry.path().extension() != ".bin") continue;
                    names.push_back("profiles/" + entry.path().filename().string());
                }
                std::sort(names.begin(), names.end());
                selection.available_profiles.insert(selection.available_profiles.end(),
                                                    names.begin(), names.end());
            }
            if (std::filesystem::is_regular_file(root / "expert-profile.bin", ec) && !ec) {
                selection.available_profiles.push_back("expert-profile.bin");
            }
        }
        selection.key = selection.variant + "/" + selection.bucket + "/" +
                        selection.kv_dtype + "/" + selection.mode + "/" + selection.profile;
        note_expert_profile_selection(selection);
        expert_route_adaptive_enable(selection.adaptive);
    }
    if (!profile.empty()) {
        set_env_default("NINFER_EXPERT_PROFILE", profile.c_str());
        set_env_default("NINFER_HOST_STATIC_SEATS", "1");
    }
    char budget_note[512];
    if (budget_out != nullptr && budget_out->derive) {
        if (budget_out->runtime_capped) {
            std::snprintf(
                budget_note, sizeof(budget_note),
                "expert budget model-derived at expert-pool attach = device-fit pool - %llu x "
                "%llu MiB expert windows (routed experts %llu MiB exceed the %llu MiB device)",
                static_cast<unsigned long long>(
                    ninfer::runtime::kExpertBudgetRuntimeMarginWindows),
                static_cast<unsigned long long>(budget_out->window_bytes >> 20),
                static_cast<unsigned long long>(budget_out->expert_bytes >> 20),
                static_cast<unsigned long long>(budget_out->device_total_bytes >> 20));
        } else {
            std::snprintf(
                budget_note, sizeof(budget_note),
                "expert budget %llu MiB (derived: routed experts %llu MiB fit the %llu MiB device; "
                "ceil GiB, capped by device - startup headroom - %llu MiB steady band)",
                static_cast<unsigned long long>(budget_out->budget_bytes >> 20),
                static_cast<unsigned long long>(budget_out->expert_bytes >> 20),
                static_cast<unsigned long long>(budget_out->device_total_bytes >> 20),
                static_cast<unsigned long long>(ninfer::runtime::kTierVramBandHighBytes >> 20));
        }
    } else if (const char* named_budget = std::getenv("NINFER_BUDGET_EXPERT_MB");
               named_budget != nullptr && *named_budget != '\0') {
        std::snprintf(budget_note, sizeof(budget_note),
                      "expert budget %s MiB (explicit NINFER_BUDGET_EXPERT_MB wins)", named_budget);
    } else {
        std::snprintf(budget_note, sizeof(budget_note),
                      "expert budget left at the framework default (no model-derived default was "
                      "published by the family defaults)");
    }
    std::fprintf(stderr,
                 "[defaults] family=%s: static placement + mapped host tier + window graph + %s "
                 "+ default startup headroom; profile %s (NINFER_FAMILY_DEFAULTS=0 disables)\n",
                 std::string(models::architecture_name(family)).c_str(), budget_note,
                 profile.empty() ? "not found - dynamic placement" : profile.c_str());
    std::fflush(stderr);
}

ConstructedModel construct_model_once(EngineOptions& options, DeviceContext& device) {
    // task-57 P2/task-30: the device-only verify placement service (CPU doorbell graph + pool
    // admit/seat/upload) and speculative graph capture are the engine default for every supported
    // backend, not an env opt-in. `spec_verify_device_env_ready` only answers whether an explicit
    // "0" experiment opt-out removed one of those services; absence does not disable the capture.
    const auto speculative_graph_enabled = [] {
        return ::spec_verify_device_env_ready();
    };
    // 0 = "derive from the context". The serve layer resolves it too (it builds the per-request
    // deadline from its own copy); this covers every other caller, and keeping the rule in one
    // function means the two cannot disagree.
    if (options.pending_timeout_ms == 0) {
        options.pending_timeout_ms = default_pending_timeout_ms(options.max_context);
    }
    validate_options(options);
    // Strata v0.2.47 009bb3212: Ada sm_89 (>=64 SM: RTX 4080/4090/L40S) enables the cost-aware
    // adaptive MTP draft window by default. Ninfer V1 chooses between the planned wide/low frames
    // and leaves loop T>=2 on its existing NINFER_MTP_ADAPTIVE_LOOP guard; an explicit
    // NINFER_MTP_SPEC_COST=0/1 still wins. Measured on the RTX 4090 262K/C8 MTP k7 scene:
    // decode 54.2 -> 76.5 tok/s on the same 1030/64 request.
    if (options.speculative.backend == SpeculativeBackend::Mtp) {
        const char* spec_cost_env = std::getenv("NINFER_MTP_SPEC_COST");
        if (spec_cost_env == nullptr || *spec_cost_env == '\0') {
            if (device.props.major == 8 && device.props.minor == 9 &&
                device.multiprocessor_count() >= 64) {
                set_env_default("NINFER_MTP_SPEC_COST", "1");
                std::fprintf(stderr,
                             "[draft] Ada sm_89 (>=64 SM) MTP: NINFER_MTP_SPEC_COST=1 default "
                             "(explicit env wins)\n");
                std::fflush(stderr);
            }
        }
    }
    // port (sm_89): the pool layout decides whether a captured decode graph is valid, so the
    // caller's intent is kept here and applied after attach_expert_cache().
    // Speculative decoding (MTP tail / pack-native DFlash2) runs its draft and verify steps eagerly:
    // both paths synchronize their stream inside a step, which a capture forbids. On streamed
    // plans the pool already skips the graph; a fully resident plan (q4native) would still capture
    // and fail at the first draft step (cudaErrorStreamCaptureUnsupported). Disable it here, before
    // any plan is built, so the planner never promises a graph the draft path cannot run in.
    // The a52153946 eager gate remains only for an explicit service opt-out; with the default
    // capabilities enabled the capture paths are made capture-safe by their own changes and the
    // caller's graph intent stays alive through planning.
    if (options.speculative.backend != SpeculativeBackend::None && options.use_cuda_graph &&
        !speculative_graph_enabled()) {
        std::fprintf(stderr,
                     "[graph] disabled: speculative decoding (%s) runs the draft path eagerly\n",
                     options.speculative.backend == SpeculativeBackend::Mtp ? "mtp" : "dflash2");
        std::fflush(stderr);
        options.use_cuda_graph = false;
    }
    const auto start = Clock::now();
    if (std::getenv("NINFER_DEVICE_PROBE") != nullptr) {
        std::size_t probe_free0 = 0, probe_total0 = 0;
        (void)cudaMemGetInfo(&probe_free0, &probe_total0);
        std::fprintf(stderr, "[probe] at construct start: free=%llu MiB total=%llu MiB\n",
                     static_cast<unsigned long long>(probe_free0 >> 20),
                     static_cast<unsigned long long>(probe_total0 >> 20));
        std::fflush(stderr);
    }    StartupPhaseScope inspect(options.startup_observer, StartupPhase::ArtifactInspect);
    artifact::Reader reader(options.artifact_path);
    inspect.complete();
    // Resolve --vision against what the artifact can actually load before any plan is built: the
    // Qwen4 artifact declares the vision companion but carries only its mmproj resource (no
    // `vision/...` weight tensors), and plan features, config and the frontend must all see the same
    // effective flag. A later disable would leave the plan promising vision the config does not have.
    if (options.enable_vision) {
        bool vision_weights = false;
        for (const auto& entry : reader.directory().bindings) {
            if (entry.first.rfind("vision/", 0) == 0) { vision_weights = true; break; }
        }
        if (!vision_weights) {
            std::fprintf(stderr,
                         "[vision] the artifact declares vision but carries no vision weight tensors "
                         "(only its mmproj resource); --vision is disabled for this model\n");
            std::fflush(stderr);
            options.enable_vision = false;
        }
    }

    StartupPhaseScope binding(options.startup_observer, StartupPhase::TargetPlan);
    auto plan = models::text_arch::plan_load(reader, models::load_options(options));
    resolve_kv_storage(options, plan.config().text);
    const bool ggml_expert_banks = artifact_has_ggml_expert_banks(reader, plan.config().text);
    bool per_expert_objects = false;
    for (const auto& entry : reader.directory().bindings) {
        if (entry.first.find("/experts/0/gate") != std::string::npos) {
            per_expert_objects = true;
            break;
        }
    }
    // Native per-expert e2 artefacts used to force NINFER_QSA_STREAMED=0 here because their
    // early-returned family block also skipped the streamed-QSA profile, so a streamed scene
    // allocated a whole pinned KvStreamHostPool (and default slots) and failed startup on a
    // memory-tight card ("kv stream host pool: cudaHostAllocMapped failed" / "kv stream device
    // state: cudaMalloc slots failed"). The per-expert block now applies the same streamed-QSA
    // profile as the fused artifacts, so the default follows the ordinary controller-mode /
    // max_context policy; an explicit NINFER_QSA_STREAMED=0/1 still wins.
    ninfer::runtime::ExpertBudgetDefault family_expert_budget{};
    apply_family_decode_defaults(options, plan.config().text, options.artifact_path, reader,
                                 ggml_expert_banks, per_expert_objects, &family_expert_budget);
    // Strata 177e1136f F21 (Windows >100K long-context auto prefill chunk): opt-in here because
    // ninfer's concurrency profile already clamps to 2048 and its single-request 262K arm measured
    // the 4096 chunk stable. NINFER_WIN_LONG_CHUNK names the cap in tokens ("auto" = 2048, or a
    // number >= 512); unset/0 keeps the measured chunk, so default behavior is unchanged.
    if (const char* long_chunk_env = std::getenv("NINFER_WIN_LONG_CHUNK");
        long_chunk_env != nullptr && *long_chunk_env != '\0') {
#if defined(_WIN32)
        constexpr bool kWindowsHost = true;
#else
        constexpr bool kWindowsHost = false;
#endif
        const std::uint32_t cap_tokens = wddm_win_long_chunk_env_cap(long_chunk_env);
        const std::uint32_t before_chunk = options.prefill_chunk;
        options.prefill_chunk = wddm_win_long_prefill_chunk(
            before_chunk, kWindowsHost, options.purpose == EnginePurpose::Generation,
            static_cast<std::uint64_t>(options.max_context), cap_tokens);
        if (options.prefill_chunk != before_chunk) {
            std::fprintf(stderr,
                         "[defaults] Windows WDDM long-context prefill chunk %u -> %u (>100K "
                         "context, NINFER_WIN_LONG_CHUNK=%s; default keeps the measured chunk)\n",
                         before_chunk, options.prefill_chunk, long_chunk_env);
            std::fflush(stderr);
        } else if (cap_tokens == 0) {
            std::fprintf(stderr,
                         "[defaults] NINFER_WIN_LONG_CHUNK=%s ignored (use \"auto\" or a token cap "
                         ">= 512)\n",
                         long_chunk_env);
            std::fflush(stderr);
        }
    }
    // The user's graph intent is read AFTER the family defaults: those defaults turn the whole-step
    // graph off for a multi-lane streamed plan (line 2700), and reading the flag before that made
    // the later graph_ok decision resurrect the graph while the capacity curve had already been
    // priced without its allowance (measured: plan reservation 625,560,577 vs resolved 575,228,929,
    // exactly the 48 MiB graph term). NINFER_DECODE_GPU_GRAPH / NINFER_HOST_LEG_GRAPH keep the
    // intent alive inside apply_family_decode_defaults.
    const bool graph_requested = options.use_cuda_graph;
    // port (sm_89): a resident MoE plan that cannot fit the card is a decision, not a crash. This
    // artifact is 115 GiB with 72.4 GiB of Device-resident weights against a 24 GiB card, and the
    // old default (no pool, experts resident) died in cudaMalloc while "loading weights". Re-plan
    // with the experts streamed; the pool and the Host arena are then sized by
    // attach_expert_cache()/plan_device_split() from the Device left after the KV arena, and the
    // measured 3.24 GiB resident plan is what loads. A named budget is never second-guessed.
    if (expert_budget_unnamed(options)) {
        // port (sm_89) P6: a repacked artifact keeps ONE OBJECT PER EXPERT
        // (`weight/expert/<layer>/<expert>/gate_up`), so no parent holds a whole bank and the FFN's
        // resident form has no view to read: parameters.cpp builds an ExpertStream for every layer
        // of such an artifact whatever the load plan decided. If the resident plan fits, no pool is
        // created and layer 0 dies with "expert stream is not attached" - which is what
        // qwen3_6_35b_a3b_e2 did on 2026-11-16 (19.6 GiB resident, 2.19 GiB of slack, eleven lines
        // of log with no [experts] line to say why). The stream and the pool are one decision, so it
        // is taken here, before anything is materialized: stream the experts and let the pool be
        // sized from what the KV arena leaves. A named budget is never second-guessed.
        if (plan.experts_per_object()) {
            const auto to_gib = [](std::uint64_t bytes) {
                return static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0);
            };
            const auto resident         = plan.materialization().device_capacity_bytes;
            EngineOptions streamed      = options;
            streamed.expert_cache_bytes = kExpertCacheAuto;
            auto streamed_plan = models::text_arch::plan_load(reader, models::load_options(streamed));
            const auto streamed_bytes = streamed_plan.materialization().device_capacity_bytes;
            std::fprintf(stderr,
                         "[budget] experts: this artifact keeps one object per expert, so no parent "
                         "holds a resident bank view; the run streams them (%.1f GiB resident -> "
                         "%.1f GiB) and sizes the pool from what the KV arena leaves\n",
                         to_gib(resident), to_gib(streamed_bytes));
            std::fflush(stderr);
            plan    = std::move(streamed_plan);
            options = streamed;
        }
        // Query the free count rather than the WDDM evictable budget: this is a "cannot possibly
        // fit" gate, and overstating the Device would put the decision back where it was - in a
        // failed allocation.
        const auto free_bytes = current_free_device_bytes();
        const auto resident   = plan.materialization().device_capacity_bytes;
        if (!resident_plan_fits(resident, free_bytes, options.startup_planning_headroom_bytes)) {
            EngineOptions streamed      = options;
            streamed.expert_cache_bytes = kExpertCacheAuto;
            auto streamed_plan = models::text_arch::plan_load(reader, models::load_options(streamed));
            const auto streamed_bytes = streamed_plan.materialization().device_capacity_bytes;
            const auto to_gib         = [](std::uint64_t bytes) {
                return static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0);
            };
            if (resident_plan_fits(streamed_bytes, free_bytes,
                                   options.startup_planning_headroom_bytes)) {
                std::fprintf(stderr,
                             "[budget] resident weights need %.1f GiB of Device memory, %.1f GiB "
                             "is free (%.1f GiB is held back for startup); streaming the routed "
                             "experts keeps %.1f GiB resident and sizes the pool from what is left\n",
                             to_gib(resident), to_gib(free_bytes),
                             to_gib(options.startup_planning_headroom_bytes), to_gib(streamed_bytes));
                std::fflush(stderr);
                plan    = std::move(streamed_plan);
                options = streamed;
            } else {
                // Moving the experts out did not help (a dense artifact has none to move), so the
                // run is left exactly as it was asked for: no silent downgrade, and the failure
                // that follows is the one the caller's request earns.
                std::fprintf(stderr,
                             "[budget] this artifact does not fit this Device: resident weights "
                             "need %.1f GiB, streaming the routed experts still needs %.1f GiB, "
                             "%.1f GiB is free\n",
                             to_gib(resident), to_gib(streamed_bytes), to_gib(free_bytes));
                std::fflush(stderr);
            }
        }
    }
    // The PLE table source is opened by the plan (it owns its read handles), so it survives both
    // the Reader above and this function: the Parameters it is installed in live as long as the
    // model. Keeping the shared_ptr here is only what carries it across materialization.
    // An artifact may declare a vision companion config while carrying only the mmproj resource
    // (no `vision/...` weight tensors, which the Qwen4 converter embeds verbatim). parse_config
    // leaves Config::vision empty for it; the engine options, plan features and frontend must
    // agree with that effective state or the frontend asks for processor JSON that was never
    // bound. Report once and start text-only instead of failing the whole load.
    if (options.enable_vision && !plan.config().vision) {
        std::fprintf(stderr,
                     "[vision] the artifact declares vision but carries no vision weight tensors "
                     "(only its mmproj resource); --vision is disabled for this model\n");
        std::fflush(stderr);
        options.enable_vision = false;
    }

    const auto ple_table = plan.ple_table();
    const auto ple_eos   = plan.ple_eos();
    // plan is moved into materialize_model below; keep the text config the later tier-plan needs.
    const auto tier_text_config = plan.config().text;
    binding.complete();
    auto model =
        models::text_arch::materialize_model(std::move(plan), device, &options.startup_observer);
        if (std::getenv("NINFER_DEVICE_PROBE") != nullptr) {
        std::size_t probe_free = 0, probe_total = 0;
        (void)cudaMemGetInfo(&probe_free, &probe_total);
        std::fprintf(stderr, "[probe] after weights: free=%llu MiB total=%llu MiB\n",
                     static_cast<unsigned long long>(probe_free >> 20),
                     static_cast<unsigned long long>(probe_total >> 20));
        std::fflush(stderr);
    }device.synchronize();
    StartupPhaseScope frontend(options.startup_observer, StartupPhase::FrontendInitialize);
    // Qwen4Exp's n-gram embedding reads its table from disk, so its owner belongs to the
    // Parameters rather than to any pass: every text context this model builds hands the same
    // source to its PLE stage, which is what keeps the nine-column history and the hash tail
    // consistent across requests. The source owns its own read handles, so it outlives the Reader
    // this function opened.
    auto instance = std::make_unique<ModelInstance>(
        std::move(model), options,
        models::text_arch::execution::PleTableBinding{.source = ple_table, .eos = ple_eos});
    frontend.complete();
    StartupPhaseScope planning(options.startup_observer, StartupPhase::TargetFinalize);
    // Diagnostics: a fault inside this phase reports only the phase name ("finalizing target"),
    // which does not say which of the planning calls was in flight. NINFER_PLAN_TRACE names each
    // step before it runs; the switch is read once and prints only when asked for.
    const bool plan_trace = std::getenv("NINFER_PLAN_TRACE") != nullptr;
    const auto trace_step = [plan_trace](const char* step) {
        if (!plan_trace) { return; }
        std::fprintf(stderr, "[plan-trace] %s\n", step);
        std::fflush(stderr);
    };
    trace_step("prefill_signature");
    const auto signature = models::text_arch::prefill_signature(*instance->model);
    trace_step("resolve_context_machine_cost");
    auto context_cost    = resolve_context_machine_cost(
        {.hardware_class =
                context_cost_hardware_class(device.props.name, device.props.major, device.props.minor),
            .prefill_signature = signature},
        options.context_cost.preset_path);
    trace_step("make_sequence_planner");
    // Loop adapter (opt-in): loaded before any decode path exists, so a malformed or
    // mismatched checkpoint fails startup rather than a request. NINFER_LOOP_ADAPTER names
    // the .safetensors (and its sibling .json); geometry comes from the loaded parameters.
    // Enabling the passes themselves is refused until the forward path honours
    // build_loop_schedule - silent single-pass output would be worse than a startup error.
    if (const char* loop_path = std::getenv("NINFER_LOOP_ADAPTER");
        loop_path != nullptr && *loop_path != '\0') {
        const auto& loop_text = instance->parameters.text;
        const std::int64_t loop_layers = static_cast<std::int64_t>(loop_text.layers.size());
        // The block input norm is stored over the hyper-connection width (hc * D), not D: the loop
        // adapter's geometry is one stream's width, which is what `hc * D` is divided back to here.
        // qwen4_exp is the four-stream family; a model without final_hc is single-stream.
        const std::int64_t loop_hc = loop_text.final_hc ? 4 : 1;
        const std::int64_t loop_norm_width = loop_layers > 0
            ? static_cast<std::int64_t>(loop_text.layers.front().input_norm.ne[0]) : 0;
        const std::int64_t loop_embd = loop_hc > 0 ? loop_norm_width / loop_hc : loop_norm_width;
        std::fprintf(stderr, "[loop] geometry layers=%lld embd=%lld hc=%lld\n",
                     static_cast<long long>(loop_layers), static_cast<long long>(loop_embd),
                     static_cast<long long>(loop_hc));
        std::fflush(stderr);
        std::string loop_summary, loop_err;
        if (!ninfer::loop::loop_runtime_from_env(loop_layers, loop_embd, loop_hc, loop_summary,
                                                 loop_err)) {
            throw std::runtime_error(loop_err.empty() ? "loop: adapter configured but not loaded"
                                                      : loop_err);
        }
        std::fprintf(stderr, "[loop] %s\n", loop_summary.c_str());
        // Validate the execution schedule against this model now, so a geometry the forward
        // path cannot honor fails at startup instead of on the first request. The QSA interval
        // is read from the mixer pattern (every indexed layer is a full-attention layer).
        {
            const auto& loop_adapter_now = ninfer::loop::loop_adapter();
            std::int64_t loop_prev_qsa = -1, loop_qsa_interval = 1;
            bool loop_pattern_regular = true;
            for (std::int64_t il = 0; il < loop_layers; ++il) {
                const auto& mixer = loop_text.layers[static_cast<std::size_t>(il)].mixer;
                if (!std::holds_alternative<models::text_arch::execution::AttentionParameters>(mixer)) {
                    continue;
                }
                if (loop_prev_qsa >= 0) {
                    const std::int64_t step = il - loop_prev_qsa;
                    if (loop_qsa_interval == 1) { loop_qsa_interval = step; }
                    else if (step != loop_qsa_interval) { loop_pattern_regular = false; }
                }
                loop_prev_qsa = il;
            }
            if (!loop_pattern_regular) { loop_qsa_interval = 1; }
            const auto loop_plan = ninfer::loop::build_loop_schedule(
                loop_layers, loop_qsa_interval, 0, loop_layers, false);
            const std::int64_t loop_core_len =
                loop_adapter_now.core_end - loop_adapter_now.core_start;
            const std::int64_t loop_expected =
                loop_layers + (loop_adapter_now.active_passes - 1) * loop_core_len;
            const auto loop_extra_gdn = ninfer::loop::loop_extra_gdn_slots(
                0, loop_layers, loop_qsa_interval);
            const auto loop_extra_qsa = ninfer::loop::loop_extra_qsa_slots(
                0, loop_layers, loop_qsa_interval);
            std::fprintf(stderr,
                         "[loop] schedule steps=%lld (expected %lld) core_len=%lld "
                         "qsa_interval=%lld extra_gdn=%lld extra_qsa=%lld\n",
                         static_cast<long long>(loop_plan.size()),
                         static_cast<long long>(loop_expected),
                         static_cast<long long>(loop_core_len),
                         static_cast<long long>(loop_qsa_interval),
                         static_cast<long long>(loop_extra_gdn),
                         static_cast<long long>(loop_extra_qsa));
            std::fflush(stderr);
            if (!ninfer::loop::loop_residual_roundtrip_ok()) {
                throw std::runtime_error("loop: the bf16/f32 residual interop failed its round-trip check");
            }
            std::fprintf(stderr, "[loop] residual interop: bf16->f32->bf16 round-trip ok\n");
            std::fflush(stderr);
            if (static_cast<std::int64_t>(loop_plan.size()) != loop_expected) {
                throw std::runtime_error(
                    "loop: the adapter schedule does not match the layer count of this model");
            }
        }
        std::fflush(stderr);
    }
    auto planner    = models::text_arch::make_sequence_planner(instance->parameters, device, options);
    // Runtime loop capacity is an upper bound (metadata max_passes, optionally capped by
    // NINFER_LOOP_MAX_PASSES). A large capacity multiplies the physical StateImage slots; on a
    // tight card the metadata maximum may not fit at the requested lane count/context even though a
    // smaller T would. Before any Device allocation, price the planner's actual StateImage geometry
    // against the same conservative free-device budget the KV solve below will use, and lower the
    // capacity until the minimum startup reservation fits. This automatically filters
    // `/control/state.loop.available_passes` and never lets an unavailable T be selected.
    if (ninfer::loop::loop_adapter().loaded() && ninfer::loop::loop_adapter().num_passes > 2) {
        const auto& fit_text = instance->parameters.text;
        const std::int64_t fit_layers = static_cast<std::int64_t>(fit_text.layers.size());
        const std::int64_t fit_hc = fit_text.final_hc ? 4 : 1;
        const std::int64_t fit_norm_width =
            fit_layers > 0 ? static_cast<std::int64_t>(fit_text.layers.front().input_norm.ne[0])
                           : 0;
        const std::int64_t fit_embd = fit_hc > 0 ? fit_norm_width / fit_hc : fit_norm_width;
        const std::size_t loop_weights_bytes =
            instance->model->storage_stats().device_capacity_bytes;
        const std::size_t loop_free_bytes =
            current_free_device_bytes(options.wddm_evictable_budget, loop_weights_bytes);
        const std::size_t loop_auto_headroom = options.kv_capacity.automatic_headroom_bytes;
        const std::size_t loop_budget =
            loop_free_bytes > loop_auto_headroom ? loop_free_bytes - loop_auto_headroom : 0;
        constexpr std::size_t kLoopCapacitySlack = 128ULL << 20;
        // Runtime WDDM control prioritises free-memory headroom. A capacity that only just fits
        // startup (Qwen4 C4 cap3 leaves ~500 MiB vs WDDM low=700 MiB) would enter pressure and
        // trigger a runtime pool shrink for a few hundred MiB; choosing the next lower capacity
        // before load is cheaper and keeps T2/T3 semantics deterministic (observed cap3->2 frees
        // ~400 MiB, C4 T1/T2 outputs unchanged). Require projected post-startup free >= low+64MiB;
        // never reduce below 2. Explicit WDDM opt-out disables this margin.
        double wddm_low_mib = 700.0;
        const char* loop_margin_env = std::getenv("NINFER_LOOP_AUTOFIT_MARGIN");
        const bool loop_wddm_on =
            ninfer::controller_wddm_governor_enabled() &&
            !(loop_margin_env != nullptr && loop_margin_env[0] == '0' &&
              loop_margin_env[1] == '\0');
        if (const char* low_text = std::getenv("NINFER_WDDM_GOVERNOR_LOW_MIB");
            low_text != nullptr && *low_text != '\0') {
            const double parsed = std::atof(low_text);
            if (parsed > 0.0) wddm_low_mib = parsed;
        }
        const std::size_t loop_low_water =
            loop_wddm_on
                ? static_cast<std::size_t>((wddm_low_mib + 64.0) * 1048576.0)
                : 0U;
        // Startup measurement notes (C4 clean, 2026-12-21): before the pools the planner sees
        // ~19 GiB free; the recipe already reserves a ~16 GiB expert pool and the KV/StateImage
        // plan ~1.9 GiB, leaving ~1.1 GiB at startup and ~0.5 GiB after warmup (WDDM low=700).
        // Predict the post-startup free by subtracting the explicit expert-pool reservation too,
        // plus 512 MiB of warmup/scratch drain; without these the minimum-KV-only prediction was
        // ~17 GiB and never reduced C4 cap3. options.expert_cache_bytes is in bytes (MiB<<20) and
        // kExpertCacheAuto is a sentinel, excluded here.
        // Measured on Qwen4 C4: free at this planning point 20.7 GiB -> post-startup 1.14 GiB
        // (unaccounted runtime/QSA/PLE/state allocations ~0.87 GiB beyond the expert pool + KV
        // reservation) -> post-warmup/request WDDM sample ~0.45 GiB (another ~0.68 GiB). The
        // 1344 MiB total safety offset is that observed startup+warmup drain (total threshold
        // low+64+1344); cap3 predicted 2.01 GiB fails, cap2 predicted ~2.38 GiB passes and sits
        // at ~0.92 GiB observed free, above WDDM low=700.
        constexpr std::size_t kLoopWarmupSlack = 1344ULL << 20;
        const std::size_t loop_expert_pool_bytes =
            options.expert_cache_bytes != 0 &&
                    options.expert_cache_bytes != std::numeric_limits<std::size_t>::max()
                ? options.expert_cache_bytes
                : 0U;
        const std::uint32_t loop_logical_slots = static_cast<std::uint32_t>(
            std::min<std::uint64_t>(
                static_cast<std::uint64_t>(options.max_concurrency) +
                    options.context_cache.device_state_slots.value_or(options.max_concurrency),
                std::numeric_limits<std::uint32_t>::max()));
        const std::uint32_t loop_base_slots =
            models::text_arch::detail::device_state_image_slots(loop_logical_slots);
        const std::size_t loop_image_bytes = planner.state_image_bytes();
        for (;;) {
            const auto& loop_now = ninfer::loop::loop_adapter();
            const int cap = loop_now.num_passes;
            if (cap <= 2) { break; }
            const std::size_t minimum =
                planner.capacity_curve().minimum_device_reservation_bytes;
            const bool startup_fits =
                loop_budget != 0 && minimum + kLoopCapacitySlack <= loop_budget;
            // Predict free memory after the automatic KV solve, not the minimum startup bill:
            // auto KV fills up to the budget, so post-plan free is free - min(max_kv_reservation,
            // budget). This is what catches Qwen4 C4 cap3 (~500 MiB left vs WDDM low=700) before
            // the runtime governor would have to shrink the pool. The reservation at maximum KV
            // pages includes this capacity's loop KV/StateImage mirror multiplier.
            const auto& kv_curve = planner.capacity_curve();
            const std::size_t kv_max_reservation =
                kv_curve.reservation_bytes(kv_curve.maximum_main_page_groups);
            const std::size_t predicted_used =
                loop_budget != 0 ? std::min(kv_max_reservation, loop_budget) : 0;
            const std::size_t predicted_free =
                loop_free_bytes > predicted_used + loop_expert_pool_bytes
                    ? loop_free_bytes - predicted_used - loop_expert_pool_bytes
                    : 0;
            std::fprintf(stderr,
                         "[loop] auto capacity check: cap=%d free=%zu budget=%zu headroom=%zu "
                         "min=%zu kv_max_reservation=%zu expert_pool=%zu predicted_free=%zu "
                         "low_water=%zu warmup_slack=%zu wddm_margin=%d\n",
                         cap, loop_free_bytes, loop_budget, loop_auto_headroom, minimum,
                         kv_max_reservation, loop_expert_pool_bytes, predicted_free,
                         loop_low_water, kLoopWarmupSlack, loop_wddm_on ? 1 : 0);
            std::fflush(stderr);
            const bool low_water_ok =
                loop_low_water == 0 ||
                predicted_free >= loop_low_water + kLoopWarmupSlack;
            if (startup_fits && low_water_ok) { break; }
            const std::size_t per_pass =
                loop_image_bytes * static_cast<std::size_t>(loop_base_slots);
            int next = cap;
            if (!startup_fits && per_pass != 0 && loop_budget != 0) {
                const std::size_t over =
                    minimum + kLoopCapacitySlack > loop_budget
                        ? minimum + kLoopCapacitySlack - loop_budget
                        : 0;
                const std::size_t drop = (over + per_pass - 1) / per_pass;
                next = std::max(2, cap - static_cast<int>(std::min<std::size_t>(drop, 64)));
            }
            if (next >= cap) { next = cap - 1; }
            const int startup_default = std::min(loop_now.default_passes, next);
            const std::string cap_text = std::to_string(next);
            const std::string passes_text = std::to_string(startup_default);
#if defined(_WIN32)
            _putenv_s("NINFER_LOOP_MAX_PASSES", cap_text.c_str());
            _putenv_s("NINFER_LOOP_PASSES", passes_text.c_str());
#else
            setenv("NINFER_LOOP_MAX_PASSES", cap_text.c_str(), 1);
            setenv("NINFER_LOOP_PASSES", passes_text.c_str(), 1);
#endif
            std::string auto_summary, auto_err;
            if (!ninfer::loop::loop_runtime_from_env(fit_layers, fit_embd, fit_hc,
                                                     auto_summary, auto_err)) {
                throw std::runtime_error(
                    auto_err.empty() ? "loop: auto capacity reload failed" : auto_err);
            }
            std::fprintf(stderr,
                 "[loop] auto capacity: lanes=%u base_state_slots=%u image_bytes=%zu "
                 "available=%zu headroom=%zu min_at_T%d=%zu projected_free=%zu low_water=%zu "
                 "wddm_on=%d -> T=%d (default=%d)\n",
                 options.max_concurrency, loop_base_slots, loop_image_bytes,
                 loop_free_bytes, loop_auto_headroom, cap, minimum,
                 predicted_free,
                 loop_low_water, loop_wddm_on ? 1 : 0, next, startup_default);
            std::fflush(stderr);
            planner = models::text_arch::make_sequence_planner(instance->parameters, device,
                                                               options);
        }
    }
    trace_step("capacity_curve");
    auto capacity_curve = planner.capacity_curve();
    trace_step("free_device_bytes");
    trace_step("free_device_bytes");
    // P7.1 (V10-55): the KV plan is a named function rather than a lambda inside a lambda, because
    // the capacity re-solve below has to price the arena a SECOND time - against the budget the
    // expert pool just won - and it must use the same curve, the same residency strides and the same
    // slack as the first attempt. Two pricing paths would make the two plans incomparable.
    const auto weights_bytes = instance->model->storage_stats().device_capacity_bytes;
    const auto conservative =
        current_free_device_bytes(options.wddm_evictable_budget, weights_bytes);
    // port (sm_89): the residency split measured from the real layout. A model with no
    // full-attention pages reports a zero payload stride and keeps the fully resident plan.
    trace_step("residency_strides");
    KvResidencyStrides strides = planner.residency_strides();
    strides.tier_minimum_residency = true;
    // P1c: the Host budget the non-resident payload has to fit in. A named --host-context-mib
    // binds; when it is absent the plan's own default is the figure (that default is still
    // "8 GiB of KV plus eight StateImages"). The StateImage replicas are owed out of the same
    // arena, so they come off the top: what is left is what can back logical pages. Zero means the
    // Host tier is off (--host-context-mib 0), and then nothing may be tiered.
    const std::size_t host_state_reserve = 8 * planner.state_image_bytes();
    const std::size_t host_context_budget =
        options.context_cache.host_capacity_bytes.value_or(
            8ULL * 1024 * 1024 * 1024 + host_state_reserve);
    const std::size_t base_host_kv_budget =
        host_context_budget > host_state_reserve ? host_context_budget - host_state_reserve : 0;
    std::size_t host_kv_budget = base_host_kv_budget;
    const bool tiering_allowed = kv_host_residency_requested(options) && base_host_kv_budget != 0;
    const bool tiered_mode =
        tiering_allowed && strides.payload_bytes_per_resident_page_group != 0;
    // task-33: unified three-tier plan (VRAM + RAM first; SSD request accounting). The Host tier
    // is solved BEFORE host_kv_budget is applied:
    //   1. fixed pinned host claims: QSA pinned window/slot table/host index, prefill staging,
    //      host state replicas;
    //   2. host expert arena (NINFER_EXPERT_HOST_ARENA_MB: the q4native recipe defaults it to
    //      19000 MiB) as later_host_bytes;
    //   3. host KV through Strata's fit/spill ceiling (host_kv_budget_ceiling) on the remaining
    //      RAM, plus the Windows commit and WDDM shared-memory ceilings.
    // later_host_bytes is now ALWAYS effective for the derived default (was opt-in under
    // NINFER_HOST_KV_EXPERT_RESERVE); NINFER_HOST_KV_EXPERT_RESERVE=0 remains an explicit A/B
    // opt-out. An explicit --host-context-mib / --host-arena value is never rewritten:
    // host_context_budget_was_derived is false for it, so the solver reports the explicit request
    // (and any ceiling gap) without capping it. The automatic cap is tentative: if the capped
    // plan cannot serve max_context, the resolution below restores the derived base budget, so
    // the 19000 MiB / full-pin=1 / 1300 MiB standards are unchanged.
    TierBudgetInput tier_input;
    switch (controller_mode()) {
    case ControllerMode::Stable: tier_input.mode = TierPolicyMode::stable; break;
    case ControllerMode::Performance: tier_input.mode = TierPolicyMode::performance; break;
    case ControllerMode::Auto: break;
    }
#if defined(_WIN32)
    constexpr bool tier_windows_host = true;
#else
    constexpr bool tier_windows_host = false;
#endif
    tier_input.vram.windows_host = tier_windows_host;
    tier_input.ram.is_windows = tier_windows_host;
    tier_input.ram.total_phys_ram_bytes = current_total_physical_bytes();
    tier_input.ram.avail_host_ram_bytes = current_free_host_bytes();
    {
        const std::uint64_t commit_available = current_commit_available_bytes();
        tier_input.ram.commit_avail_bytes = commit_available;
        tier_input.ram.commit_known = commit_available != 0;
    }
#if defined(_WIN32)
    {
        const WddmSharedSegmentFacts shared = current_wddm_shared_segment_for_cuda_device();
        if (shared.measured) {
            tier_input.ram.wddm_shared_budget_bytes = shared.budget_bytes;
            tier_input.ram.wddm_shared_usage_bytes = shared.usage_bytes;
        }
    }
#endif
    const auto tier_env_truthy = [](const char* name) {
        const char* value = std::getenv(name);
        return value != nullptr && *value != '\0' && value[0] != '0';
    };
    const auto tier_env_u64 = [](const char* name) -> std::uint64_t {
        const char* value = std::getenv(name);
        if (value == nullptr || *value == '\0') { return 0; }
        return std::strtoull(value, nullptr, 10);
    };
    std::uint64_t tier_arena_bytes = 0;
    {
        const std::uint64_t arena_mib = tier_env_u64("NINFER_EXPERT_HOST_ARENA_MB");
        if (arena_mib != 0 && arena_mib <= (std::numeric_limits<std::uint64_t>::max() >> 20)) {
            tier_arena_bytes = arena_mib << 20;
        }
    }
    tier_input.ram.host_arena_bytes = tier_arena_bytes;
    tier_input.ram.host_arena_explicit = tier_arena_bytes != 0;
    tier_input.ram.host_arena_pinned_bytes =
        tier_env_truthy("NINFER_HOST_FULL_PIN") ? tier_arena_bytes : 0;
    tier_input.ram.state_host_bytes = host_state_reserve;
    tier_input.ram.staging_bytes =
        options.purpose == EnginePurpose::Generation ? kTierPrefillStagingBytes : 0;
    std::uint64_t tier_qsa_backing_bytes = 0;
    std::uint64_t tier_qsa_index_device_bytes = 0;
    {
        const bool qsa_host_tier_on = tier_env_truthy("NINFER_QSA_HOST_TIER");
        if (qsa_streamed_enabled(controller_mode(), options.max_context) && qsa_host_tier_on) {
            // plan was moved into materialize_model, so use the copy saved before the move.
            const auto& tier_text = tier_text_config;
            const std::uint32_t qsa_layers = tier_text.indexed_attention_layers != 0
                                                 ? tier_text.indexed_attention_layers
                                                 : tier_text.full_attention_layers;
            const std::uint64_t blocks_per_row =
                (static_cast<std::uint64_t>(options.max_context) + 3U) / 4U;
            // task-102/R3: QSA's live table has max_concurrency x loop passes rows (startup.cpp
            // loop_kv_rows); using max_concurrency alone under-counted the slot table/backing by
            // the loop-pass factor and mispriced the window geometry for C1/C4.
            const auto& loop_now = ninfer::loop::loop_adapter();
            const std::uint64_t loop_passes =
                loop_now.loaded() && loop_now.num_passes > 0
                    ? static_cast<std::uint64_t>(loop_now.num_passes)
                    : 1ULL;
            const std::uint64_t table_rows =
                std::max<std::uint64_t>(1ULL, static_cast<std::uint64_t>(options.max_concurrency)) *
                loop_passes;
            const std::uint64_t qsa_n_blocks = table_rows * blocks_per_row;
            // R4b: startup compact index geometry. The physical StateImage slot count (controller
            // policy + NINFER_STATE_IMAGE_DEVICE_SLOTS) gives the effective base lanes; with the
            // opt-in compact flag the index planes cover only passes * active_lanes rows. Without
            // it (or without a valid state geometry) the historical full table is priced.
            const std::uint64_t qsa_logical_state_slots = std::min<std::uint64_t>(
                static_cast<std::uint64_t>(options.max_concurrency) +
                    options.context_cache.device_state_slots.value_or(options.max_concurrency),
                std::numeric_limits<std::uint32_t>::max());
            const std::uint32_t qsa_startup_state_slots =
                models::text_arch::detail::device_state_image_slots(
                    static_cast<std::uint32_t>(qsa_logical_state_slots));
            const bool q4 = tier_env_truthy("NINFER_QSA_INDEX_Q4");
            const bool fp8 = tier_env_truthy("NINFER_QSA_INDEX_FP8");
            const bool q8 = tier_env_truthy("NINFER_QSA_INDEX_Q8");
            const int index_bits = q4 ? 4 : (fp8 ? 1 : (q8 ? 8 : 0));
            const bool coarse_index =
                index_bits == 8 && tier_env_truthy("NINFER_QSA_INDEX_COARSE");
            const bool qsa_compact_rows =
                ops::detail::qsa::qsa_index_compact_rows_requested() &&
                !(coarse_index && (blocks_per_row & 3ULL) != 0ULL);
            const std::uint64_t qsa_index_active_lanes = std::min<std::uint64_t>(
                qsa_startup_state_slots, options.max_concurrency);
            const std::uint64_t qsa_index_mapped_lanes =
                qsa_compact_rows
                    ? ops::detail::qsa::qsa_index_bucket_lanes(
                          static_cast<std::uint32_t>(qsa_index_active_lanes),
                          options.max_concurrency)
                    : 0ULL;
            const std::uint64_t qsa_index_rows =
                qsa_compact_rows && qsa_index_mapped_lanes != 0
                    ? qsa_index_mapped_lanes * loop_passes
                    : table_rows;
            const std::uint64_t qsa_index_blocks = qsa_index_rows * blocks_per_row;
            const std::uint64_t block_bytes = kTierQsaBlockBytesDefault;
            const std::uint64_t requested_window = tier_env_u64("NINFER_QSA_HOST_TIER_WINDOW");
            std::uint64_t window_blocks = requested_window;
            if (window_blocks == 0) {
                window_blocks = std::min<std::uint64_t>(
                    qsa_n_blocks, qsa_host_tier_window_cap(controller_mode(), qsa_n_blocks));
            }
            if (window_blocks > qsa_n_blocks) { window_blocks = qsa_n_blocks; }
            tier_input.ram.qsa_window_explicit = requested_window != 0;
            tier_input.ram.qsa_pinned_window_bytes =
                static_cast<std::uint64_t>(qsa_layers) * window_blocks * block_bytes;
            // task-36: the plan never shrinks the QSA window. The runtime window is owned by
            // qsa_stream_runtime / task-28 and is not resized from this budget pass, so the floor
            // is the request itself (conservative, consistent plan). A caller that learns the
            // runtime floor can lower this deliberately.
            tier_input.ram.qsa_window_floor_bytes = tier_input.ram.qsa_pinned_window_bytes;
            tier_input.ram.qsa_slot_table_bytes = static_cast<std::uint64_t>(qsa_layers) *
                                                  qsa_n_blocks * sizeof(std::int32_t);
            if (coarse_index) {
                if (tier_env_truthy("NINFER_QSA_INDEX_LEAF_HOST")) {
                    tier_input.ram.qsa_host_index_bytes +=
                        static_cast<std::uint64_t>(qsa_layers) * qsa_index_blocks * 132ULL;
                }
                if (tier_env_truthy("NINFER_QSA_INDEX_COARSE_HOST")) {
                    tier_input.ram.qsa_host_index_bytes +=
                        static_cast<std::uint64_t>(qsa_layers) * (qsa_index_blocks / 4ULL) * 132ULL;
                }
            }
            const std::uint64_t backing_bytes = static_cast<std::uint64_t>(qsa_layers) *
                                               qsa_n_blocks * block_bytes;
            // task-102/R3: QSA leaf/coarse index planes are allocated outside the persistent layout
            // the startup `fixed` prices. Record their device/host split at plan time so the
            // telemetry and startup log never silently omit ~1650 MiB of C8 index VRAM.
            const std::uint64_t index_per_block =
                index_bits == 0 ? 256ULL : (index_bits == 4 ? 64ULL : 128ULL);
            const std::uint64_t index_scales_per_block =
                index_bits == 0 ? 0ULL : (index_bits == 4 ? 4ULL : 1ULL);
            const std::uint64_t leaf_index_bytes =
                static_cast<std::uint64_t>(qsa_layers) * qsa_index_blocks *
                (index_per_block + index_scales_per_block * sizeof(float));
            const std::uint64_t coarse_index_bytes =
                coarse_index ? static_cast<std::uint64_t>(qsa_layers) * (qsa_index_blocks / 4ULL) *
                                   132ULL
                             : 0ULL;
            const bool leaf_index_host =
                coarse_index && tier_env_truthy("NINFER_QSA_INDEX_LEAF_HOST");
            const bool coarse_index_host =
                coarse_index && tier_env_truthy("NINFER_QSA_INDEX_COARSE_HOST");
            const std::uint64_t index_host_bytes =
                (leaf_index_host ? leaf_index_bytes : 0ULL) +
                (coarse_index_host ? coarse_index_bytes : 0ULL);
            const std::uint64_t index_device_bytes =
                leaf_index_bytes + coarse_index_bytes - index_host_bytes;
            // W3: the compact R4b device index is a real fixed VRAM allocation. Price it into the
            // VRAM tier gate/fixed budget when the compact rows are active so the planner reserves
            // it instead of handing the freed bytes to EC or QSA slots. The full-row default path
            // keeps the historical outside-fixed accounting (no behaviour change with the switch
            // off); host-mapped planes are already priced in the RAM tier below.
            if (qsa_compact_rows && qsa_index_mapped_lanes != 0) {
                tier_qsa_index_device_bytes = index_device_bytes;
            }
            std::fprintf(stderr,
                         "[tier-plan] qsa memory (startup geometry; compact device index is "
                         "priced in VRAM fixed only when compact=1): "
                         "table_rows=%llu (max_concurrency=%u x loop_passes=%llu) n_blocks=%llu "
                         "index_rows=%llu/%llu (active_lanes=%llu mapped_lanes=%llu compact=%d) "
                         "slot_table=%.1f MiB pinned_window=%.1f MiB window_blocks=%llu | "
                         "index_leaf=%.1f MiB index_coarse=%.1f MiB index_device=%.1f MiB "
                         "index_host=%.1f MiB | backing_logical=%.1f MiB\n",
                         static_cast<unsigned long long>(table_rows), options.max_concurrency,
                         static_cast<unsigned long long>(loop_passes),
                         static_cast<unsigned long long>(qsa_n_blocks),
                         static_cast<unsigned long long>(qsa_index_rows),
                         static_cast<unsigned long long>(table_rows),
                         static_cast<unsigned long long>(qsa_index_active_lanes),
                         static_cast<unsigned long long>(qsa_index_mapped_lanes),
                         qsa_compact_rows ? 1 : 0,
                         static_cast<double>(tier_input.ram.qsa_slot_table_bytes) / 1048576.0,
                         static_cast<double>(tier_input.ram.qsa_pinned_window_bytes) / 1048576.0,
                         static_cast<unsigned long long>(window_blocks),
                         static_cast<double>(leaf_index_bytes) / 1048576.0,
                         static_cast<double>(coarse_index_bytes) / 1048576.0,
                         static_cast<double>(index_device_bytes) / 1048576.0,
                         static_cast<double>(index_host_bytes) / 1048576.0,
                         static_cast<double>(backing_bytes) / 1048576.0);
            std::fflush(stderr);
            if (tier_qsa_index_device_bytes != 0) {
                std::fprintf(stderr,
                             "[tier-plan] qsa compact index priced into VRAM fixed: %.1f MiB "
                             "(index_rows=%llu/%llu mapped_lanes=%llu; EC/KV solve reserves it)\n",
                             static_cast<double>(tier_qsa_index_device_bytes) / 1048576.0,
                             static_cast<unsigned long long>(qsa_index_rows),
                             static_cast<unsigned long long>(table_rows),
                             static_cast<unsigned long long>(qsa_index_mapped_lanes));
                std::fflush(stderr);
            }
            const char* file_env = std::getenv("NINFER_QSA_HOST_TIER_FILE");
            const bool file_mapping = backing_bytes >= (512ULL << 20) &&
                                      (file_env == nullptr || *file_env == '\0' ||
                                       std::strcmp(file_env, "0") != 0);
            if (file_mapping) { tier_qsa_backing_bytes = backing_bytes; }
        }
    }
    const char* reserve_env = std::getenv("NINFER_HOST_KV_EXPERT_RESERVE");
    const bool reserve_disabled =
        reserve_env != nullptr && reserve_env[0] == '0' && reserve_env[1] == '\0';
    const bool host_kv_auto_cap =
        host_context_budget_was_derived && base_host_kv_budget != 0 && !reserve_disabled;
    tier_input.ram.host_kv_explicit = !host_kv_auto_cap;
    tier_input.ram.host_kv_request_bytes = host_kv_auto_cap ? 0 : base_host_kv_budget;
    tier_input.ram.host_kv_auto_budget_bytes = host_kv_auto_cap ? base_host_kv_budget : 0;
    tier_input.ram.host_kv_min_bytes = 0;
    TierBudgetPlan tier_plan = solve_tier_budget(tier_input);
    bool          unified_host_kv_cap_applied = false;
    std::uint64_t unified_later_host_bytes    = tier_arena_bytes;
    if (host_kv_auto_cap && base_host_kv_budget != 0 &&
        tier_plan.ram.host_kv_grant_bytes < base_host_kv_budget) {
        unified_host_kv_cap_applied = true;
        host_kv_budget = static_cast<std::size_t>(tier_plan.ram.host_kv_grant_bytes);
        std::fprintf(stderr,
                     "[host-context] tier-plan host pre-reservation: host expert arena %llu MiB "
                     "first (later_host_bytes always effective; NINFER_HOST_KV_EXPERT_RESERVE=0 "
                     "opts out); derived host KV budget %llu -> %llu MiB (tentative; falls back "
                     "if max_context cannot be backed; ram.reason=%s fallback=%s)\n",
                     static_cast<unsigned long long>(tier_arena_bytes >> 20),
                     static_cast<unsigned long long>(base_host_kv_budget >> 20),
                     static_cast<unsigned long long>(host_kv_budget >> 20),
                     tier_plan.ram.reason, tier_plan.ram.fallback);
        std::fflush(stderr);
    }
    // Streamed QSA keeps its real KV in the QSA host tier (pinned window + RAM/page-cache/SSD
    // backing). The legacy paged plane is only the small auxiliary plane. Automatic capacity now
    // declares max_concurrency x max_context logical pages so C8+1M is admitted; keeping every
    // one of those pages device-resident costs ~300 MiB extra at C8+1M and pushed the
    // post-request free Device memory below the framework's [1200, 1300] MiB steady band. Cap
    // the Device-resident set at the curve minimum (one lane's max_context) and let the existing
    // residency/host-KV/SSD-spill machinery back the extra lanes from the Host arena. Explicit
    // capacity, non-tiered plans and non-streamed scenes keep their existing residency.
    // A loaded LOOP adapter with a graph plan overrides that cap: full KV residency is what
    // clears the model_instance.cpp graph guard below, and the expert cache is trimmed to pay for
    // the extra resident pages without pushing the card into WDDM pressure. This covers both the
    // T>=2 mapped-host-index plan and, since task-74, the T=1 Device-index DFlash2 hybrid Finish
    // capture plan.
    bool loop_graph_full_kv = false;
    if (options.kv_capacity.mode == KvCapacityMode::Automatic && tiered_mode &&
        qsa_streamed_enabled(controller_mode(), options.max_context)) {
        const char* const qsa_host_tier = std::getenv("NINFER_QSA_HOST_TIER");
        const bool qsa_host_tier_on =
            qsa_host_tier != nullptr && qsa_host_tier[0] != '\0' && qsa_host_tier[0] != '0';
        if (qsa_host_tier_on) {
            // T>=2 / explicit host-index launches keep the full-KV plan. The stock T=1 bypass
            // keeps the v1.2.1 Device index planes (no mapped-host index), so full-KV for T1 is
            // requested only by the task-74 DFlash2 hybrid Finish capture: the hybrid threshold
            // keeps wide frontiers on the eager path, so the captured envelopes stay short and
            // the 576 MiB trim below still fits. With hybrid off or threshold 0 this stays on the
            // round-9 engine plan (auto KV cap, KV residency guard skips the graph, eager).
            const bool index_planes_host =
                tier_env_truthy("NINFER_QSA_INDEX_LEAF_HOST") &&
                tier_env_truthy("NINFER_QSA_INDEX_COARSE_HOST");
            const bool dflash2_hybrid_finish_graph =
                options.speculative.backend == SpeculativeBackend::DFlash2 &&
                graph_feature_enabled("NINFER_SPEC_GRAPH") &&
                models::text_arch::detail::dflash2_finish_graph_capture_requested();
            loop_graph_full_kv =
                ninfer::loop::loop_adapter().loaded() && options.use_cuda_graph &&
                (index_planes_host || dflash2_hybrid_finish_graph);
            if (loop_graph_full_kv && dflash2_hybrid_finish_graph && !index_planes_host) {
                std::fprintf(stderr,
                             "[graph] hybrid: T=1 Device-index full-KV graph enabled for DFlash2 "
                             "Finish (max_frontier=%u; wider frontiers run eagerly, "
                             "NINFER_DFLASH2_FINISH_GRAPH_MAX_FRONTIER)\n",
                             models::text_arch::detail::dflash2_finish_graph_max_frontier());
                std::fflush(stderr);
            }
            if (!loop_graph_full_kv) {
                // task-103: the streamed-QSA legacy paged KV planes are dummy pages (real KV
                // lives in QsaStreamRuntime's host tier). When EVERY full-attention layer is
                // indexed, the dummy plane is the only paged KV payload, so keep all declared
                // logical pages Device-resident whenever the extra dummy payload above the curve
                // minimum is within the threshold (default 192 MiB; NINFER_KV_DUMMY_RESIDENT_MAX_MIB
                // overrides) AND the startup effective physical StateImage base slots are 1..2
                // (state-profile small band / C1-C2 / operator state override 1-2). GPU validation
                // showed state=8's captured whole-step graph is slower than the minimum-capped
                // eager path, so state>=3 (e.g. C5..C8 near state=c) always keeps the minimum cap.
                const std::uint64_t minimum_pages = capacity_curve.minimum_main_page_groups;
                const std::uint64_t maximum_pages = capacity_curve.maximum_main_page_groups;
                const std::uint64_t extra_pages =
                    maximum_pages > minimum_pages ? maximum_pages - minimum_pages : 0ULL;
                const bool all_full_attention_indexed =
                    tier_text_config.full_attention_layers != 0U &&
                    tier_text_config.indexed_attention_layers ==
                        tier_text_config.full_attention_layers;
                const std::uint64_t payload_stride =
                    strides.payload_bytes_per_resident_page_group;
                const std::uint64_t max_extra_bytes =
                    ninfer::controller_recipe_kv_dummy_resident_max_bytes();
                // Same source as EngineCore::startup_state_base_slots_: effective physical base
                // StateImage slots after controller policy + operator NINFER_STATE_IMAGE_DEVICE_SLOTS.
                const std::uint64_t logical_state_slots = std::min<std::uint64_t>(
                    static_cast<std::uint64_t>(options.max_concurrency) +
                        options.context_cache.device_state_slots.value_or(options.max_concurrency),
                    std::numeric_limits<std::uint32_t>::max());
                const std::uint32_t startup_state_slots =
                    models::text_arch::detail::device_state_image_slots(
                        static_cast<std::uint32_t>(logical_state_slots));
                const bool dummy_all_resident =
                    ninfer::controller_streamed_qsa_dummy_kv_device_resident(
                        all_full_attention_indexed, extra_pages, payload_stride, max_extra_bytes,
                        startup_state_slots);
                if (dummy_all_resident) {
                    std::fprintf(stderr,
                                 "[kv-tier] streamed-QSA dummy KV: all %u full-attention layers "
                                 "indexed, extra=%llu page(s) x %llu B = %llu B <= %llu B "
                                 "(NINFER_KV_DUMMY_RESIDENT_MAX_MIB), startup_state_slots=%u "
                                 "(<=2 small band); keep all logical pages "
                                 "device-resident (host_payload=0; graph capture allowed)\n",
                                 tier_text_config.full_attention_layers,
                                 static_cast<unsigned long long>(extra_pages),
                                 static_cast<unsigned long long>(payload_stride),
                                 static_cast<unsigned long long>(extra_pages * payload_stride),
                                 static_cast<unsigned long long>(max_extra_bytes),
                                 startup_state_slots);
                    std::fflush(stderr);
                } else {
                    strides.resident_cap_page_groups = capacity_curve.minimum_main_page_groups;
                    std::fprintf(stderr,
                                 "[kv-tier] streamed-QSA dummy KV: keep minimum resident cap "
                                 "(all_indexed=%d extra=%llu page(s) x %llu B = %llu B, "
                                 "threshold=%llu B, startup_state_slots=%u%s)\n",
                                 all_full_attention_indexed ? 1 : 0,
                                 static_cast<unsigned long long>(extra_pages),
                                 static_cast<unsigned long long>(payload_stride),
                                 static_cast<unsigned long long>(extra_pages * payload_stride),
                                 static_cast<unsigned long long>(max_extra_bytes),
                                 startup_state_slots,
                                 startup_state_slots > 2U ? "; state>=3 keeps minimum cap"
                                                          : "; extra over threshold");
                    std::fflush(stderr);
                }
            }
        }
    }
    const KvResidencySlackChoice slack_choice = kv_residency_slack_bytes();
    const std::size_t residency_slack = tiered_mode ? slack_choice.bytes : 0;
    // V10-01 (T156): the StateImage geometry already exists before the Program does - it is the
    // planner's `PersistentLayout::state_images` - so the context pool's three ledgers are sized
    // together here instead of being quoted after the allocation they did not shape. The anchor
    // `capacity_curve` prices is the full minimum plan, plus its own workspace. P1a: the layout now
    // allocates only the PHYSICAL Device images (startup.cpp asks device_state_image_slots() for
    // them), so this anchor has to price exactly that count - pricing the logical set
    // (`max_concurrency + extra`) is what over-reserved 3.13 GB for eight lanes. The images beyond
    // the physical count live in the Host tier the context cache already prices and are paged back
    // on demand. Nothing in this tree supplies a checkpoint interval, so the checkpoint target stays
    // at the anchor's slot count; a real interval would also have to rebuild the sequence layout
    // with the slots it wants, because that layout is what allocates them.
    const std::size_t state_image_bytes = planner.state_image_bytes();
    trace_step("kv_plan_print");
    const std::uint32_t logical_state_slots = static_cast<std::uint32_t>(std::min<std::uint64_t>(
        static_cast<std::uint64_t>(options.max_concurrency) +
            options.context_cache.device_state_slots.value_or(options.max_concurrency),
        std::numeric_limits<std::uint32_t>::max()));
    const std::uint32_t anchor_state_slots =
        models::text_arch::detail::device_state_image_slots(logical_state_slots);
    // P0: the two terms the residency failure only gave as a sum. `minimum` is what the fully
    // resident curve prices at its smallest page count; `state_images` is the same layout's slot
    // bill, so the two together say whether the anchor is images or payload.
    std::fprintf(stderr,
                 "[kv-plan] lanes=%u extra_slots=%d anchor_slots=%u state_image_bytes=%zu "
                 "state_images=%zu logical_slots=%u | minimum=%zu minimum_payload=%zu maximum=%u "
                 "mode=%s tiering=%d host_kv_budget=%zu\n",
                 options.max_concurrency,
                 options.context_cache.device_state_slots.value_or(options.max_concurrency),
                 anchor_state_slots, state_image_bytes,
                 state_image_bytes * static_cast<std::size_t>(anchor_state_slots),
                 logical_state_slots,
                 capacity_curve.minimum_device_reservation_bytes,
                 capacity_curve.minimum_main_page_groups *
                     strides.payload_bytes_per_resident_page_group,
                 capacity_curve.maximum_main_page_groups,
                 options.kv_capacity.mode == KvCapacityMode::Automatic ? "auto" : "explicit",
                 tiered_mode ? 1 : 0, host_kv_budget);
    std::fflush(stderr);
    const ContextCapacityCurve joint_capacity_curve{
        .kv                              = capacity_curve,
        .minimum_state_slots             = anchor_state_slots,
        .bytes_per_additional_state_slot = state_image_bytes,
        .workspace_bytes                 = 0,
        .control_bytes_per_page_group    = 0,
        .control_bytes_per_state_slot    = 0,
    };
    // The anchor above already holds the configured extra slots, so the joint cache must not ask
    // for them again. That also keeps the checkpoint target off (it needs a non-null slot count
    // and a nonzero interval, neither of which this path has).
    ContextCacheOptions joint_cache = options.context_cache;
    joint_cache.device_state_slots.reset();
    // Only automatic sizing is joint: a pinned capacity is the caller's number, and a model with
    // no StateImage stride has nothing to price on the state account.
    const bool joint_sizing =
        options.kv_capacity.mode == KvCapacityMode::Automatic && state_image_bytes != 0;

    const auto plan_kv_at = [&](std::size_t budget,
                                std::size_t automatic_headroom) -> KvCapacityResolution {
        KvCapacityPolicy policy = options.kv_capacity;
        policy.automatic_headroom_bytes = automatic_headroom;
        if (!tiered_mode) {
            if (joint_sizing) {
                return resolve_context_capacity(policy, joint_cache,
                                                joint_capacity_curve, budget,
                                                /*checkpoint_interval=*/0);
            }
            return resolve_kv_capacity(policy, capacity_curve, budget);
        }
        const std::size_t held_back = residency_slack + automatic_headroom;
        const std::size_t usable = budget > held_back ? budget - held_back : 0;
        // P1c: an Automatic policy is solved here too - logical = max_concurrency x max_context,
        // Device pages from what is left after weights/graph/workspace, Host pages from the Host
        // arena budget. Only the residency split adapts; the Host budget bounds how much of the
        // declared capacity can be backed at all.
        const auto tiered        = resolve_kv_capacity_with_residency(
            policy, capacity_curve, strides, usable, host_kv_budget);
        KvCapacityResolution out;
        out.mode                     = options.kv_capacity.mode;
        out.main_page_groups         = tiered.logical_page_groups;
        out.declared_page_groups     = tiered.declared_page_groups;
        out.maximum_main_page_groups = capacity_curve.maximum_main_page_groups;
        out.resolved_tokens = capacity_curve.resolved_tokens(tiered.logical_page_groups);
        out.logical_page_groups  = tiered.logical_page_groups;
        out.resident_page_groups = tiered.resident_page_groups;
        out.device_kv_payload_bytes =
            strides.payload_bytes_per_resident_page_group *
            static_cast<std::size_t>(tiered.resident_page_groups);
        out.host_kv_payload_bytes = tiered.host_payload_bytes;
        out.kv_host_residency_active =
            tiered.residency_active && tiered.resident_page_groups != tiered.logical_page_groups;
        out.minimum_runtime_reservation_bytes = capacity_curve.minimum_device_reservation_bytes;
        out.bytes_per_additional_main_page_group =
            capacity_curve.bytes_per_additional_main_page_group;
        out.runtime_reservation_bytes     = tiered.device_reservation_bytes;
        out.available_after_weights_bytes = usable;
        out.automatic_headroom_bytes      = automatic_headroom;
        out.planned_slack_bytes           = usable - tiered.device_reservation_bytes;
        out.residency_slack_bytes         = residency_slack;
        out.host_budget_bytes             = host_kv_budget;
        return out;
    };
    const std::size_t configured_auto_headroom = options.kv_capacity.automatic_headroom_bytes;
    // Automatic KV sizing's headroom is a "when it fits" sizing target, not a hard reservation. A
    // loaded LOOP adapter can add a second StateImage / KV table row / QSA row to the startup plan;
    // with the default 1 GiB headroom the WDDM budget then misses the anchor by a few hundred MiB,
    // construct_model() falls back to host-RAM experts, the expert pool can no longer hold every
    // layer, and ordinary graph capture is skipped. Use the headroom as the last sizing lever
    // before that fallback: retry the same budget with zero automatic headroom, which keeps the
    // resident-expert plan and the graph capturable. Explicit capacity/headroom and the
    // NINFER_NO_WDDM_EVICTABLE diagnostic opt-out keep their old behaviour.
    //
    // The framework's steady-state free-VRAM standard stays untouched: the Auto expert-pool band
    // is [1200, 1300] MiB (expert_path_control.h pool_headroom_policy_for, WDDM LOW=850 MiB).
    // The tiered plan already holds back `residency_slack` (auto = device/12 = 2 GiB on 24 GB for
    // C1; the C>1 family default is 512 MiB). The retry may only lower the additional automatic
    // headroom to what is needed to keep `residency_slack + headroom >= 1300 MiB`: C1 (2046 MiB
    // slack) keeps the historical 0 MiB retry, C>1 (512 MiB slack) would retry with 788 MiB.
    // A non-tiered plan (no residency holdback) cannot keep the 1300 MiB band with its 1024 MiB
    // default, so it never relaxes; the default headroom itself (1 GiB) is not changed.
    constexpr std::size_t kSteadyFreeBandHighBytes = 1300ULL << 20;
    const auto relax_auto_headroom = [&](const std::invalid_argument& error,
                                         std::size_t budget) -> KvCapacityResolution {
        if (options.kv_capacity.mode != KvCapacityMode::Automatic ||
            configured_auto_headroom != ninfer::kDefaultKvSizingHeadroomBytes ||
            !kv_capacity_shortage(error)) {
            throw error;
        }
        const std::size_t retry_headroom = kSteadyFreeBandHighBytes > residency_slack
                                               ? kSteadyFreeBandHighBytes - residency_slack
                                               : 0;
        if (retry_headroom >= configured_auto_headroom) { throw error; }
        std::fprintf(stderr,
                     "[kv-tier] auto KV sizing: the plan does not fit with the default %zu MiB "
                     "automatic headroom; retrying the same budget with %zu MiB headroom "
                     "(residency slack %zu MiB -> planned holdback %zu MiB >= 1300 MiB band)\n",
                     configured_auto_headroom >> 20, retry_headroom >> 20,
                     residency_slack >> 20, (residency_slack + retry_headroom) >> 20);
        std::fflush(stderr);
        return plan_kv_at(budget, retry_headroom);
    };
    auto compute_resolution = [&]() -> KvCapacityResolution {
        // A tiered plan is priced against what the driver can give back WITHOUT taking pages away
        // from somebody else. The WDDM evictable budget below deliberately plans into memory the
        // driver then has to reclaim, and reclaiming it from this process means paging the KV pool -
        // measured on the 256K dense arm as 18 tok/s prefill against 2,826.
        //
        // P1c: the one exception is a plan that cannot pay even its own FIXED part (workspace, graph
        // allowance, the non-KV persistent layout, the StateImages). That plan has no page to give
        // up - tiering cannot make it fit - so the same single WDDM retry the fully resident path
        // uses is taken, and both budgets are printed. A degraded logical capacity is not a reason
        // to retry: it is the budget answering honestly.
        if (tiered_mode) {
            try {
                return plan_kv_at(conservative, configured_auto_headroom);
            } catch (const std::invalid_argument& error) {
                if (!(kv_capacity_shortage(error) || kv_capacity_backing_refusal(error)) ||
                    std::getenv("NINFER_NO_WDDM_EVICTABLE") != nullptr) {
                    throw;
                }
                const auto optimistic = current_free_device_bytes(true, weights_bytes);
                if (optimistic <= conservative) { throw; }
                std::fprintf(stderr,
                             "[kv-tier] the plan does not fit the honest budget (%zu bytes free); "
                             "planning against the WDDM evictable budget (%zu bytes) - resident pages "
                             "the driver reclaims will page\n",
                             conservative, optimistic);
                std::fflush(stderr);
                try {
                    return plan_kv_at(optimistic, configured_auto_headroom);
                } catch (const std::invalid_argument& retry_error) {
                    return relax_auto_headroom(retry_error, optimistic);
                }
            }
        }
        try {
            return plan_kv_at(conservative, configured_auto_headroom);
        } catch (const std::invalid_argument& error) {
            // The instantaneous free count is not what the driver can actually give back. When
            // the plan misses it, fall back once to the WDDM evictable budget (total minus the
            // weights this process must keep, minus a display floor). That starts the run, but
            // the pages it forces the driver to evict do cost decode throughput, so it is a
            // second attempt rather than the default.
            if (!kv_capacity_shortage(error) ||
                std::getenv("NINFER_NO_WDDM_EVICTABLE") != nullptr) {
                throw;
            }
            const auto optimistic = current_free_device_bytes(true, weights_bytes);
            if (optimistic <= conservative) { throw; }
            std::fprintf(stderr,
                         "[budget] device memory is tight (%zu bytes free); planning against the "
                         "WDDM evictable budget (%zu bytes) - paging may slow decode\n",
                         conservative, optimistic);
            std::fflush(stderr);
            try {
                return plan_kv_at(optimistic, configured_auto_headroom);
            } catch (const std::invalid_argument& retry_error) {
                return relax_auto_headroom(retry_error, optimistic);
            }
        }
    };
    KvCapacityResolution resolution;
    if (unified_host_kv_cap_applied) {
        try {
            resolution = compute_resolution();
            if (resolution.resolved_tokens < options.max_context) {
                throw std::invalid_argument(
                    "the host KV budget cannot back the configured max_context");
            }
        } catch (const std::invalid_argument& error) {
            std::fprintf(stderr,
                         "[host-context] tier-plan host pre-reservation cannot back this plan "
                         "(host KV %llu MiB after host arena %llu MiB / QSA pinned / staging / "
                         "state claims: %s); restoring the derived default host KV budget %llu MiB\n",
                         static_cast<unsigned long long>(host_kv_budget >> 20),
                         static_cast<unsigned long long>(unified_later_host_bytes >> 20),
                         error.what(),
                         static_cast<unsigned long long>(base_host_kv_budget >> 20));
            std::fflush(stderr);
            host_kv_budget              = base_host_kv_budget;
            unified_host_kv_cap_applied = false;
            resolution                  = compute_resolution();
        }
    } else {
        resolution = compute_resolution();
    }
    if (unified_host_kv_cap_applied) {
        std::fprintf(stderr,
                     "[host-context] tier-plan host pre-reservation kept: host expert arena "
                     "%llu MiB holds host RAM first; host KV budget %llu -> %llu MiB; resolved "
                     "%llu tokens (%u logical / %u resident page groups, host KV payload %llu MiB)\n",
                     static_cast<unsigned long long>(unified_later_host_bytes >> 20),
                     static_cast<unsigned long long>(base_host_kv_budget >> 20),
                     static_cast<unsigned long long>(host_kv_budget >> 20),
                     static_cast<unsigned long long>(resolution.resolved_tokens),
                     resolution.logical_page_groups, resolution.resident_page_groups,
                     static_cast<unsigned long long>(resolution.host_kv_payload_bytes >> 20));
        std::fflush(stderr);
    }
    // The same instant the plan was priced against: after the weights, before the expert pool and
    // the KV/state pools exist. Comparing this against free_after_startup_bytes is what tells
    // "the device changed under us" apart from "we spent it ourselves".
    resolution.available_after_startup_bytes = current_free_device_bytes(
        options.wddm_evictable_budget, instance->model->storage_stats().device_capacity_bytes);
    // port (sm_89): request admission and output clamping both run against max_context, so the
    // arena must never resolve below it. The capacity curve guarantees this structurally - its
    // minimum is max(page_count(max_context), max_concurrency) and the degradation path in
    // kv_capacity.cpp never drops below that minimum - but this is the one place where both
    // numbers meet, and the invariant is too load-bearing to leave implicit.
    if (resolution.resolved_tokens < options.max_context) {
        throw std::logic_error(
            "resolved KV capacity of " + std::to_string(resolution.resolved_tokens) +
            " tokens cannot serve the configured max_context of " +
            std::to_string(options.max_context) + " tokens");
    }
    // A LOOP-loaded graph plan (T>=2 host-index, or the T=1 DFlash2 hybrid Finish capture with
    // Device index planes) keeps every logical KV page on the Device; pay for those pages by
    // trimming the expert cache. The default trim is 576 MiB; NINFER_LOOP_GRAPH_EC_TRIM_MB
    // overrides it in MiB and 0 disables the trim. The host-leg partition absorbs the smaller
    // pool, so every layer still has a graphable seat. Round 9 measured the T=1 Device-index
    // full-KV + 576 MiB trim plan at free_after=6107 MiB in [tier-plan], free_after_mib=3806.5
    // after QSA init and +525.7 MiB graph capture for all six profiles; hybrid captures fewer.
    if (loop_graph_full_kv && !resolution.kv_host_residency_active &&
        options.expert_cache_bytes != 0 &&
        options.expert_cache_bytes != std::numeric_limits<std::size_t>::max()) {
        const std::size_t extra_kv_bytes =
            static_cast<std::size_t>(resolution.resident_page_groups -
                                     capacity_curve.minimum_main_page_groups) *
            strides.payload_bytes_per_resident_page_group;
        const std::size_t default_trim_bytes = extra_kv_bytes == 0 ? 0 : (576ULL << 20);
        std::size_t trim_mib = default_trim_bytes >> 20;
        if (const char* trim_env = std::getenv("NINFER_LOOP_GRAPH_EC_TRIM_MB");
            trim_env != nullptr && *trim_env != '\0') {
            const long parsed = std::strtol(trim_env, nullptr, 10);
            if (parsed >= 0) { trim_mib = static_cast<std::size_t>(parsed); }
        }
        const std::size_t trim_bytes = trim_mib << 20;
        const std::size_t min_pool = 1024ULL << 20;
        std::size_t applied = 0;
        if (trim_bytes != 0 && options.expert_cache_bytes > min_pool + trim_bytes) {
            options.expert_cache_bytes -= trim_bytes;
            applied = trim_bytes;
        }
        std::fprintf(stderr,
                     "[loop] graph: KV fully resident %u/%u page(s) (+%zu MiB device); "
                     "expert cache %zu -> %zu MiB (trim %zu MiB, NINFER_LOOP_GRAPH_EC_TRIM_MB)\n",
                     resolution.resident_page_groups, resolution.logical_page_groups,
                     extra_kv_bytes >> 20,
                     (options.expert_cache_bytes + applied) >> 20,
                     options.expert_cache_bytes >> 20, applied >> 20);
        std::fflush(stderr);
    }
    // task-36: hard VRAM gate + unified [tier-plan] line (key=value, all MiB). The tier solver is
    // no longer just an accounting read:
    //   * the real EC floor (one expert window = entry_bytes * widest bank) is passed;
    //   * EC drops to that floor first, then an automatic tiered KV plan may give up Device pages
    //     (re-solved with a smaller Device budget; max_context and the host KV budget are kept);
    //   * the 1300 MiB free band (WDDM LOW 850 floor) is enforced; below that the startup is
    //     rejected with the exact reason/deficit;
    //   * explicit EC is trimmed to the solver grant with a [tier-gate] line (never silent);
    //     explicit KV is never rewritten - an infeasible plan is rejected.
    // attach_expert_cache() repeats the gate with the actual free-VRAM reading and the same floor.
    const std::uint64_t expert_cache_floor_bytes =
        (options.expert_cache_bytes != 0) ? expert_cache_window_floor_bytes(*instance) : 0;
    bool kv_device_reduction_allowed =
        tiered_mode && options.kv_capacity.mode == KvCapacityMode::Automatic &&
        strides.payload_bytes_per_resident_page_group != 0;
    bool kv_device_locked = false;
    // task-48/task-58: Tree-16 scratch headroom request derived from the current pack geometry
    // (task-48 fixed it to Qwen4-35B C8 x 16 = 74,096,640 B). Qwen4-35B indexed attention uses the
    // rk4v4 streamed QSA KV layout (2176 B per 4-token block per indexed layer) + layer-local
    // GDN/PLE, reproducing the previous 70.66 MiB upper bound exactly; other packs derive dense
    // BF16 K+V over all text layers plus their GDN/PLE config. host_ram_bytes / ssd_bytes are
    // zero: tree intermediates have no Host/SSD authority. The request is added to
    // VramTierFacts::workspace_bytes (fixed, before KV/EC) for the candidate solve; if that would
    // break the [1200, 1300] MiB band the baseline plan is kept and the runtime tree path stays
    // on the chain verifier. Task-63: the switch defaults ON, but the request is made only for the
    // DFlash2 speculative backend (the only path that runs the pack-native Tree-16 drafter); MTP /
    // DFlash / no-draft / live startups reserve zero, so their EC/KV/band plan is unchanged.
    std::uint64_t tree16_scratch_request_bytes = 0;
    if (strata::spec::df2_tree16_scratch_requested(
            strata::spec::df2_tree16_cal_enabled(),
            options.speculative.backend == SpeculativeBackend::DFlash2)) {
        using namespace models::text_arch::execution;
        // The runtime drafter always plans for PackDrafter::kMaxSequences (= 8) lanes and up to
        // kTree16VerifyColumns (16) columns, independent of the request concurrency, so the
        // startup reservation covers that largest plan.
        constexpr int kTree16StartupLanes = 8;
        const auto& tree_text = instance->model->config().text;
        Tree16PackGeometryFacts tree16_facts;
        tree16_facts.lanes   = kTree16StartupLanes;
        tree16_facts.columns = static_cast<int>(kTree16VerifyColumns);
        const bool streamed_qsa =
            tree_text.architecture == models::Architecture::Qwen4_35B &&
            tree_text.indexed_attention_layers != 0;
        tree16_facts.streamed_qsa_kv = streamed_qsa;
        tree16_facts.attention_layers =
            streamed_qsa ? tree_text.indexed_attention_layers : tree_text.num_hidden_layers;
        if (tree_text.attention) {
            tree16_facts.attention_head_dim = tree_text.attention->head_dim;
            tree16_facts.attention_kv_heads = tree_text.attention->num_key_value_heads;
        }
        if (tree_text.gdn && tree_text.linear_attention_layers != 0) {
            tree16_facts.has_gdn             = true;
            tree16_facts.gdn_key_heads       = tree_text.gdn->linear_num_key_heads;
            tree16_facts.gdn_key_head_dim    = tree_text.gdn->linear_key_head_dim;
            tree16_facts.gdn_value_heads     = tree_text.gdn->linear_num_value_heads;
            tree16_facts.gdn_value_head_dim  = tree_text.gdn->linear_value_head_dim;
            tree16_facts.gdn_conv_kernel_dim = tree_text.gdn->linear_conv_kernel_dim;
        }
        if (tree_text.ple && !tree_text.ple->layer_ids.empty()) {
            tree16_facts.has_ple        = true;
            tree16_facts.ple_embed_dim  = tree_text.ple->embed_dim;
        }
        tree16_scratch_request_bytes = tree16_scratch_bytes_for_pack(tree16_facts);
        // Optional explicit override (MiB; 0 disables the scratch reservation while the tree env
        // stays on) for layouts not yet derivable from the config. Invalid values are ignored.
        if (const char* override_mb = std::getenv("NINFER_DF2_TREE16_SCRATCH_MB");
            override_mb != nullptr && *override_mb != '\0') {
            char* end = nullptr;
            const unsigned long long mb = std::strtoull(override_mb, &end, 10);
            if (end != override_mb && end != nullptr && *end == '\0' && mb <= (1ULL << 20)) {
                const std::uint64_t derived = tree16_scratch_request_bytes;
                tree16_scratch_request_bytes = static_cast<std::uint64_t>(mb) << 20;
                std::fprintf(stderr,
                             "[tier-plan] tree16 scratch request overridden by "
                             "NINFER_DF2_TREE16_SCRATCH_MB=%llu MiB (derived=%llu MiB)\n",
                             mb, static_cast<unsigned long long>(derived >> 20));
                std::fflush(stderr);
            } else {
                std::fprintf(stderr,
                             "[tier-plan] ignoring invalid NINFER_DF2_TREE16_SCRATCH_MB='%s'; "
                             "using derived=%llu MiB\n",
                             override_mb,
                             static_cast<unsigned long long>(
                                 tree16_scratch_request_bytes >> 20));
                std::fflush(stderr);
            }
        }
    }
    auto build_vram_facts = [&](bool include_tree16_scratch = false) -> VramTierFacts {
        VramTierFacts vf;
        const std::uint64_t anchor_payload =
            static_cast<std::uint64_t>(capacity_curve.minimum_main_page_groups) *
            strides.payload_bytes_per_resident_page_group;
        const std::uint64_t anchor_fixed =
            capacity_curve.minimum_device_reservation_bytes > anchor_payload
                ? capacity_curve.minimum_device_reservation_bytes - anchor_payload
                : 0;
        const std::uint64_t state_bytes_for_plan =
            static_cast<std::uint64_t>(state_image_bytes) * anchor_state_slots;
        // minimum_device_reservation_bytes already includes persistent.state_image_vmm_bytes
        // (startup.cpp device_reservation_bytes). Split the state term out of anchor_fixed for
        // reporting, never add it on top: fixed = weights + (anchor_fixed - state) + state.
        const std::uint64_t state_in_anchor = std::min(state_bytes_for_plan, anchor_fixed);
        vf.total_bytes = 0;
        vf.free_bytes = conservative;
        vf.weights_bytes = weights_bytes;
        vf.workspace_bytes = (anchor_fixed - state_in_anchor) +
                             (include_tree16_scratch ? tree16_scratch_request_bytes : 0);
        vf.state_bytes = state_in_anchor;
        vf.graphs_bytes = 0;
        vf.other_fixed_bytes =
            resolution.runtime_reservation_bytes >
                    anchor_fixed + resolution.device_kv_payload_bytes
                ? resolution.runtime_reservation_bytes - anchor_fixed -
                      resolution.device_kv_payload_bytes
                : 0;
        // R4b/W3: compact streamed-QSA index device planes are fixed VRAM, not discretionary EC.
        vf.other_fixed_bytes =
            tier_sat_add(vf.other_fixed_bytes, tier_qsa_index_device_bytes);
        vf.kv_request_bytes = resolution.device_kv_payload_bytes;
        vf.kv_explicit = options.kv_capacity.mode != KvCapacityMode::Automatic || kv_device_locked;
        const std::uint64_t page_payload = strides.payload_bytes_per_resident_page_group;
        vf.kv_min_bytes = (!kv_device_locked && kv_device_reduction_allowed && page_payload != 0)
                              ? std::min<std::uint64_t>(vf.kv_request_bytes, page_payload)
                              : vf.kv_request_bytes;
        if (options.expert_cache_bytes == 0) {
            vf.ec_request_bytes = 0;
            vf.ec_min_bytes = 0;
            vf.ec_explicit = true;
        } else if (options.expert_cache_bytes == kExpertCacheAuto) {
            vf.ec_request_bytes = 0;
            vf.ec_min_bytes = expert_cache_floor_bytes;
            vf.ec_explicit = false;
        } else {
            vf.ec_request_bytes = options.expert_cache_bytes;
            vf.ec_min_bytes = expert_cache_floor_bytes;
            vf.ec_explicit = true;
        }
        vf.target_free_low_bytes = 0;
        vf.target_free_high_bytes = 0;
        vf.wddm_low_bytes = 0;
        vf.wddm_high_bytes = 0;
        vf.auto_kv_headroom_bytes = 0;
        return vf;
    };
    VramTierFacts vram_facts_final;
    VramTierGrant vram_gate;
    bool vram_gate_valid = false;
    const bool tier_gate_oversized_allowed =
        std::getenv("NINFER_ALLOW_OVERSIZED_POOL") != nullptr;
    const bool tier_gate_strict = std::getenv("NINFER_TIER_GATE_STRICT") != nullptr;
    // A fixed baseline (weights + workspace + state, no KV/EC claim left) that leaves slightly
    // less than the WDDM LOW watermark is not an oversized plan: there is nothing to trim and the
    // default 8K bench has always run at ~798 MiB free. Keep the plan as a warning; an explicit
    // NINFER_TIER_GATE_STRICT=1 restores the hard refusal.
    auto soften_fixed_floor = [&](VramTierGrant& g) -> bool {
        if (!g.rejected || tier_gate_oversized_allowed || tier_gate_strict) { return false; }
        // A fixed plan that exceeds the measured free budget by a modest amount is measurement
        // noise/transient (other processes, page cache, graph/workspace reservation rounding at a
        // borderline startup): the default MTP k7 8K CLI scene measured 16 MiB over on one run,
        // 188 MiB on another under desktop pressure, and fit on the next. Larger overages stay a
        // hard refusal; NINFER_TIER_GATE_STRICT=1 restores the hard refusal at any size.
        constexpr std::uint64_t kFixedOverToleranceBytes = 256ULL << 20;
        const bool tiny_fixed_overage =
            std::strcmp(g.reason, "vram_fixed_exceeded") == 0 &&
            g.deficit_bytes <= kFixedOverToleranceBytes;
        if (!g.below_floor_fixed_only && !tiny_fixed_overage) {
            return false;
        }
        if (tiny_fixed_overage) {
            std::fprintf(stderr,
                         "[tier-gate] VRAM fixed plan exceeds capacity by %llu MiB "
                         "(<= %llu MiB tolerance, fixed=%llu MiB); keeping the plan "
                         "(set NINFER_TIER_GATE_STRICT=1 to refuse)\n",
                         static_cast<unsigned long long>(g.deficit_bytes >> 20),
                         static_cast<unsigned long long>(kFixedOverToleranceBytes >> 20),
                         static_cast<unsigned long long>(g.fixed_bytes >> 20));
        } else {
            std::fprintf(stderr,
                         "[tier-gate] VRAM tight baseline: fixed items leave free_after=%llu MiB, "
                         "%llu MiB below the WDDM LOW floor %llu MiB, with KV/EC at their policy "
                         "floors; keeping the plan (set NINFER_TIER_GATE_STRICT=1 to refuse)\n",
                         static_cast<unsigned long long>(g.free_after_bytes >> 20),
                         static_cast<unsigned long long>(g.deficit_bytes >> 20),
                         static_cast<unsigned long long>(g.wddm_low_bytes >> 20));
        }
        std::fflush(stderr);
        g.rejected = false;
        g.reason = tiny_fixed_overage ? "vram_fixed_tight_baseline" : "vram_tight_baseline";
        g.fallback = "accept_tight_baseline";
        record_tier_policy_fallback(tiny_fixed_overage ? "vram_fixed_tight_baseline"
                                                       : "vram_tight_baseline");
        return true;
    };
    const std::uint64_t saved_available_after_startup = resolution.available_after_startup_bytes;
    for (int gate_iter = 0; gate_iter < 6; ++gate_iter) {
        VramTierFacts vf = build_vram_facts();
        VramTierGrant g = solve_vram_tier(vf);
        if (soften_fixed_floor(g)) {
            vram_facts_final = vf;
            vram_gate = g;
            vram_gate_valid = true;
            break;
        }
        if (g.rejected) {
            if (tier_gate_oversized_allowed) {
                std::fprintf(stderr,
                             "[tier-gate] VRAM plan would reject (reason=%s deficit=%llu MiB) "
                             "but NINFER_ALLOW_OVERSIZED_POOL keeps the request\n",
                             g.reason,
                             static_cast<unsigned long long>(g.deficit_bytes >> 20));
                std::fflush(stderr);
                vram_facts_final = vf;
                vram_gate = g;
                vram_gate_valid = true;
                break;
            }
            std::fprintf(stderr,
                         "[tier-gate] VRAM rejected: reason=%s deficit=%llu MiB (free=%llu, "
                         "fixed=%llu, kv_req=%llu, kv_min=%llu, ec_req=%llu, ec_min=%llu, "
                         "reserve=%llu, band=[%llu,%llu], wddm_low=%llu)\n",
                         g.reason, static_cast<unsigned long long>(g.deficit_bytes >> 20),
                         static_cast<unsigned long long>(conservative >> 20),
                         static_cast<unsigned long long>(g.fixed_bytes >> 20),
                         static_cast<unsigned long long>(g.kv_request_bytes >> 20),
                         static_cast<unsigned long long>(g.kv_min_bytes >> 20),
                         static_cast<unsigned long long>(g.ec_request_bytes >> 20),
                         static_cast<unsigned long long>(g.ec_min_bytes >> 20),
                         static_cast<unsigned long long>(g.reserve_bytes >> 20),
                         static_cast<unsigned long long>(g.target_band_low_bytes >> 20),
                         static_cast<unsigned long long>(g.target_band_high_bytes >> 20),
                         static_cast<unsigned long long>(g.wddm_low_bytes >> 20));
            std::fflush(stderr);
            throw std::invalid_argument(
                "tier-plan VRAM hard gate rejected: reason=" + std::string(g.reason) +
                " deficit=" + std::to_string(g.deficit_bytes) + " bytes");
        }
        if (!tier_gate_oversized_allowed && !kv_device_locked && kv_device_reduction_allowed &&
            g.kv_device_bytes < vf.kv_request_bytes) {
            const std::uint64_t delta = vf.kv_request_bytes - g.kv_device_bytes;
            const std::uint64_t page_payload = strides.payload_bytes_per_resident_page_group;
            bool replanned_ok = false;
            if (page_payload != 0 && delta > 0 && conservative > 0) {
                const std::uint64_t pages = (delta + page_payload - 1) / page_payload;
                const std::uint64_t release = pages * page_payload;
                if (conservative > release) {
                    try {
                        const auto replanned = plan_kv_at(
                            conservative - release, resolution.automatic_headroom_bytes);
                        if (replanned.resolved_tokens >= options.max_context &&
                            replanned.device_kv_payload_bytes <= g.kv_device_bytes) {
                            const std::uint64_t before_kv = resolution.device_kv_payload_bytes;
                            resolution = replanned;
                            resolution.available_after_startup_bytes = saved_available_after_startup;
                            std::fprintf(stderr,
                                         "[tier-gate] KV device lowered %llu -> %llu MiB for the "
                                         "EC floor/band (logical %u, resident %u of %u page(s)); "
                                         "host KV budget %llu MiB\n",
                                         static_cast<unsigned long long>(before_kv >> 20),
                                         static_cast<unsigned long long>(
                                             resolution.device_kv_payload_bytes >> 20),
                                         resolution.logical_page_groups,
                                         resolution.resident_page_groups,
                                         resolution.main_page_groups,
                                         static_cast<unsigned long long>(host_kv_budget >> 20));
                            std::fflush(stderr);
                            record_tier_policy_fallback("kv_device_lowered");
                            replanned_ok = true;
                        }
                    } catch (const std::invalid_argument& error) {
                        std::fprintf(stderr,
                                     "[tier-gate] KV device reduction refused (%s); keeping the "
                                     "settled KV plan\n",
                                     error.what());
                        std::fflush(stderr);
                    }
                }
            }
            if (replanned_ok) { continue; }
            kv_device_locked = true;
            continue;
        }
        vram_facts_final = vf;
        vram_gate = g;
        vram_gate_valid = true;
        break;
    }
    if (!vram_gate_valid) {
        // After the bounded replans, lock KV at the settled request: no plan-only KV change may
        // diverge from the runtime geometry. A rejection here is the hard startup refusal.
        kv_device_locked = true;
        vram_facts_final = build_vram_facts();
        vram_gate = solve_vram_tier(vram_facts_final);
        (void)soften_fixed_floor(vram_gate);
        vram_gate_valid = true;
        if (vram_gate.rejected) {
            if (tier_gate_oversized_allowed) {
                std::fprintf(stderr,
                             "[tier-gate] VRAM plan would reject (reason=%s deficit=%llu MiB) "
                             "but NINFER_ALLOW_OVERSIZED_POOL keeps the request\n",
                             vram_gate.reason,
                             static_cast<unsigned long long>(vram_gate.deficit_bytes >> 20));
                std::fflush(stderr);
            } else {
            std::fprintf(stderr, "[tier-gate] VRAM rejected: reason=%s deficit=%llu MiB\n",
                         vram_gate.reason,
                         static_cast<unsigned long long>(vram_gate.deficit_bytes >> 20));
            std::fflush(stderr);
            throw std::invalid_argument(
                "tier-plan VRAM hard gate rejected: reason=" +
                std::string(vram_gate.reason) + " deficit=" +
                std::to_string(vram_gate.deficit_bytes) + " bytes");
            }
        }
    }
    if (!tier_gate_oversized_allowed && options.expert_cache_bytes != 0 &&
        options.expert_cache_bytes != kExpertCacheAuto &&
        vram_gate.ec_bytes < options.expert_cache_bytes) {
        const std::size_t before_ec = options.expert_cache_bytes;
        options.expert_cache_bytes = static_cast<std::size_t>(vram_gate.ec_bytes);
        std::fprintf(stderr,
                     "[tier-gate] expert cache %llu -> %llu MiB (floor=%llu MiB, free_after=%llu "
                     "MiB, reason=%s, fallback=%s; applied before attach_expert_cache)\n",
                     static_cast<unsigned long long>(before_ec >> 20),
                     static_cast<unsigned long long>(options.expert_cache_bytes >> 20),
                     static_cast<unsigned long long>(expert_cache_floor_bytes >> 20),
                     static_cast<unsigned long long>(vram_gate.free_after_bytes >> 20),
                     vram_gate.reason, vram_gate.fallback);
        std::fflush(stderr);
        record_tier_policy_fallback("ec_reduced");
    }
    if (vram_gate.ec_reduced) { record_tier_policy_fallback("ec_reduced"); }
    if (vram_gate.reserve_lowered) { record_tier_policy_fallback("vram_reserve_lowered"); }
    if (vram_gate.below_band) { record_tier_policy_fallback("vram_below_band"); }
    // task-48: try to grant the Tree-16 scratch headroom on top of the settled baseline plan. The
    // candidate solve adds the scratch to VramTierFacts::workspace_bytes (fixed, before KV/EC) and
    // locks KV at the settled request; the pure decide_tree16_headroom() accepts only when the
    // [1200, 1300] MiB band stays intact and explicit EC is not reduced. On denial the baseline
    // plan/facts stay untouched (chain verifier; never lower the band for optional scratch).
    if (tree16_scratch_request_bytes != 0) {
        const VramTierGrant baseline_gate = vram_gate;
        VramTierFacts tree_facts = build_vram_facts(true);
        tree_facts.kv_min_bytes = tree_facts.kv_request_bytes;
        tree_facts.kv_explicit = true;
        const VramTierGrant tree_gate = solve_vram_tier(tree_facts);
        const Tree16HeadroomDecision tree_decision =
            decide_tree16_headroom(baseline_gate, tree_gate, tree16_scratch_request_bytes);
        if (tree_decision.granted) {
            vram_facts_final = tree_facts;
            vram_gate = tree_gate;
            instance->tree16_scratch_headroom_bytes_ = tree16_scratch_request_bytes;
            std::fprintf(stderr,
                         "[tier-plan] tree16 scratch requested=%llu MiB granted=%llu MiB "
                         "(fixed workspace includes it; free_after=%llu MiB, band intact)\n",
                         static_cast<unsigned long long>(tree16_scratch_request_bytes >> 20),
                         static_cast<unsigned long long>(tree_decision.granted_bytes >> 20),
                         static_cast<unsigned long long>(tree_gate.free_after_bytes >> 20));
        } else {
            instance->tree16_scratch_headroom_bytes_ = 0;
            std::fprintf(stderr,
                         "[tier-plan] tree16 scratch requested=%llu MiB granted=0 MiB reason=%s "
                         "(free_after=%llu MiB); chain verifier, band kept\n",
                         static_cast<unsigned long long>(tree16_scratch_request_bytes >> 20),
                         tree_decision.reason,
                         static_cast<unsigned long long>(baseline_gate.free_after_bytes >> 20));
            if (strata::spec::df2_tree16_cal_enabled()) {
                record_tier_policy_fallback("tree16_scratch_blocked_chain");
            }
        }
        std::fflush(stderr);
    }
    tier_input.vram = vram_facts_final;
    {
        const auto ssd_gc = run_ssd_tier_startup_gc();
        std::fprintf(stderr,
                     "[tier-plan] ssd-gc executed=%d roots=%llu scanned=%llu live=%llu stale=%llu "
                     "removed=%llu reclaimed_mib=%llu owner_unknown=%llu errors=%llu\n",
                     ssd_gc.executed ? 1 : 0,
                     static_cast<unsigned long long>(ssd_gc.roots),
                     static_cast<unsigned long long>(ssd_gc.scanned_files),
                     static_cast<unsigned long long>(ssd_gc.live_files),
                     static_cast<unsigned long long>(ssd_gc.stale_files),
                     static_cast<unsigned long long>(ssd_gc.removed_files),
                     static_cast<unsigned long long>((ssd_gc.removed_bytes + ssd_gc.quarantined_bytes) >> 20),
                     static_cast<unsigned long long>(ssd_gc.owner_unknown_files),
                     static_cast<unsigned long long>(ssd_gc.errors));
        std::fflush(stderr);
    }
    tier_input.ssd.qsa_backing_request_bytes = tier_qsa_backing_bytes;
    tier_input.ssd.qsa_backing_explicit = false;
    tier_input.ssd.legacy_spill_request_bytes = 0;
    tier_input.ssd.legacy_spill_explicit = false;
    if (const char* spill_mb = std::getenv("NINFER_KV_SPILL_MB");
        spill_mb != nullptr && *spill_mb != '\0') {
        const long long spill_mib = std::strtoll(spill_mb, nullptr, 10);
        if (spill_mib > 0) {
            tier_input.ssd.legacy_spill_request_bytes =
                static_cast<std::uint64_t>(spill_mib) << 20;
            tier_input.ssd.legacy_spill_explicit = true;
        }
    }
    tier_input.ssd.volume_known = false;
    try {
        std::filesystem::path dir;
        if (const char* qdir = std::getenv("NINFER_QSA_HOST_TIER_DIR");
            qdir != nullptr && *qdir != '\0') {
            dir = qdir;
        } else if (const char* sdir = std::getenv("NINFER_KV_SPILL_DIR");
                   sdir != nullptr && *sdir != '\0') {
            dir = sdir;
        } else {
            dir = std::filesystem::temp_directory_path();
        }
        const auto space = std::filesystem::space(dir);
        tier_input.ssd.volume_free_bytes = static_cast<std::uint64_t>(space.available);
        tier_input.ssd.volume_known = true;
    } catch (...) {
        tier_input.ssd.volume_known = false;
    }
    tier_plan = solve_tier_budget(tier_input);
    tier_plan.vram = vram_gate; // the gate's final grant is authoritative for the log
    // task-43: persist the plan's VRAM reserve for /control/state.tiers.vram.reserve_mib. This is
    // the authoritative final solve; telemetry only, no decision reads it.
    instance->tier_vram_reserve_bytes_ = tier_plan.vram.reserve_bytes;
    if (tier_plan.ssd.qsa_reduced || tier_plan.ssd.spill_reduced) {
        record_tier_policy_fallback("ssd_store_capped");
    }
    if (tier_plan.ssd.qsa_refused || tier_plan.ssd.spill_refused || tier_plan.ssd.rejected) {
        record_tier_policy_fallback("ssd_store_refused");
    }
    const TierVramAdmission admission = tier_vram_admission(conservative, tier_windows_host);
    const auto mib = [](std::uint64_t bytes) {
        return static_cast<unsigned long long>(bytes >> 20);
    };
    std::fprintf(
        stderr,
        "[tier-plan] mode=%s | vram: cap=%llu fixed=%llu (startup snapshot; weights=%llu "
        "workspace_graphs=%llu state=%llu other=%llu) avail=%llu band=[%llu,%llu] "
        "wddm=[%llu,%llu] reserve=%llu kv_req=%llu kv_min=%llu kv_grant=%llu "
        "ec_req=%llu ec_min=%llu ec_grant=%llu used=%llu free_after=%llu "
        "ec_explicit=%d kv_explicit=%d ec_reduced=%d kv_reduced=%d reserve_lowered=%d "
        "below_band=%d wddm_low_ok=%d wddm_high_ok=%d auto_kv_headroom_ok=%d rejected=%d "
        "deficit=%llu reason=%s fallback=%s | ram: avail=%llu fixed_host=%llu "
        "(qsa_window=%llu/%llu slot_table=%llu index=%llu state=%llu staging=%llu) "
        "arena_req=%llu arena_backed=%llu arena_pinned=%llu pageable_tail=%llu "
        "host_kv_req=%llu host_kv_grant=%llu host_kv_ceiling=%llu host_kv_applied=%llu "
        "later_host=%d capped=%d over_ceiling=%d pin_allow=%llu pin_req=%llu "
        "pin_grant=%llu pin_refused=%d qsa_window_reduced=%d arena_spills=%d rejected=%d "
        "deficit=%llu reason=%s fallback=%s | ssd: free=%llu known=%d qsa_req=%llu "
        "qsa_grant=%llu spill_req=%llu spill_grant=%llu headroom=%llu free_after=%llu "
        "rejected=%d deficit=%llu reason=%s fallback=%s | admission: free_now=%llu "
        "evict_graphs=%d restore_ok=%d reason=%s | plan: rejected=%d reason=%s\n",
        tier_policy_mode_name(tier_plan.mode),
        mib(tier_plan.vram.capacity_bytes), mib(tier_plan.vram.fixed_bytes),
        mib(tier_plan.vram.weights_bytes), mib(tier_plan.vram.workspace_bytes),
        mib(tier_plan.vram.state_bytes), mib(tier_plan.vram.other_fixed_bytes),
        mib(tier_plan.vram.available_bytes), mib(tier_plan.vram.target_band_low_bytes),
        mib(tier_plan.vram.target_band_high_bytes), mib(tier_plan.vram.wddm_low_bytes),
        mib(tier_plan.vram.wddm_high_bytes), mib(tier_plan.vram.reserve_bytes),
        mib(tier_plan.vram.kv_request_bytes), mib(tier_plan.vram.kv_min_bytes),
        mib(tier_plan.vram.kv_device_bytes), mib(tier_plan.vram.ec_request_bytes),
        mib(tier_plan.vram.ec_min_bytes), mib(tier_plan.vram.ec_bytes),
        mib(tier_plan.vram.used_bytes), mib(tier_plan.vram.free_after_bytes),
        tier_plan.vram.ec_explicit ? 1 : 0, tier_plan.vram.kv_explicit ? 1 : 0,
        tier_plan.vram.ec_reduced ? 1 : 0, tier_plan.vram.kv_reduced ? 1 : 0,
        tier_plan.vram.reserve_lowered ? 1 : 0, tier_plan.vram.below_band ? 1 : 0,
        tier_plan.vram.wddm_low_ok ? 1 : 0, tier_plan.vram.wddm_high_ok ? 1 : 0,
        tier_plan.vram.auto_kv_headroom_ok ? 1 : 0, tier_plan.vram.rejected ? 1 : 0,
        mib(tier_plan.vram.deficit_bytes), tier_plan.vram.reason,
        tier_plan.vram.fallback, mib(tier_plan.ram.avail_bytes),
        mib(tier_plan.ram.fixed_host_bytes), mib(tier_plan.ram.qsa_window_grant_bytes),
        mib(tier_plan.ram.qsa_window_request_bytes),
        mib(tier_plan.ram.qsa_slot_table_bytes), mib(tier_plan.ram.qsa_host_index_bytes),
        mib(tier_plan.ram.state_host_bytes), mib(tier_plan.ram.staging_bytes),
        mib(tier_plan.ram.host_arena_request_bytes),
        mib(tier_plan.ram.host_arena_backed_bytes),
        mib(tier_plan.ram.host_arena_pinned_bytes), mib(tier_plan.ram.pageable_tail_bytes),
        mib(tier_plan.ram.host_kv_request_bytes), mib(tier_plan.ram.host_kv_grant_bytes),
        mib(tier_plan.ram.host_kv_ceiling_bytes),
        static_cast<unsigned long long>(host_kv_budget >> 20),
        tier_plan.ram.later_host_applied ? 1 : 0, tier_plan.ram.host_kv_capped ? 1 : 0,
        tier_plan.ram.host_kv_over_ceiling ? 1 : 0,
        mib(tier_plan.ram.pinned_allowance_bytes), mib(tier_plan.ram.pinned_request_bytes),
        mib(tier_plan.ram.pinned_grant_bytes), tier_plan.ram.pin_refused ? 1 : 0,
        tier_plan.ram.qsa_window_reduced ? 1 : 0, tier_plan.ram.arena_spills ? 1 : 0,
        tier_plan.ram.rejected ? 1 : 0, mib(tier_plan.ram.deficit_bytes),
        tier_plan.ram.reason, tier_plan.ram.fallback,
        mib(tier_plan.ssd.volume_free_bytes), tier_plan.ssd.volume_known ? 1 : 0,
        mib(tier_plan.ssd.qsa_request_bytes), mib(tier_plan.ssd.qsa_grant_bytes),
        mib(tier_plan.ssd.spill_request_bytes), mib(tier_plan.ssd.spill_grant_bytes),
        mib(tier_plan.ssd.headroom_bytes), mib(tier_plan.ssd.free_after_bytes),
        tier_plan.ssd.rejected ? 1 : 0, mib(tier_plan.ssd.deficit_bytes),
        tier_plan.ssd.reason, tier_plan.ssd.fallback, mib(conservative),
        admission.evict_graphs_before_instantiate ? 1 : 0, admission.allow_restore ? 1 : 0,
        admission.reason, tier_plan.rejected ? 1 : 0, tier_plan.reason);
    std::fflush(stderr);
    // The KV plan is settled before the expert pool is sized, so the pool can take everything the
    // arena does not need instead of holding back a fixed amount.
    if (options.expert_cache_bytes != 0) {
        // P7.1 (V10-55): the pool gets one chance to be re-solved instead of refused. The request
        // carries the Device bytes the controller's bet moves out of the KV leg; the arena is
        // priced again against the smaller budget, and only then is the pool attached. Every other
        // refusal (a dense artifact, a re-plan that claims more or cannot serve max_context) keeps
        // the first plan and attaches again with the caller's own numbers.
        ExpertPlacement placement;
        // A KV leg that must stay on the Device can only give up the bytes above its own floor; a
        // tiered leg moves pages to the Host, so it names no floor here. Read per call, because a
        // successful re-solve replaces `resolution`.
        const auto kv_floor = [&]() -> std::size_t {
            return tiered_mode ? 0 : resolution.minimum_runtime_reservation_bytes;
        };
        // V10-82: the page-in leg's geometry, for the bet's cost model. Named once here and passed
        // to both attaches, so the first plan and the re-solve price the same page.
        const KvLegFacts kv_leg{strides.payload_bytes_per_resident_page_group,
                                resolution.logical_page_groups};
        // task-36 F14: load-time OOM shrink retry. The expert cache / VMM reservation failing with
        // an allocation error is retried with wddm_oom_shrink_next (15/16 for the first 16
        // attempts, then 3/4 up to 32), never below one expert window (entry_bytes * widest).
        // Only actual allocation errors enter this path; logic/IO refusals keep their old result.
        std::uint32_t oom_attempts = 0;
        std::size_t   attempted_request = 0;
        std::uint64_t original_oom_request = 0;
        const auto expert_cache_oom = [](const std::exception& error) {
            const std::string what = error.what();
            return what.find("vmm_pool") != std::string::npos ||
                   what.find("out of memory") != std::string::npos ||
                   what.find("OutOfMemory") != std::string::npos ||
                   what.find("CUDA_ERROR_OUT_OF_MEMORY") != std::string::npos ||
                   what.find("cudaErrorMemoryAllocation") != std::string::npos;
        };
        const auto shrink_after_oom = [&](const char* what) {
            std::uint64_t current = attempted_request != 0
                                        ? static_cast<std::uint64_t>(attempted_request)
                                        : (options.expert_cache_bytes == kExpertCacheAuto
                                               ? 0ULL
                                               : static_cast<std::uint64_t>(
                                                     options.expert_cache_bytes));
            if (current == 0) { return false; }
            if (original_oom_request == 0) { original_oom_request = current; }
            const std::uint64_t next = wddm_oom_shrink_next(current, oom_attempts);
            const std::uint64_t floor = expert_cache_window_floor_bytes(*instance);
            if (next == 0 || (floor != 0 && next < floor)) {
                std::fprintf(stderr,
                             "[tier-gate] expert cache OOM at %llu MiB (%s); shrink target is "
                             "empty or below the %llu MiB window floor - giving up\n",
                             static_cast<unsigned long long>(current >> 20), what,
                             static_cast<unsigned long long>(floor >> 20));
                std::fflush(stderr);
                return false;
            }
            ++oom_attempts;
            options.expert_cache_bytes = static_cast<std::size_t>(next);
            std::fprintf(stderr,
                         "[tier-gate] expert cache allocation failed at %llu MiB (%s); shrinking "
                         "to %llu MiB (attempt %u/%u, floor %llu MiB)\n",
                         static_cast<unsigned long long>(current >> 20), what,
                         static_cast<unsigned long long>(next >> 20), oom_attempts,
                         static_cast<unsigned int>(kWddmOomShrinkMaxAttempts),
                         static_cast<unsigned long long>(floor >> 20));
            std::fflush(stderr);
            record_tier_policy_fallback("f14_expert_cache_shrink");
            // Drop any partially built pool before re-attaching (the streams are re-attached on
            // the next call); the host arena is allocated later in attach, after the pool exists.
            instance->expert_cache.reset();
            attempted_request = 0;
            return true;
        };
        for (;;) {
            try {
                try {
                    placement = attach_expert_cache(*instance, options, device,
                                                    resolution.runtime_reservation_bytes, kv_floor(),
                                                    kv_leg, /*rebind_allowed=*/true,
                                                    &attempted_request, &family_expert_budget);
                } catch (const CapacityRebindRequest& rebind) {
                    const auto released = rebind.kv_release_bytes;
                    const auto budget   = conservative > released ? conservative - released : 0;
                    bool       rebound  = false;
                    if (budget != 0 && budget < conservative) {
                        try {
                            const auto replanned =
                                plan_kv_at(budget, resolution.automatic_headroom_bytes);
                            // A re-plan may only give bytes back, and it may not trade the
                            // configured context for them: both are the arena's contract, not the
                            // bet's.
                            if (replanned.resolved_tokens >= options.max_context &&
                                replanned.runtime_reservation_bytes <
                                    resolution.runtime_reservation_bytes) {
                                resolution = replanned;
                                rebound    = true;
                            }
                        } catch (const std::invalid_argument& error) {
                            std::fprintf(stderr,
                                         "[plan] capacity: the KV leg cannot give up %llu MiB "
                                         "(%s)\n",
                                         static_cast<unsigned long long>(released >> 20),
                                         error.what());
                            std::fflush(stderr);
                        }
                    }
                    if (rebound) {
                        resolution.available_after_startup_bytes = current_free_device_bytes(
                            options.wddm_evictable_budget,
                            instance->model->storage_stats().device_capacity_bytes);
                        std::fprintf(stderr,
                                     "[plan] capacity: KV pages lowered to %llu MiB (%u of %u "
                                     "page(s) resident) - the pool takes the %llu MiB the bet "
                                     "released\n",
                                     static_cast<unsigned long long>(
                                         resolution.runtime_reservation_bytes >> 20),
                                     resolution.resident_page_groups,
                                     resolution.main_page_groups,
                                     static_cast<unsigned long long>(released >> 20));
                        std::fflush(stderr);
                    } else {
                        std::fprintf(stderr,
                                     "[plan] capacity: the re-solve kept the KV plan; the pool "
                                     "keeps the bytes the split already gave it\n");
                        std::fflush(stderr);
                    }
                    // The second attach never re-throws the bet: one re-solve is the contract, and
                    // a pool that still does not fit after it is the fault the caller asked for.
                    placement = attach_expert_cache(*instance, options, device,
                                                    resolution.runtime_reservation_bytes, kv_floor(),
                                                    kv_leg, /*rebind_allowed=*/false,
                                                    &attempted_request, &family_expert_budget);
                }
                break;
            } catch (const std::bad_alloc&) {
                if (!shrink_after_oom("bad_alloc")) { throw; }
            } catch (const std::exception& error) {
                if (!expert_cache_oom(error) || !shrink_after_oom(error.what())) { throw; }
            }
        }
        // task-36 F19: if the startup OOM shrink left free VRAM above the 1300 MiB band + 512 MiB
        // surplus (+128 MiB kept, gain > 256 MiB), regrow once toward the original request while
        // no decode graph or Program exists yet. A failed grow keeps the working reduced pool.
        if (original_oom_request != 0 && instance->expert_cache != nullptr) {
            std::size_t free_after_oom = 0, total_after_oom = 0;
            if (cudaMemGetInfo(&free_after_oom, &total_after_oom) == cudaSuccess) {
                const std::uint64_t current =
                    static_cast<std::uint64_t>(instance->expert_cache->capacity_bytes());
                const std::uint64_t target = wddm_expert_cache_regrow_target(
                    static_cast<std::uint64_t>(free_after_oom), kTierVramBandHighBytes, current,
                    original_oom_request);
                if (target > current) {
                    try {
                        const auto after = instance->resize_expert_pool(
                            target, /*allow_graph_release=*/false);
                        if (after > current) {
                            options.expert_cache_bytes = static_cast<std::size_t>(after);
                            std::fprintf(stderr,
                                         "[tier-gate] F19 expert cache regrow %llu -> %llu MiB "
                                         "(free=%llu MiB, original request %llu MiB)\n",
                                         static_cast<unsigned long long>(current >> 20),
                                         static_cast<unsigned long long>(after >> 20),
                                         static_cast<unsigned long long>(free_after_oom >> 20),
                                         static_cast<unsigned long long>(
                                             original_oom_request >> 20));
                            std::fflush(stderr);
                            record_tier_policy_fallback("f19_expert_cache_regrow");
                        }
                    } catch (const std::exception& error) {
                        std::fprintf(stderr,
                                     "[tier-gate] F19 expert cache regrow deferred: %s\n",
                                     error.what());
                        std::fflush(stderr);
                    }
                }
            } else {
                (void)cudaGetLastError();
            }
        }
        // One window per bank means no layer ever evicts another, so the resident set is fixed and
        // the decode graph may be captured. Uploading the whole set first keeps the capture from
        // recording an upload that a later step would then repeat with the wrong experts.
        //
        // A DENSE artifact never gets a pool: attach_expert_cache() returns before creating one
        // when the model has no routed bank, so naming a budget for it is a no-op, not an error -
        // the same invariant the pool-capacity read below already relies on. Reading through the
        // pointer unconditionally is what turned "NINFER_EXPERT_CACHE_MB set on a dense model"
        // into a null dereference (V10-68, measured with the 27B and any non-zero value).
        // A dense artifact has no routed bank, so it has no pool and no layer-level host fetch:
        // the whole-step graph is legal there, and `every_layer` has to say so. Requiring a pool
        // skipped the capture for EVERY dense model with a message about a pool it does not have --
        // measured 2026-11-22 on this 27B dense artifact: `[graph] skipped: layer needs host fetch`,
        // graph off, and the prefill paid ~350 ms per chunk in per-kernel submission (submit 28.3 s
        // over ~80 chunks).
        // The exact question, not a share: every expert of every bank must own a slot before a
        // capture can be legal. `can_hold_every_layer()` answered the weaker "does the total fit"
        // and said yes for the Qwen4Exp artifact's 48-bank pool, whose per-bank share cannot hold a
        // layer - the capture then died in the split path's cudaStreamSynchronize
        // (ffn.cpp:372, cudaErrorStreamCaptureUnsupported) with no `[graph] skipped` line to say why.
        const bool every_layer =
            instance->expert_cache == nullptr ||
            instance->expert_cache->all_experts_resident();
        // P4.3'': a permanent static placement with published host seats routes every expert to a
        // device-known address, so a captured round has no Host fetch either (the split path's
        // stream sync never runs). The window-graph experiment (NINFER_WINDOW_GRAPH) opts in.
        const auto host_leg_env = [](const char* name) {
            const char* const value = std::getenv(name);
            return value != nullptr && value[0] != '\0' && value[0] != '0';
        };
        // Both allowances name a permanent static host-leg partition; an explicit "0" opt-out
        // must read as off, not as "present".
        const bool window_graph_host_leg =
            host_leg_env("NINFER_WINDOW_GRAPH") &&
            host_leg_env("NINFER_HOST_STATIC_SEATS");
        // text.cpp captures the whole prefill stack and has no handle on the pool, so the answer is
        // published once, here.
        models::text_arch::execution::set_layer_stack_capturable(every_layer);
        if (every_layer && instance->expert_cache != nullptr) {
            instance->expert_cache->preload_all();
        }
        // P6/step 4 + the default-on rule: the construction decision asks the controller's rule
        // (PolicyController::want_graph) instead of hard-coding a capacity or profit threshold.
        // Before the first layer has run nothing is measured, and the rule now answers "on" there:
        // the whole-step graph's measured benefit is small but not negative, and a capture the
        // guard below skips costs nothing. Only a measured structural failure (a layer that needs
        // a host fetch inside the step) turns it off. NINFER_GRAPH_BUDGET no longer gates
        // anything; it is accepted for compatibility.
        bool graph_ok = graph_requested &&
                        models::text_arch::execution::policy_controller().want_graph() &&
                        std::getenv("NINFER_EXPERT_POOL_CYCLE") == nullptr;
        // Speculative decoding runs the draft/verify path eagerly: the MTP tail and the pack-native
        // DFlash2 drafter both synchronize their stream inside a step, which a capture forbids. On
        // a streamed precision plan the graph was already skipped (the pool cannot hold every
        // layer); on a fully resident q4native plan it is still requested, so disable it here.
        if (graph_ok && options.speculative.backend != SpeculativeBackend::None &&
            !speculative_graph_enabled()) {
            std::fprintf(stderr,
                         "[graph] skipped: speculative decoding runs the draft path eagerly (its "
                         "stream syncs are illegal inside a capture)\n");
            std::fflush(stderr);
            graph_ok = false;
        }
        // port (sm_89), capture guard: a pool that cannot hold every layer still streams, and
        // on this artifact that means some layer WILL take the split path, whose host fetch
        // waits on cudaStreamSynchronize (ffn.cpp) - an operation a capture forbids. The budget
        // used to open the door anyway and the NINFER_GRAPH_BUDGET=1 construction died inside
        // the warm body of the capture as CUDA_CHECK abort (cudaErrorStreamCaptureUnsupported,
        // ffn.cpp:355), before the pool was ever pinned. Now the guard skips the capture
        // instead: a streamed layout keeps the ordinary path, and the budget stays paid for
        // the one tier that can actually capture (full residency). every_layer is the
        // construction-time form of "no layer needs a host fetch": with one window per bank
        // and the whole set preloaded, no route can miss.
        // Experimental O1 graph path: with NINFER_O1_GRAPH the decode step is captured while
        // o1_arm_skip(true) is in force; the device-side verdict is read after every replay and a
        // dirty step falls back to the eager fetch path (see decode.cpp). Without the opt-in the
        // original guard stands.
        const bool o1_graph = std::getenv("NINFER_O1_GRAPH") != nullptr &&
                              std::getenv("NINFER_O1_SKIP") != nullptr;
        // NINFER_HOST_LEG_GRAPH: the seat-preserve host-leg recipe. The permanent partition gives
        // every expert a Device-known address (VRAM pool seat or mapped host arena seat), so a
        // captured single-lane decode needs no host fetch. This is the same structural allowance
        // as window_graph_host_leg, named explicitly for the host-leg form.
        // The gate asks the partition actually installed by attach_expert_cache(), not a profile
        // environment variable: the unified 262K Generation recipe arms static host seats by
        // default, and when no profile asset is selected the engine installs the deterministic
        // id-prefix complement as the seat plan (the hot-set state machine re-seats it at an idle
        // boundary). A host that cannot hold the complement (pageable dynamic scene, undersized
        // arena) has already had its static seats disabled, so this stays false there and the
        // capture is skipped instead of recording the split path's cudaStreamSynchronize. The
        // alias publish (NINFER_HOST_FULL_PIN -> arena_device_base()) and static placement are
        // still required: without them host_leg_decode() is false and the split path would sync.
        const auto* const host_residency = instance->expert_host_residency.get();
        const bool static_host_leg_partition =
            host_residency != nullptr && host_residency->static_seats() &&
            host_residency->static_host_leg_feasible() &&
            host_residency->seat_plan_installed();
        const bool host_leg_graph =
            host_leg_env("NINFER_HOST_LEG_GRAPH") &&
            host_leg_env("NINFER_STATIC_PLACEMENT") &&
            host_leg_env("NINFER_HOST_STATIC_SEATS") &&
            host_leg_env("NINFER_HOST_FULL_PIN") && static_host_leg_partition;
        if (graph_ok && !every_layer && !window_graph_host_leg && !o1_graph && !host_leg_graph) {
            std::fprintf(stderr,
                         "[graph] skipped: layer needs host fetch (pool cannot hold every layer; "
                         "the split path's stream sync is illegal inside a capture)\n");
            std::fflush(stderr);
            graph_ok = false;
        }
        const bool graph_trace = std::getenv("NINFER_GRAPH_TRACE") != nullptr;
        if (graph_ok && !every_layer && host_leg_graph && !o1_graph && graph_trace) {
            const char* const batch = std::getenv("NINFER_HOST_LEG_GRAPH_BATCH");
            std::fprintf(stderr,
                         "[graph] host-leg allowance: capture resident host-leg decode, batch cap "
                         "%s (permanent seat partition, no host fetch; wider batches stay eager)\n",
                         batch != nullptr ? batch : "1");
            std::fflush(stderr);
        }
        if (graph_ok && !every_layer && o1_graph && graph_trace) {
            std::fprintf(stderr,
                         "[graph] O1 allowance: decode single-lane capture only; readback-free "
                         "split body, dirty steps replay eagerly (step gate)\n");
            std::fflush(stderr);
        }
        // Only a captured graph freezes the offsets, so only then is the pool off-limits to resize.
        instance->expert_pool_pinned = graph_ok;
        options.use_cuda_graph = graph_ok;
        // The plan was built before the pool existed, so its graph decision has to be revisited
        // now that the resident set is known.
        planner.set_use_cuda_graph(graph_ok);
        device.synchronize();
        if (placement.total_experts != 0) {
            constexpr double kMib = 1024.0 * 1024.0;
            std::fprintf(stderr,
                         "[budget] experts: gpu=%llu (%.0f MiB) host_cache=%llu slots (%.0f MiB) "
                         "unslotted=%llu of %llu, slot %.0f KiB; kv: %u pages, %.0f MiB reserved\n",
                         static_cast<unsigned long long>(placement.gpu_experts),
                         static_cast<double>(placement.gpu_experts * placement.slot_bytes) / kMib,
                         static_cast<unsigned long long>(placement.host_experts),
                         static_cast<double>(placement.host_experts * placement.slot_bytes) / kMib,
                         static_cast<unsigned long long>(placement.file_experts),
                         static_cast<unsigned long long>(placement.total_experts),
                         static_cast<double>(placement.slot_bytes) / 1024.0,
                         resolution.main_page_groups,
                         static_cast<double>(resolution.runtime_reservation_bytes) / kMib);
            std::fflush(stderr);
        }
    }
    if (graph_requested && !options.use_cuda_graph) {
        record_tier_policy_fallback("graph_capture_skipped");
    }
    // port (sm_89): a captured decode graph cannot contain a Host fetch - the copy is followed by a
    // cudaStreamSynchronize, which a capture forbids - so a tiered plan must not freeze one.
    if (resolution.kv_host_residency_active && options.use_cuda_graph) {
        std::fprintf(stderr,
                     "[graph] skipped: KV residency may need a Host fetch inside the step (the "
                     "fetch's stream sync is illegal inside a capture)\n");
        std::fflush(stderr);
        options.use_cuda_graph = false;
        planner.set_use_cuda_graph(false);
    }
    // P1d (KV tier plan): a plan that captures no graph must not reserve for one. The allowance was
    // priced for the topology family the capture would install (392 MiB at this capacity), and it is
    // returned to the residency split here, where the same budget buys resident KV pages instead of
    // VRAM nothing will ever allocate. A dense artifact has no expert pool to hand the bytes to, so
    // the split is solved again against the budget the first solve used; a pooled one has already
    // placed its pool against the larger reservation, so its freed bytes stay slack rather than
    // being taken twice.
    if (resolution.kv_host_residency_active && !options.use_cuda_graph) {
        const std::size_t reserved_before   = resolution.runtime_reservation_bytes;
        const std::uint32_t resident_before = resolution.resident_page_groups;
        const std::size_t released          = planner.reprice_graph_allowance(false);
        if (released != 0) {
            capacity_curve = planner.capacity_curve();
            // `plan_kv_at` prices against the pre-slack budget; the resolution records what was
            // left of it after the slack, so the two add back up exactly.
            const std::size_t held_back =
                residency_slack + resolution.automatic_headroom_bytes;
            const std::size_t budget      = resolution.available_after_weights_bytes + held_back;
            bool              respent     = false;
            bool              graphs_back = false;
            if (instance->expert_cache == nullptr) {
                try {
                    const auto replanned =
                        plan_kv_at(budget, resolution.automatic_headroom_bytes);
                    if (replanned.resolved_tokens >= options.max_context &&
                        replanned.kv_host_residency_active) {
                        resolution = replanned;
                        respent    = true;
                    } else if (replanned.resolved_tokens >= options.max_context) {
                        // The freed bytes would make the whole context resident, i.e. there would be
                        // no page to fetch and the capture would be legal again: keep the graph and
                        // give the split back its page count.
                        (void)planner.reprice_graph_allowance(true);
                        capacity_curve         = planner.capacity_curve();
                        options.use_cuda_graph = true;
                        planner.set_use_cuda_graph(true);
                        graphs_back            = true;
                    }
                } catch (const std::invalid_argument& error) {
                    std::fprintf(stderr,
                                 "[kv-tier] graph: the freed %zu bytes could not be solved into "
                                 "resident pages (%s); keeping the page split\n",
                                 released, error.what());
                    std::fflush(stderr);
                }
            }
            if (!respent && !graphs_back) {
                // Same page split, smaller anchor: the reservation follows the plan's own formula.
                resolution.runtime_reservation_bytes = runtime::residency_device_bytes(
                    capacity_curve, strides, resolution.main_page_groups,
                    resolution.resident_page_groups);
                resolution.minimum_runtime_reservation_bytes =
                    capacity_curve.minimum_device_reservation_bytes;
                resolution.planned_slack_bytes =
                    resolution.available_after_weights_bytes > resolution.runtime_reservation_bytes
                        ? resolution.available_after_weights_bytes -
                              resolution.runtime_reservation_bytes
                        : 0;
            }
            if (!graphs_back) {
                constexpr double kMib = 1024.0 * 1024.0;
                std::fprintf(stderr,
                             "[kv-tier] graph: no capture, allowance released %zu B (%.1f MiB) | "
                             "reserved %zu -> %zu B | resident %u -> %u of %u page(s)\n",
                             released, static_cast<double>(released) / kMib, reserved_before,
                             resolution.runtime_reservation_bytes, resident_before,
                             resolution.resident_page_groups, resolution.main_page_groups);
                std::fflush(stderr);
            }
        }
    }
    // port (sm_89): a residency plan addresses EVERY logical page - the full-attention layers read
    // the whole history - so nothing may be masked. The window therefore keeps everything: sink 0
    // and a span as long as the logical address space, which makes eff_window == live on every
    // round. What is left of the absent-page machinery is then a pure fetch path: a page that is not
    // resident is copied back before the step reads it, and the append path refuses to grow past
    // what the pool can hold. The decoder layout refuses a Device pool below the logical capacity
    // unless a retention contract is in force, and that gate reads the environment at layout time
    // (state/decoder_state.cpp), so the contract has to be declared before the plan is finalized.
    if (resolution.kv_host_residency_active) {
        // P8: an explicit environment window wins. It is the only way to ask this plan for a
        // BOUNDED read set (sink + newest window + the selector's keep set) instead of "keep
        // everything", and with the page-in leg on by default such a read set is what lets a
        // prompt longer than the arena run at all. Without an explicit request the plan keeps the
        // masking-free contract it was designed for. The environment must be consulted BEFORE the
        // set_environment_value() below, which is itself what the residency arm publishes.
        const bool env_window = models::text_arch::kv_eviction_window_from_environment_enabled();
        if (!env_window) {
            set_environment_value("NINFER_KV_EVICT_WINDOW",
                                  std::to_string(resolution.logical_page_groups));
            models::text_arch::install_kv_eviction_window(0, resolution.logical_page_groups);
        }
        constexpr double kMib = 1024.0 * 1024.0;
        // port (sm_89): say which slack produced the split. 512 MiB is a legal override and the arm
        // that reproduces the paging collapse, so the log has to name the value in force rather than
        // leave the reader to assume the default.
        std::fprintf(stderr,
                     "[kv-residency] slack=%.0f MiB (%s) usable=%.0f MiB logical=%u page(s) "
                     "resident=%u page(s) (%.1f%%) device_kv=%.1f MiB host_kv=%.1f MiB\n",
                     static_cast<double>(resolution.residency_slack_bytes) / kMib,
                     slack_choice.source.c_str(),
                     static_cast<double>(resolution.available_after_weights_bytes) / kMib,
                     resolution.logical_page_groups, resolution.resident_page_groups,
                     100.0 * static_cast<double>(resolution.resident_page_groups) /
                         static_cast<double>(resolution.logical_page_groups),
                     static_cast<double>(resolution.device_kv_payload_bytes) / kMib,
                     static_cast<double>(resolution.host_kv_payload_bytes) / kMib);
        std::fflush(stderr);
    }
    auto sequence = std::move(planner).finalize(resolution.main_page_groups,
                                                resolution.resident_page_groups,
                                                resolution.host_kv_payload_bytes);
    // port (sm_89): the layout's own KV payload, not the stride estimate - the draft cache adds one
    // page of its own, which a per-page stride cannot see. This is the Device side of the two-tier
    // account the ledger and the summaries report.
    resolution.device_kv_payload_bytes = sequence.kv_payload_bytes();
    // O1 graph opt-in: the graph allowance (50 MiB) is added to the finalized plan after the
    // residency resolution was priced; the sequence plan is authoritative for allocation. Accept
    // that exact delta for the experiment while still requiring the token capacity to match.
    const std::size_t graph_delta =
        sequence.device_reservation_bytes() >= resolution.runtime_reservation_bytes
            ? sequence.device_reservation_bytes() - resolution.runtime_reservation_bytes
            : 0;
    const bool o1_graph_reservation_relax =
        std::getenv("NINFER_O1_GRAPH") != nullptr &&
        graph_delta >= (32ULL << 20) && graph_delta <= (64ULL << 20);
    if ((sequence.device_reservation_bytes() != resolution.runtime_reservation_bytes &&
         !o1_graph_reservation_relax) ||
        sequence.kv_capacity() != resolution.resolved_tokens) {
        throw std::logic_error(
            "resolved KV capacity does not match the finalized Program plan (plan reservation " +
            std::to_string(sequence.device_reservation_bytes()) + " vs resolved " +
            std::to_string(resolution.runtime_reservation_bytes) + ", delta " +
            std::to_string(graph_delta) + ", plan tokens " +
            std::to_string(sequence.kv_capacity()) + " vs resolved tokens " +
            std::to_string(resolution.resolved_tokens) + ", graph_requested " +
            std::to_string(static_cast<int>(graph_requested)) + ", use_cuda_graph " +
            std::to_string(static_cast<int>(options.use_cuda_graph)) + ")");
    }
    options.context_cache.host_capacity_bytes = sequence.host_capacity_bytes();
    // appendix IK: decide the eviction contract here - the only place where the resolved arena,
    // the host budget, the per-lane requirement and the KV dtype are all known. The environment
    // still wins when it names the contract, so every recorded experiment is reproducible.
    {
        const bool env_named = models::text_arch::kv_eviction_window_from_environment_enabled();
        const std::uint32_t page_tokens = capacity_curve.main_page_tokens;
        const std::uint32_t per_lane_pages =
            (page_tokens != 0 && options.max_context != 0)
                ? (options.max_context + page_tokens - 1U) / page_tokens
                : 0U;
        const std::uint32_t lanes = per_lane_pages != 0
                                        ? resolution.main_page_groups / per_lane_pages
                                        : 0U;
        const std::uint64_t retained_percent =
            (per_lane_pages != 0 && options.max_concurrency != 0)
                ? 100ULL * (resolution.main_page_groups / options.max_concurrency) /
                      per_lane_pages
                : 0ULL;
        const std::uint64_t host_needed =
            static_cast<std::uint64_t>(per_lane_pages) * options.max_concurrency *
            capacity_curve.bytes_per_additional_main_page_group;
        std::uint32_t reasons = 0;
        if (lanes < options.max_concurrency) { reasons |= 1U; }
        // The <2% band starts at 58% retention (appendices GV/GW/GX).
        if (retained_percent >= 58ULL) { reasons |= 2U; }
        if (sequence.host_capacity_bytes() >= host_needed) { reasons |= 4U; }
        if (models::text_arch::kv_absent_pages_supported_for(options.kv_cache)) { reasons |= 8U; }
        const bool supported = (reasons & 8U) != 0;
        const bool wanted = env_named || options.evict_contract == EvictionContract::On ||
                            (options.evict_contract == EvictionContract::Auto &&
                             (reasons & 7U) == 7U);
        const bool effective = wanted && supported;
        if (effective && !env_named) {
            models::text_arch::install_kv_eviction_window(options.evict_sink_pages,
                                                        options.evict_window_pages);
        }
        resolution.evict_contract_effective = effective ? 1U : 0U;
        resolution.evict_contract_reasons   = reasons;
    }
    instance->kv_capacity_resolution          = resolution;
    planning.complete();
    StartupPhaseScope program(options.startup_observer, StartupPhase::ProgramInitialize);
    // port (sm_89) / upstream 19367582: the graph term of the plan is still the static topology
    // allowance, and the capture itself is what turns it into a real allocation. Read the Device
    // around that step so the retained growth is measured, and treat a Device allocation failure
    // as one recoverable sizing miss instead of a dead startup.
    const auto before_program = device_memory_snapshot(device.device);
    try {
        models::text_arch::set_pending_tree16_scratch_headroom_bytes(
            instance->tree16_scratch_headroom_bytes());
        instance->program = models::text_arch::create_program(instance->parameters,
                                                           std::move(sequence), device,
                                                           options.startup_observer);
    } catch (const DeviceAllocationError& error) {
        // One recovery: keep the explicit capacity and every execution feature, and give back the
        // automatic part of the KV arena. An explicit capacity is never rewritten here.
        if (options.kv_capacity.mode != KvCapacityMode::Automatic) { throw; }
        auto recovery_planner =
            models::text_arch::make_sequence_planner(instance->parameters, device, options);
        const auto& recovery_curve            = recovery_planner.capacity_curve();
        const std::uint32_t floor_pages       = recovery_curve.minimum_main_page_groups;
        const std::size_t floor_reservation   = recovery_curve.reservation_bytes(floor_pages);
        if (floor_pages >= resolution.main_page_groups) { throw; }
        const std::size_t planning_available =
            floor_reservation + resolution.automatic_headroom_bytes;
        // Same three ledgers as the first attempt: the recovery layouts the same artifact with the
        // same slot count, so only the KV half of the curve moves.
        ContextCapacityCurve recovery_joint = joint_capacity_curve;
        recovery_joint.kv                   = recovery_curve;
        auto recovered = resolve_kv_capacity(options.kv_capacity, recovery_curve,
                                            planning_available);
        if (joint_sizing) {
            recovered = resolve_context_capacity(options.kv_capacity, joint_cache, recovery_joint,
                                                 planning_available,
                                                 /*checkpoint_interval=*/0);
        }
        recovered.available_after_weights_bytes = resolution.available_after_weights_bytes;
        recovered.available_after_startup_bytes = resolution.available_after_startup_bytes;
        recovered.evict_contract_effective      = resolution.evict_contract_effective;
        recovered.evict_contract_reasons        = resolution.evict_contract_reasons;
        std::fprintf(stderr,
                     "[budget] Program allocation failed (%s); retrying once with the minimum KV "
                     "capacity (%u -> %u page groups)\n",
                     error.what(), resolution.main_page_groups, recovered.main_page_groups);
        std::fflush(stderr);
        auto recovered_plan = std::move(recovery_planner).finalize(recovered.main_page_groups);
        options.context_cache.host_capacity_bytes = recovered_plan.host_capacity_bytes();
        instance->kv_capacity_resolution          = recovered;
        record_tier_policy_fallback("program_kv_min_capacity_recovery");
        models::text_arch::set_pending_tree16_scratch_headroom_bytes(
            instance->tree16_scratch_headroom_bytes());
        instance->program = models::text_arch::create_program(instance->parameters,
                                                            std::move(recovered_plan), device,
                                                            options.startup_observer);
    }
    device.synchronize();
    program.complete();
    if (instance->program) {
        const auto ssd_stats = instance->program->ssd_tier_stats();
        if (ssd_stats.qsa.refusal_count > 0 || ssd_reason_is_refusal(ssd_stats.qsa.refusal) ||
            ssd_stats.spill.refusal_count > 0 ||
            ssd_reason_is_refusal(ssd_stats.spill.refusal)) {
            record_tier_policy_fallback("ssd_store_refused");
        }
        if (ssd_stats.counters.qsa_backing_grow_refusals > 0) {
            record_tier_policy_fallback("ssd_qsa_backing_grow_refused");
        }
        if (ssd_stats.counters.spill_grow_refusals > 0) {
            record_tier_policy_fallback("ssd_spill_grow_refused");
        }
    }
    // T156 (V10-01): the sizing decision, reported where it was taken. The three ledgers are the
    // ones the automatic path priced against one budget: page groups, the StateImages the anchor
    // holds, and the workspace inside that anchor. It replaces a line that quoted a plan after the
    // allocation it never shaped, with the state account hard-coded to zero.
    if (const char* joint = std::getenv("NINFER_CONTEXT_JOINT_PLAN");
        joint != nullptr && *joint == '1') {
        const std::uint64_t state_bytes =
            static_cast<std::uint64_t>(state_image_bytes) * anchor_state_slots;
        constexpr std::uint64_t kMib = 1024ULL * 1024ULL;
        std::fprintf(stderr,
                     "[joint] sizing: auto=%d joint=%d pages=%u/%u reservation=%llu MiB | "
                     "state=%llu MiB (%u slot(s) x %llu B, inside the anchor) | slack=%llu MiB\n",
                     options.kv_capacity.mode == KvCapacityMode::Automatic ? 1 : 0,
                     joint_sizing ? 1 : 0, resolution.main_page_groups,
                     resolution.maximum_main_page_groups,
                     static_cast<unsigned long long>(resolution.runtime_reservation_bytes / kMib),
                     static_cast<unsigned long long>(state_bytes / kMib), anchor_state_slots,
                     static_cast<unsigned long long>(state_image_bytes),
                     static_cast<unsigned long long>(resolution.planned_slack_bytes / kMib));
        std::fflush(stderr);
    }
    // T156 (upstream 049d5fb4): the verification, now that the layout is in hand. The stride the
    // sizing used came from the same host layout this accessor reads (StateImageStore::image_bytes
    // returns `device_->host_layout().image_bytes`), so the two must agree; the state bytes are
    // part of the reservation above, not a second charge on top of it.
    if (const char* joint = std::getenv("NINFER_CONTEXT_JOINT_PLAN");
        joint != nullptr && *joint == '1') {
        const auto& geometry = instance->program->checkpoint_geometry();
        // P1a: the layout allocates one physical Device image per `device_state_image_slots()`, not
        // one per logical identity (`lanes + extra`). Both are printed so the Device bill and the
        // logical set the store can name cannot be confused with each other again.
        const std::uint64_t lanes = options.max_concurrency;
        const std::uint64_t logical_slots =
            lanes + options.context_cache.device_state_slots.value_or(lanes);
        const std::uint64_t slots =
            models::text_arch::detail::device_state_image_slots(
                static_cast<std::uint32_t>(logical_slots));
        constexpr std::uint64_t kMib = 1024ULL * 1024ULL;
        std::fprintf(stderr,
                     "[joint] exact: reservation=%llu MiB | state=%llu MiB (%llu slot(s) x %llu B, "
                     "logical=%llu) | stride planned=%llu B match=%d\n",
                     static_cast<unsigned long long>(
                         instance->kv_capacity_resolution.runtime_reservation_bytes / kMib),
                     static_cast<unsigned long long>(geometry.state_image_bytes * slots / kMib),
                     static_cast<unsigned long long>(slots),
                     static_cast<unsigned long long>(geometry.state_image_bytes),
                     static_cast<unsigned long long>(logical_slots),
                     static_cast<unsigned long long>(state_image_bytes),
                     geometry.state_image_bytes == state_image_bytes ? 1 : 0);
        std::fflush(stderr);
    }
    {
        // Everything this Program owns is explicit except what the capture and the driver keep;
        // the difference against the reservation is the measured startup retainer.
        const auto after_program = device_memory_snapshot(device.device);
        instance->startup_retained_bytes =
            device_memory_growth(before_program, after_program) -
            static_cast<std::int64_t>(instance->kv_capacity_resolution.runtime_reservation_bytes);
        if (const auto summary = instance->program->memory_summary(); summary.cuda_graph) {
            // The estimate is a per-topology constant; this line says whether it held. Printed,
            // not enforced: the arena above has already been placed from the plan.
            if (summary.cuda_graph->preparation_increment_bytes >
                static_cast<std::int64_t>(summary.cuda_graph_allowance_bytes)) {
                std::fprintf(stderr,
                             "[graph] capture exceeded the planned allowance by %.1f MiB; "
                             "keep the arena and record the measured cost\n",
                             static_cast<double>(summary.cuda_graph->preparation_increment_bytes -
                                                 static_cast<std::int64_t>(
                                                     summary.cuda_graph_allowance_bytes)) /
                                 1048576.0);
                std::fflush(stderr);
            }
        }
    }
    instance->kv_capacity_resolution.free_after_startup_bytes = current_free_device_bytes(options.wddm_evictable_budget);
    if (options.enable_vision && options.expert_cache_bytes == 0 && !options.expert_host_copy) {
        // A fully resident plan has no expert pool left to shrink later. The new host-mapped token
        // embedding saves enough Device memory that a KV plan which used to fail now starts with a
        // post-startup free count below the hard floor for the deferred vision upload (need +
        // max(min_free, WDDM low)). Give up this plan here, before the engine is published, and
        // let construct_model's existing routed-experts-to-host fallback retry with real room.
        std::uint64_t vision_bytes = 0;
        std::vector<const void*> seen;
        for (const auto& weight : instance->model->weight_data()) {
            if (weight.name.rfind("vision/", 0) != 0) { continue; }
            for (const auto& part : weight.view.parts) {
                if (part.parent == nullptr || part.parent->device.type() != DeviceType::CPU) {
                    continue;
                }
                const void* parent = static_cast<const void*>(part.parent);
                bool known = false;
                for (const auto* previous : seen) {
                    if (previous == parent) { known = true; break; }
                }
                if (known) { continue; }
                seen.push_back(parent);
                vision_bytes += part.parent->geometry.bytes;
            }
        }
        if (vision_bytes != 0) {
            const auto env_positive = [](const char* name, double fallback) {
                const char* value = std::getenv(name);
                if (value == nullptr || *value == '\0') return fallback;
                char* end = nullptr;
                const double parsed = std::strtod(value, &end);
                return end != value && parsed > 0.0 ? parsed : fallback;
            };
            const double min_free_mib = env_positive("NINFER_MIN_FREE_AFTER_MIB", 600.0);
            bool wddm_governor_active = ninfer::controller_wddm_governor_enabled();
            if (wddm_governor_active && ninfer::controller_recipe_explicit_requested() &&
                !ninfer::controller_recipe_startup().applied) {
                wddm_governor_active = false;
            }
            const double wddm_low_mib =
                wddm_governor_active
                    ? env_positive("NINFER_WDDM_GOVERNOR_LOW_MIB", 700.0)
                    : env_positive("NINFER_WDDM_GOVERNOR_LOW_MIB", 0.0);
            const double floor_mib = std::max(min_free_mib, wddm_low_mib);
            const std::uint64_t required_bytes =
                vision_bytes + static_cast<std::uint64_t>(std::ceil(floor_mib * 1048576.0));
            std::size_t free_bytes = 0, total_bytes = 0;
            if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
                throw std::runtime_error(
                    "[vision-preflight] cudaMemGetInfo failed; refusing resident vision plan");
            }
            if (free_bytes < required_bytes) {
                std::fprintf(stderr,
                             "[vision-preflight] free=%.1f MiB need=%.1f + floor=%.1f MiB "
                             "(required %.1f) for a resident plan with no shrinkable expert pool; "
                             "falling back to routed experts on host\n",
                             static_cast<double>(free_bytes) / 1048576.0,
                             static_cast<double>(vision_bytes) / 1048576.0, floor_mib,
                             static_cast<double>(required_bytes) / 1048576.0);
                std::fflush(stderr);
                throw std::invalid_argument(
                    "vision upload headroom requires more free Device memory than the resident "
                    "plan leaves after startup");
            }
        }
    }
    // port (sm_89): the two KV tiers, itemised in the same ledger the expert tiers use. Device holds
    // the resident page groups; the Host tier holds the payload of every logical page that is not
    // resident. Reported only for a tiered plan - a fully resident engine has one tier and the old
    // silence, so every recorded run keeps its log shape.
    if (resolution.kv_host_residency_active) {
        const auto runtime = instance->program->memory_summary();
        instance->ledger.set_cap(core::Tier::Device, resolution.runtime_reservation_bytes);
        (void)instance->ledger.reserve(core::Tier::Device, "kv-device",
                                       resolution.device_kv_payload_bytes);
        instance->ledger.set_cap(core::Tier::Host, runtime.host_context_capacity_bytes);
        (void)instance->ledger.reserve(core::Tier::Host, "kv-host",
                                       resolution.host_kv_payload_bytes);
        instance->ledger.report(resolution.device_kv_payload_bytes +
                                resolution.host_kv_payload_bytes);
    }
    const auto& stats = instance->model->storage_stats();
    LoadSummary summary;
    summary.architecture = models::architecture_name(instance->model->config().text.architecture);
    summary.model_name   = instance->model->info().name;
    // The memory summary's rotary facts: the window every pool below was sized against. Reported
    // here (with the rest of the startup ledger) because the reported capacity - not the trained
    // one - is what max_context is checked against.
    if (const auto& rope = instance->model->config().text.rope_parameters) {
        const auto capacity =
            rope->scaled_position_capacity(instance->model->config().text.max_position_embeddings);
        std::fprintf(stderr, "[mem] rope=%s factor=%g original_max=%u capacity=%llu\n",
                     rope->applied_rope_type(),
                     static_cast<double>(rope->yarn ? rope->yarn_factor : 1.0f),
                     rope->yarn ? rope->yarn_original_max_position_embeddings
                                : instance->model->config().text.max_position_embeddings,
                     static_cast<unsigned long long>(capacity));
        std::fflush(stderr);
    }
    summary.prefill_signature = signature;
    std::set<std::string> formats;
    for (const auto& weight : instance->model->weight_data()) {
        for (const auto& part : weight.view.parts) {
            formats.emplace(artifact::format_name(part.parent->geometry.format));
        }
    }
    summary.weight_formats.assign(formats.begin(), formats.end());
    summary.load_seconds         = std::chrono::duration<double>(Clock::now() - start).count();
    summary.upload_seconds       = stats.upload_seconds;
    summary.artifact_bytes_read  = stats.read_bytes;
    summary.host_to_device_bytes = stats.h2d_bytes;
    summary.peak_staging_bytes   = stats.peak_staging_bytes;
    summary.device_object_count  = stats.device_object_count;
    summary.host_object_count    = stats.host_object_count;
    summary.context_cost         = std::move(context_cost.summary);
    summary.kv_main_page_groups                = resolution.main_page_groups;
    summary.kv_max_main_page_groups            = resolution.maximum_main_page_groups;
    summary.kv_resolved_tokens                 = resolution.resolved_tokens;
    summary.kv_runtime_reservation_bytes       = resolution.runtime_reservation_bytes;
    summary.kv_planned_slack_bytes             = resolution.planned_slack_bytes;
    summary.kv_available_after_weights_bytes   = resolution.available_after_weights_bytes;
    summary.kv_available_after_startup_bytes =
        instance->kv_capacity_resolution.available_after_startup_bytes;
    summary.kv_bytes_per_additional_page_group = resolution.bytes_per_additional_main_page_group;
    summary.kv_logical_page_groups             = resolution.logical_page_groups != 0
                                                     ? resolution.logical_page_groups
                                                     : resolution.main_page_groups;
    summary.kv_resident_page_groups            = resolution.resident_page_groups != 0
                                                     ? resolution.resident_page_groups
                                                     : resolution.main_page_groups;
    summary.kv_device_payload_bytes            = resolution.device_kv_payload_bytes;
    summary.kv_host_payload_bytes              = resolution.host_kv_payload_bytes;
    summary.kv_residency_slack_bytes           = resolution.residency_slack_bytes;
    return {std::move(instance), std::move(summary), std::move(context_cost.model)};
}

// A capacity plan that does not fit the resident weights is not a broken configuration: the same
// artifact runs with the routed experts on the host. The device allocations come straight from
// cudaMalloc (core/arena.cu), so unwinding the first attempt returns every byte to the driver and
// the retry plans against the full budget again.
[[nodiscard]] bool kv_capacity_shortage(const std::invalid_argument& error) noexcept {
    const char* what = error.what();
    return what != nullptr && std::strstr(what, "Engine runtime reservation requires") != nullptr;
}

[[nodiscard]] bool vision_headroom_shortage(const std::invalid_argument& error) noexcept {
    const char* what = error.what();
    return what != nullptr &&
           std::strstr(what, "vision upload headroom requires more free Device memory") != nullptr;
}

// port (sm_89): an artifact that gives every expert its own object cannot be loaded as resident
// weights - a bank-wide row region runs past a parent that holds one expert. The loader says so,
// and the same artifact runs fine as a streamed tier, so treat it as a request to stream instead of
// a broken artifact. Only when the caller asked for resident weights (pool = 0): with a pool the
// message means what it says.
[[nodiscard]] bool resident_moe_needs_streaming(const std::invalid_argument& error) noexcept {
    const char* what = error.what();
    return what != nullptr &&
           std::strstr(what, "weight bank exceeds its parent or native matrix domain") != nullptr;
}

} // namespace

ConstructedModel construct_model(EngineOptions& options, DeviceContext& device) {
    tier_policy_fallback_buffer.clear();
    // Attach the actual startup fallback tokens to every successful construction, including the
    // retry paths below (the failed attempt's events are kept in the same per-thread buffer).
    const auto finish_with_fallbacks = [](ConstructedModel constructed) {
        if (constructed.instance) {
            constructed.instance->set_tier_policy_fallbacks(tier_policy_fallback_buffer);
        }
        return constructed;
    };
    try {
        return finish_with_fallbacks(construct_model_once(options, device));
    } catch (const models::text_arch::QsaStreamTierUnavailable& error) {
        // task-42 (A7 Layer 3): streamed QSA host tier exhausted its in-runtime fallbacks
        // (pinned shrink ladder -> pageable window -> device-resident fit gate). Replan the same
        // scene as non-streamed paged KV (host KV + SSD spill, same max_context). Explicit
        // operator storage/fallback envs are encoded in replan_allowed(); never override them.
        if (!error.replan_allowed()) { throw; }
        // Scoped NINFER_QSA_STREAMED=0: qsa_streamed_enabled() reads it at every planning site;
        // the partially materialized model unwinds here and construct_model_once() re-solves the
        // TierBudgetPlan for the paged-KV layout. Restore the operator env on scope exit.
        class ScopedNonStreamedQsa {
        public:
            ScopedNonStreamedQsa() {
                const char* v = std::getenv("NINFER_QSA_STREAMED");
                had_ = v != nullptr;
                if (had_) { saved_ = v; }
#if defined(_WIN32)
                _putenv_s("NINFER_QSA_STREAMED", "0");
#else
                setenv("NINFER_QSA_STREAMED", "0", 1);
#endif
            }
            ~ScopedNonStreamedQsa() {
#if defined(_WIN32)
                _putenv_s("NINFER_QSA_STREAMED", had_ ? saved_.c_str() : "");
#else
                if (had_) { setenv("NINFER_QSA_STREAMED", saved_.c_str(), 1); }
                else { unsetenv("NINFER_QSA_STREAMED"); }
#endif
            }
            ScopedNonStreamedQsa(const ScopedNonStreamedQsa&)            = delete;
            ScopedNonStreamedQsa& operator=(const ScopedNonStreamedQsa&) = delete;
        private:
            bool        had_ = false;
            std::string saved_;
        } non_streamed_qsa;
        EngineOptions replanned = options;
        record_tier_policy_fallback("qsa_non_streamed_paged_kv");
        std::fprintf(stderr,
                     "[tier-plan] fallbacks=[ram_pin_refused->non_streamed_paged_kv] "
                     "reason=\"%s\" max_context=%u concurrency=%u; retrying with non-streamed "
                     "paged KV (host KV + SSD spill, TierBudgetPlan re-solve)\n",
                     error.what(), options.max_context, options.max_concurrency);
        std::fflush(stderr);
        try {
            auto constructed = construct_model_once(replanned, device);
            options          = replanned;
            return finish_with_fallbacks(std::move(constructed));
        } catch (const std::exception& retry_error) {
            std::fprintf(stderr,
                         "[tier-plan] fallback_failed=[ram_pin_refused->non_streamed_paged_kv] "
                         "reason=\"%s\"\n", retry_error.what());
            std::fflush(stderr);
            throw std::runtime_error(
                std::string("QSA streamed KV unavailable (") + error.what() +
                "); non-streamed paged-KV replan failed: " + retry_error.what());
        }
    } catch (const std::invalid_argument& error) {
        // A per-expert artifact cannot be loaded as resident weights. Ask for the streamed tier and
        // retry before anything else: the request was "no pool", not "this artifact is broken".
        if (options.expert_cache_bytes == 0 && !options.expert_host_copy &&
            resident_moe_needs_streaming(error) &&
            std::getenv("NINFER_NO_EXPERT_FALLBACK") == nullptr) {
            EngineOptions streamed      = options;
            streamed.expert_cache_bytes = kExpertCacheAuto;
            record_tier_policy_fallback("routed_experts_streamed");
            std::fprintf(stderr,
                         "[fallback] %s; retrying with the routed experts streamed from the "
                         "artifact\n", error.what());
            std::fflush(stderr);
            auto constructed = construct_model_once(streamed, device);
            options          = streamed;
            return finish_with_fallbacks(std::move(constructed));
        }
        if (options.expert_cache_bytes != 0 || options.expert_host_copy ||
            (!kv_capacity_shortage(error) && !vision_headroom_shortage(error)) ||
            std::getenv("NINFER_NO_EXPERT_FALLBACK") != nullptr) {
            throw;
        }
        // The routed experts can live in host RAM or be read from the artifact on demand. RAM is
        // the faster tier (~15 against ~9 tok/s here), but the retained replica needs the whole
        // expert payload resident, so the file tier takes over when RAM cannot hold it. The
        // payload is about three quarters of the artifact (the dense part is the rest), and a
        // quarter of the free RAM stays with the rest of the system.
        std::error_code size_error;
        const auto artifact_bytes   = std::filesystem::file_size(options.artifact_path, size_error);
        const auto free_host_bytes  = current_free_host_bytes();
        const auto expert_estimate  = artifact_bytes / 4 * 3;
        bool ram_fits = !size_error && artifact_bytes != 0 &&
                        (free_host_bytes == 0 || free_host_bytes / 4 * 3 >= expert_estimate);
        if (const char* forced = std::getenv("NINFER_EXPERT_FALLBACK"); forced != nullptr && *forced) {
            ram_fits = std::strcmp(forced, "file") != 0;
        }
        EngineOptions fallback      = options;
        fallback.expert_host_copy   = ram_fits;
        fallback.expert_cache_bytes = kExpertCacheAuto;
        // The graph decision stays with the controller and with the capture guard, even here: a
        // tier that cannot hold every layer fails the guard inside construct_model_once() and says
        // why ("layer needs host fetch"), while a tier that can hold every layer is capturable and
        // keeps the caller's default-on graph. Forcing the flag off here made the fallback silently
        // diverge from every other construction, with nothing in the log to explain it.
        std::fprintf(stderr,
                     "[fallback] resident weights leave no room for the requested KV capacity "
                     "(%s); retrying with the routed experts in %s - decode will be slower\n",
                     error.what(), ram_fits ? "host RAM" : "the artifact, no RAM replica fits");
        std::fflush(stderr);
        record_tier_policy_fallback(ram_fits ? "routed_experts_host_ram"
                                             : "routed_experts_artifact");
        auto constructed = construct_model_once(fallback, device);
        // The engine reads the flags back when it runs, so it has to see the mode that is
        // actually in force.
        options = fallback;
        return finish_with_fallbacks(std::move(constructed));
    }
}

} // namespace ninfer::runtime
