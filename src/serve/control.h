#pragma once

// T131: the control plane's HTTP face. One JSON shape for the engine's controller state, used by
// both /monitor/info (the read-only dashboard panel) and /control/* (the writes), so the console
// never has to reconcile two spellings of the same three knobs.

#include "ninfer/engine.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace ninfer::serve {

[[nodiscard]] nlohmann::json
controller_control_json(const Engine::ControllerControlState& state);

// Plain observation behind GET /control/state.runtime. The live handler fills this from the
// GenerationService's Engine; keeping the shape separate makes the JSON names, number types and
// the admission-slot arithmetic host-testable without a loaded model.
struct RuntimeControlObservation {
    std::uint32_t configured_concurrency        = 0;
    std::uint32_t running_requests              = 0;
    std::uint32_t prefilling_requests           = 0;
    std::uint32_t decode_ready_requests         = 0;
    std::uint32_t waiting_requests              = 0;
    std::uint32_t state_image_active_base_slots = 0;
    std::uint32_t state_image_max_base_slots    = 0;
    std::uint64_t expert_pool_capacity_bytes    = 0;
    bool qsa_stream_enabled                     = false;
    std::int32_t qsa_stream_slots               = 0;
    std::uint64_t qsa_stream_window_blocks      = 0;
    double wddm_free_mib                        = -1.0;
    bool wddm_active                            = false;
};

[[nodiscard]] nlohmann::json runtime_control_json(const RuntimeControlObservation& observation);

// Plain observation behind GET /control/state.tiers (three-tier memory design §6.1). Fields the
// Engine does not publish yet stay std::nullopt and serialize as JSON null; `unobserved` lists
// those paths so a real zero is never confused with "not measured". The handler fills this from
// existing Engine getters; the engine-side getters for SSD/counter/host-arena fields are listed in
// docs/maintainer/three-tier-telemetry-2026-12-31.md.
struct TierStateObservation {
    // VRAM (MiB unless noted).
    std::optional<double> vram_used_mib;
    std::optional<double> vram_free_mib;
    std::optional<double> vram_target_free_mib;
    std::optional<double> vram_reserve_mib;
    std::optional<double> expert_pool_mib;
    std::optional<double> kv_device_mib;
    std::optional<std::int64_t> qsa_slots;
    std::optional<double> qsa_slot_mib;
    std::optional<double> state_images_mib;
    std::optional<double> state_images_logical_mib;
    std::optional<double> qsa_index_mib;
    std::optional<double> qsa_index_device_mib;
    std::optional<std::int64_t> qsa_table_rows;
    std::optional<std::int64_t> qsa_active_table_rows;
    std::optional<double> workspace_mib;
    std::optional<double> graphs_mib;
    // RAM (MiB).
    std::optional<double> expert_arena_mib;
    std::optional<double> expert_pinned_mib;
    std::optional<double> expert_pageable_mib;
    std::optional<double> host_kv_mib;
    std::optional<double> host_kv_used_mib;
    std::optional<double> qsa_window_mib;
    std::optional<double> qsa_slot_table_mib;
    std::optional<double> qsa_index_host_mib;
    std::optional<double> state_host_mib;
    std::optional<double> staging_mib;
    // SSD.
    std::optional<std::string> ssd_dir;
    std::optional<double> ssd_free_mib;
    std::optional<double> ssd_headroom_mib;
    std::optional<double> qsa_capacity_mib;
    std::optional<double> qsa_allocated_mib;
    std::optional<double> qsa_written_mib;
    std::optional<double> spill_capacity_mib;
    std::optional<double> spill_allocated_mib;
    std::optional<double> spill_written_mib;
    std::optional<std::int64_t> stale_files;
    // Policy.
    std::string policy_mode            = "auto";
    std::string policy_source          = "controller";
    bool policy_repeatable             = false;
    std::vector<std::string> policy_fallbacks;
    std::vector<std::string> policy_explicit;
    // Counters.
    std::optional<std::int64_t> qsa_slot_misses;
    std::optional<std::int64_t> qsa_window_hits;
    std::optional<std::int64_t> qsa_backing_reads;
    std::optional<std::int64_t> kv_spill_need;
    std::optional<std::int64_t> kv_spill_freed;
    std::optional<std::int64_t> kv_restored;
    std::optional<std::int64_t> checkpoint_replica_dropped;
    std::optional<std::int64_t> kv_fetched_pages;
    std::optional<std::int64_t> kv_spilled_pages;
    std::optional<std::int64_t> kv_fetched_bytes;
    std::optional<std::int64_t> kv_spilled_bytes;
};

[[nodiscard]] nlohmann::json tier_state_json(const TierStateObservation& observation);

} // namespace ninfer::serve
