#pragma once

// T131: the control plane's HTTP face. One JSON shape for the engine's controller state, used by
// both /monitor/info (the read-only dashboard panel) and /control/* (the writes), so the console
// never has to reconcile two spellings of the same three knobs.

#include "ninfer/engine.h"

#include <nlohmann/json.hpp>

#include <cstdint>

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

} // namespace ninfer::serve
