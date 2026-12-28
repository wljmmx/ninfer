#pragma once

// The controller's current dynamic StateImage lane count, shared with the execution layer.
//
// The state-image scheduler owns how many base StateImage slots are mapped right now
// (Program::state_image_active_base_slots): it grows on admission demand and shrinks at an idle
// boundary, so C4/C8 are ceilings, not the live lane count. The R2 seat-swap budget and the
// prefetch demand/cutoff must follow that live count instead of any configured concurrency.
// This tiny lock-free cell lets ExpertStream/ffn/ModelInstance read it without threading a Program
// pointer through every execution API. It is observation/policy input only - no CUDA work.
//
// 0 means "no dynamic state store on this path"; current_dynamic_state_lanes() then reports the
// neutral one-lane fallback.

#include <atomic>
#include <cstdint>

namespace ninfer {

inline std::atomic<std::uint32_t>& dynamic_state_lanes_cell() noexcept {
    static std::atomic<std::uint32_t> value{0};
    return value;
}

inline void note_dynamic_state_lanes(std::uint32_t lanes) noexcept {
    dynamic_state_lanes_cell().store(lanes, std::memory_order_relaxed);
}

[[nodiscard]] inline std::uint32_t current_dynamic_state_lanes() noexcept {
    const auto lanes = dynamic_state_lanes_cell().load(std::memory_order_relaxed);
    return lanes == 0 ? 1U : lanes;
}

} // namespace ninfer
