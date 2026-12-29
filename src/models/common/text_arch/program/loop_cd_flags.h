#pragma once

#include "ops/loop/loop_adapter.hpp"

#include <cstddef>

namespace ninfer::models::text_arch::execution {

// Loop dual-coda adapters train their coda LoRA deltas with a per-token gate keyed by the sticky
// "</think>" flag (see strata_dual_coda_loop_v1). The gate is part of the adapter contract, not an
// optional quality knob: without it every post-</think> coda delta is scaled by 1 instead of the
// trained cd_omega. Only the dual-coda path has coda LoRAs; gated_workspace adapters use the
// separate hooks and never enter this gate.
inline bool loop_cd_flag_gating_enabled() {
    const auto& adapter = ninfer::loop::loop_adapter();
    return adapter.loaded() && adapter.dual_coda && adapter.cd_thinking &&
           !ninfer::loop::loop_adapter_bypass() && ninfer::loop::loop_coda_gating_active();
}

// Dual-coda's gate is the sticky close flag: flag=1 from the first think_end_id token onwards,
// including that token itself. The loader defines the sticky form with think_start_id ==
// kLoopStickyClose and think_end_id == 248069. Scanning backwards is enough for a single token,
// while prefill fills each token's flag from the prefix state via loop_cd_fill_omega.
template <class Token>
inline bool loop_cd_sticky_seen(const Token* tokens, std::size_t count) {
    const auto& adapter = ninfer::loop::loop_adapter();
    if (tokens == nullptr || adapter.think_end_id < 0) { return false; }
    for (std::size_t i = count; i-- > 0;) {
        if (tokens[i] == adapter.think_end_id) { return true; }
    }
    return false;
}

} // namespace ninfer::models::text_arch::execution
