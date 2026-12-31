#pragma once

#include <cstdint>
#include <span>

// task-29: opt-in last-layer dead-work pruning for ordinary single-lane prefill.
//
// Strata v0.2.47 STRATA_PF_PRUNE_L39 (0071/0073/0077) lets the last QSA layer skip its
// post-append work when nothing consumes the chunk's hidden rows. NInfer has the same dead work
// only for intermediate chunks of a prompt:
//
//   * the final chunk samples the next token from its last column's final_hidden output;
//   * `tail_hidden` is published after every chunk today (program/prefill.cpp copy_tail) and is a
//     real consumer for zero-suffix reuse / capture / MTP conditioning, so the pruned chunk must
//     suppress that publication (PrefillChunkResult::last_layer_pruned);
//   * the MTP backend consumes the whole-width continuation frame every chunk;
//   * a capture/rewrite frontier chunk supplies the checkpoint hidden;
//   * scoring (head_sample), the loop adapter, merged/batch prefill and diagnostic residual dumps
//     read the hidden or carry it across passes.
//
// The policy below is the single place those exclusions live, so the runtime and the host test
// cannot drift apart. Default is OFF (the env value absent, empty or starting with '0'); the
// documented NINFER_PREFILL_PRUNE_L39=1 (any non-zero value, matching the other ninfer opt-ins)
// arms it.
namespace ninfer::models::text_arch::execution {

struct PrefillLastLayerPruneInputs {
    bool opt_in = false;
    bool request_mtp = false;
    bool final_chunk = false;
    bool head_sample = false;
    bool split_checkpoint = false;
    bool tap_reads_last_layer = false;
    bool loop_active = false;
    bool merged_or_batch = false;
    bool last_layer_indexed = false;
    bool hc_enabled = false;
    bool diagnostics = false;
};

[[nodiscard]] inline bool prefill_last_layer_prune_env_enabled(const char* value) noexcept {
    return value != nullptr && value[0] != '\0' && value[0] != '0';
}

[[nodiscard]] inline bool
prefill_last_layer_prune_allowed(const PrefillLastLayerPruneInputs& in) noexcept {
    return in.opt_in && in.last_layer_indexed && in.hc_enabled && !in.request_mtp &&
           !in.final_chunk && !in.head_sample && !in.split_checkpoint &&
           !in.tap_reads_last_layer && !in.loop_active && !in.merged_or_batch && !in.diagnostics;
}

// DFlash2 sink target-layer membership. Shared by the prefill predicate (a tap of the last layer
// forbids pruning) and the `hc_tap_publish` guard (only target layers do the low-rank HC fold;
// the other ~35 of 40 layers had no reader for the result).
[[nodiscard]] inline bool
prefill_tap_reads_layer(std::span<const std::uint32_t> layers, std::int32_t layer) noexcept {
    if (layer < 0) { return false; }
    const auto target = static_cast<std::uint32_t>(layer);
    for (const auto candidate : layers) {
        if (candidate == target) { return true; }
    }
    return false;
}

} // namespace ninfer::models::text_arch::execution
