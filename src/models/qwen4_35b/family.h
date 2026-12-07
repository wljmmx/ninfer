#pragma once

#include "models/registry.h"

namespace ninfer::models::qwen4_35b {

// Qwen4-35B-A3B: the MoE release on the same qwen4exp artifact schema.
// hidden 2048, 40 text blocks, 256 routed experts (top-8), PLE row width 2048, HC rank 256.
// The GGUF's `block_count` is 41 because it fuses the MTP draft head as one extra block
// (`blk.40.nextn.*`, `nextn_predict_layers=1`); that block is a draft component, not a text
// layer, so the text depth is block_count - nextn_predict_layers = 40 (P103).
[[nodiscard]] constexpr Qwen4Geometry geometry() noexcept {
    return Qwen4Geometry{2048, 40, 256, 8, 2048, 256};
}

[[nodiscard]] constexpr bool claims(const Qwen4Geometry& geometry) noexcept {
    const auto own = qwen4_35b::geometry();
    return geometry.hidden_size == own.hidden_size &&
           geometry.num_hidden_layers == own.num_hidden_layers &&
           geometry.num_experts == own.num_experts &&
           geometry.num_experts_per_tok == own.num_experts_per_tok &&
           geometry.ple_embed_dim == own.ple_embed_dim && geometry.hc_lowrank == own.hc_lowrank;
}

} // namespace ninfer::models::qwen4_35b
