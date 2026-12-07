#pragma once

#include "models/registry.h"

namespace ninfer::models::qwen3_8_flash {

// Qwen3.8-Flash-Next: the shape the qwen4exp artifact schema was first published with.
// hidden 2560, 48 blocks, 512 routed experts (top-10), PLE row width 2560, HC rank 320.
[[nodiscard]] constexpr Qwen4Geometry geometry() noexcept {
    return Qwen4Geometry{2560, 48, 512, 10, 2560, 320};
}

[[nodiscard]] constexpr bool claims(const Qwen4Geometry& geometry) noexcept {
    const auto own = qwen3_8_flash::geometry();
    return geometry.hidden_size == own.hidden_size &&
           geometry.num_hidden_layers == own.num_hidden_layers &&
           geometry.num_experts == own.num_experts &&
           geometry.num_experts_per_tok == own.num_experts_per_tok &&
           geometry.ple_embed_dim == own.ple_embed_dim && geometry.hc_lowrank == own.hc_lowrank;
}

} // namespace ninfer::models::qwen3_8_flash
