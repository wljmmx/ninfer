#pragma once

#include "models/common/text_arch/config.h"
#include "models/registry.h"

#include <variant>

namespace ninfer::models {

// The geometry the registry compares, taken from the artifact's own parsed text config. Kept out of
// registry.h because filling it needs the parsed record, and registry.h must stay includable from
// that record's own header.
[[nodiscard]] inline Qwen4Geometry qwen4_geometry_of(const text_arch::TextConfig& config) noexcept {
    Qwen4Geometry out;
    out.hidden_size       = config.hidden_size;
    out.num_hidden_layers = config.num_hidden_layers;
    if (const auto* moe = std::get_if<text_arch::MoeConfig>(&config.ffn)) {
        out.num_experts         = moe->num_experts;
        out.num_experts_per_tok = moe->num_experts_per_tok;
    }
    if (config.ple) { out.ple_embed_dim = config.ple->embed_dim; }
    if (config.hc) { out.hc_lowrank = config.hc->lowrank; }
    return out;
}

} // namespace ninfer::models
