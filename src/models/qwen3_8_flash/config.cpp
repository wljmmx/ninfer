#include "models/qwen3_8_flash/config.h"

#include "artifact/schema.h"

#include <stdexcept>
#include <string>
#include <variant>

namespace ninfer::models::qwen3_8_flash {

using artifact::ArtifactError;

Identity identity() noexcept {
    return Identity{.mtp_architecture     = "Qwen4ExpMTP",
                    .moe                  = true,
                    .banked_experts       = true,
                    .aliased_activations  = true,
                    .four_stream_residual = true,
                    .output_gate          = "sigmoid",
                    .complete             = &complete};
}

void complete(text_arch::TextConfig& config) {
    // The residual is four streams: the embedding is expanded once, every block folds its grouped
    // normalized view to a single stream, and the correction splits the product back out. A config
    // without that structure is not this model's text block.
    if (!config.hc) {
        throw ArtifactError("Qwen4Exp text config: hc_count/hc_lowrank are required "
                            "(the residual is four streams)");
    }
    if (config.hc->count != 4) {
        throw ArtifactError("Qwen4Exp text config: hc_count must be four, got " +
                            std::to_string(config.hc->count));
    }
    if (config.hc->lowrank == 0) {
        throw ArtifactError("Qwen4Exp text config: hc_lowrank must be positive");
    }
    // The routed experts are this family's FFN.
    if (!std::holds_alternative<text_arch::MoeConfig>(config.ffn)) {
        throw ArtifactError("Qwen4Exp text config: the FFN must be a sparse MoE");
    }
}

text_arch::Config parse_config(const artifact::Directory& directory, const LoadOptions& options) {
    auto config = text_arch::parse_config(directory, options);
    if (!qwen4_family(config.text.architecture)) {
        throw ArtifactError("Qwen4Exp loader was given a text config declaring " +
                            std::string(architecture_name(config.text.architecture)));
    }
    return config;
}

} // namespace ninfer::models::qwen3_8_flash
