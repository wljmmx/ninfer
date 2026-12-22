#include "models/common/text_arch/load/bindings.h"

namespace ninfer::models::text_arch::loading {

VisionWeights bind_vision(Bindings& b, const VisionConfig& config, const TextConfig& target) {
    const auto h            = config.hidden_size;
    const auto intermediate = config.intermediate_size;
    // Task-58: vision is a cold component. Keep its weights in host memory at startup and let the
    // first image request promote them to a device arena (execution::Parameters::ensure_vision_device).
    // A text-only process never pays the 268 MiB of device capacity; after the first image the
    // promoted weights stay resident and are reused unchanged.
    constexpr auto kHost = artifact::Residency::Host;
    VisionWeights out;
    out.patch_embedding =
        b.parameter("vision/patch_embedding", {h, config.patch_width()}, {"vision/patch_input"},
                    std::nullopt, kHost);
    out.patch_embedding_bias =
        b.direct("vision/patch_embedding_bias", {h}, QType::BF16, kHost);
    out.position_embedding =
        b.direct("vision/position_embedding", {config.num_position_embeddings, h}, QType::BF16,
                 kHost);
    out.layers.reserve(config.depth);
    for (std::uint32_t i = 0; i < config.depth; ++i) {
        const auto p = "vision/layers/" + std::to_string(i) + "/";
        VisionBlockWeights layer;
        layer.norm1 = {b.direct(p + "norm1_weight", {h}, QType::BF16, kHost),
                       b.direct(p + "norm1_bias", {h}, QType::BF16, kHost)};
        layer.norm2 = {b.direct(p + "norm2_weight", {h}, QType::BF16, kHost),
                       b.direct(p + "norm2_bias", {h}, QType::BF16, kHost)};
        layer.query       = b.parameter(p + "attention/query", {h, h}, {p + "attention_input"},
                                        std::nullopt, kHost);
        layer.key         = b.parameter(p + "attention/key", {h, h}, {p + "attention_input"},
                                        std::nullopt, kHost);
        layer.value       = b.parameter(p + "attention/value", {h, h}, {p + "attention_input"},
                                        std::nullopt, kHost);
        layer.query_bias  = b.direct(p + "attention/query_bias", {h}, QType::BF16, kHost);
        layer.key_bias    = b.direct(p + "attention/key_bias", {h}, QType::BF16, kHost);
        layer.value_bias  = b.direct(p + "attention/value_bias", {h}, QType::BF16, kHost);
        layer.output      = b.parameter(p + "attention/output", {h, h}, {p + "attention_output"},
                                        std::nullopt, kHost);
        layer.output_bias = b.direct(p + "attention/output_bias", {h}, QType::BF16, kHost);
        layer.fc1         = b.parameter(p + "mlp/fc1", {intermediate, h}, {p + "mlp_input"},
                                        std::nullopt, kHost);
        layer.fc1_bias    = b.direct(p + "mlp/fc1_bias", {intermediate}, QType::BF16, kHost);
        layer.fc2         = b.parameter(p + "mlp/fc2", {h, intermediate}, {p + "mlp_activation"},
                                        std::nullopt, kHost);
        layer.fc2_bias    = b.direct(p + "mlp/fc2_bias", {h}, QType::BF16, kHost);
        out.layers.push_back(layer);
    }
    const auto merger = config.merger_width();
    out.merger_norm   = {b.direct("vision/merger/norm_weight", {h}, QType::BF16, kHost),
                         b.direct("vision/merger/norm_bias", {h}, QType::BF16, kHost)};
    out.merger_fc1    = b.parameter("vision/merger/fc1", {merger, merger}, {"vision/merger/input"},
                                    std::nullopt, kHost);
    out.merger_fc1_bias =
        b.direct("vision/merger/fc1_bias", {merger}, QType::BF16, kHost);
    out.merger_fc2      = b.parameter("vision/merger/fc2", {target.hidden_size, merger},
                                      {"vision/merger/activation"}, std::nullopt, kHost);
    out.merger_fc2_bias = b.direct("vision/merger/fc2_bias", {target.hidden_size}, QType::BF16,
                                   kHost);
    return out;
}

} // namespace ninfer::models::text_arch::loading
