#pragma once

#include <cstdint>
#include <string_view>

namespace ninfer::models::text_arch {
struct TextConfig;
} // namespace ninfer::models::text_arch

namespace ninfer::models {

// The released qwen4exp artifacts share one GGUF architecture string (`Qwen4ExpForCausalLM`) but
// describe different models. The family is therefore decided by the geometry the artifact stores,
// never by the file name: this record is filled from the parsed text config and compared against
// the registry table below (models/qwen3_8_flash = Qwen3.8-Flash-Next, models/qwen4_35b =
// Qwen4-35B-A3B). A future dense 27B joins the same table when its checkpoint exists.
struct Qwen4Geometry {
    std::uint32_t hidden_size         = 0;
    std::uint32_t num_hidden_layers   = 0;
    std::uint32_t num_experts         = 0;
    std::uint32_t num_experts_per_tok = 0;
    std::uint32_t ple_embed_dim       = 0;
    std::uint32_t hc_lowrank          = 0;
};

enum class Architecture { Qwen3_5, Qwen3_5Moe, Qwen4Exp, Qwen4_35B };

// Every qwen4exp artifact is read by the same schema, parser and binding rules; only the family that
// owns the row differs. Code that reads such an artifact tests this instead of one enumerated row.
[[nodiscard]] constexpr bool qwen4_family(Architecture architecture) noexcept {
    return architecture == Architecture::Qwen4Exp || architecture == Architecture::Qwen4_35B;
}

[[nodiscard]] Architecture resolve_architecture(std::string_view architecture,
                                                std::string_view model_type);
// Narrows a qwen4exp row by the geometry the artifact declares. Other families pass through. Throws
// when a qwen4exp artifact matches no released shape, naming the geometry it declared.
[[nodiscard]] Architecture resolve_qwen4_family(Architecture architecture,
                                                const Qwen4Geometry& geometry);

[[nodiscard]] std::string_view architecture_name(Architecture architecture) noexcept;

// What a model family states about itself. Parsing and loading read this record instead of asking
// which architecture is running, so the identity of a family appears in one place: the registry
// table in models/registry.cpp, whose Qwen4Exp row `models/qwen3_8_flash` owns and whose
// `models/qwen4_35b` row states the 35B-A3B shape.
struct Identity {
    // The architecture the MTP companion must declare: the target's own name with the `ForCausalLM`
    // suffix replaced by `MTP`.
    std::string_view mtp_architecture;
    // A routed-expert FFN instead of a dense one.
    bool moe = false;
    // The artifact packs every routed expert of a bank into one binding per matrix (gate, up, down),
    // so a per-expert parameter is a row block of that bank.
    bool banked_experts = false;
    // The artifact names the activation each projection consumes (`attention_input`, `moe_input`)
    // rather than the engine's logical name.
    bool aliased_activations = false;
    // The residual is `hc_count` streams, mixed through a rank-`hc_lowrank` pair.
    bool four_stream_residual = false;
    // The GDN output-gate activation the family's artifacts declare; empty leaves it to the artifact.
    std::string_view output_gate;
    // The family's own structural requirements, run after the generic text parse. One explicit
    // entry per family; there is no discovery and no per-checkpoint registration.
    void (*complete)(text_arch::TextConfig&) = nullptr;
};

[[nodiscard]] Identity identity(Architecture architecture) noexcept;

} // namespace ninfer::models
