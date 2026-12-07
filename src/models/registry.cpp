#include "models/registry.h"
#include "models/load_rules.h"
#include "models/common/text_arch/config.h"
#include "models/qwen3_8_flash/config.h"
#include "models/qwen3_8_flash/family.h"
#include "models/qwen3_8_flash/load.h"
#include "models/qwen3_8_flash/load/text.h"
#include "models/qwen3_8_flash/text_config.h"

#include "artifact/reader.h"
#include "models/qwen4_35b/family.h"

#include <stdexcept>
#include <string>

namespace ninfer::models {
namespace {

[[nodiscard]] std::string geometry_text(const Qwen4Geometry& geometry) {
    return "hidden " + std::to_string(geometry.hidden_size) + ", " +
           std::to_string(geometry.num_hidden_layers) + " blocks, " +
           std::to_string(geometry.num_experts) + " experts top-" +
           std::to_string(geometry.num_experts_per_tok) + ", ple row " +
           std::to_string(geometry.ple_embed_dim) + ", hc rank " +
           std::to_string(geometry.hc_lowrank);
}

} // namespace

Architecture resolve_architecture(std::string_view architecture, std::string_view model_type) {
    if (architecture == "Qwen3_5ForCausalLM" && model_type == "qwen3_5_text") {
        return Architecture::Qwen3_5;
    }
    if (architecture == "Qwen3_5MoeForCausalLM" && model_type == "qwen3_5_moe_text") {
        return Architecture::Qwen3_5Moe;
    }
    // The generation-only and multimodal entry names share one text artifact.
    if ((architecture == "Qwen4ExpForCausalLM" ||
         architecture == "Qwen4ExpForConditionalGeneration") &&
        // The stored config-section name is the artifact schema (immutable data): it keeps the
        // published `qwen4_exp_text` even though the C++ family is now Qwen3_8Flash.
        model_type == "qwen4_exp_text") {
        // Which released model this artifact describes is decided from its geometry, not here.
        return Architecture::Qwen4Exp;
    }
    throw std::invalid_argument("unsupported architecture/config pair " +
                                std::string(architecture) + "/" + std::string(model_type));
}

Architecture resolve_qwen4_family(Architecture architecture, const Qwen4Geometry& geometry) {
    if (!qwen4_family(architecture)) { return architecture; }
    if (qwen3_8_flash::claims(geometry)) { return Architecture::Qwen4Exp; }
    if (qwen4_35b::claims(geometry)) { return Architecture::Qwen4_35B; }
    throw std::invalid_argument("qwen4exp geometry matches no released shape: " +
                                geometry_text(geometry));
}

std::string_view architecture_name(Architecture architecture) noexcept {
    switch (architecture) {
    case Architecture::Qwen3_5:
        return "Qwen3_5ForCausalLM";
    case Architecture::Qwen3_5Moe:
        return "Qwen3_5MoeForCausalLM";
    // Both released qwen4exp shapes persist this architecture name in their artifacts.
    case Architecture::Qwen4Exp:
    case Architecture::Qwen4_35B:
        return "Qwen4ExpForCausalLM";
    }
    return {};
}

Identity identity(Architecture architecture) noexcept {
    switch (architecture) {
    case Architecture::Qwen3_5:
    case Architecture::Qwen3_5Moe:
        return qwen3_5::identity(architecture);
    // The 35B-A3B is the same artifact schema, binding vocabulary and mathematics as Flash-Next;
    // only its geometry differs, and the geometry is what routes it to its own family row.
    case Architecture::Qwen4Exp:
    case Architecture::Qwen4_35B:
        return qwen3_8_flash::identity();
    }
    return {};
}

const TextBindingRules* text_binding_rules(Architecture architecture) noexcept {
    switch (architecture) {
    case Architecture::Qwen3_5:
    case Architecture::Qwen3_5Moe:
        return nullptr;
    case Architecture::Qwen4Exp:
    case Architecture::Qwen4_35B:
        return &qwen3_8_flash::loading::binding_rules();
    }
    return nullptr;
}

qwen3_5::TextConfig parse_qwen4_text_config(Architecture architecture, const artifact::Json& value,
                                            bool mtp) {
    return qwen3_8_flash::parse_text_config(architecture, value, mtp);
}

std::shared_ptr<const ple::TableSource>
open_qwen4_ple_table(const artifact::Reader& reader, artifact::Binder& binder,
                     std::span<const qwen3_5::loading::PendingWeight> pending,
                     const qwen3_5::TextWeights& weights, const qwen3_5::TextConfig& config) {
    return qwen3_8_flash::loading::open_ple_table(reader, binder, pending, weights, config);
}

std::int32_t qwen4_ple_eos_token(const artifact::Directory& directory) {
    return qwen3_8_flash::loading::ple_eos_token(directory);
}

} // namespace ninfer::models
