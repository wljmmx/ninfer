#include "models/common/text_arch/load/bindings.h"

#include "models/load_rules.h"

#include <cstdio>
#include <cstdlib>
#include <string>

namespace ninfer::models::text_arch::loading {
namespace {

// The width a norm covers. A streamed residual normalizes every stream group at once, so its norms
// are `count * hidden` wide; the single-stream form is the hidden width.
std::uint64_t norm_width(const TextConfig& config) {
    return config.hc ? config.hc->stream_width(config.hidden_size)
                     : std::uint64_t(config.hidden_size);
}

struct BindingResidencyGuard {
    Bindings& bindings;
    bool stream_experts;
    bool expert_host_copy;

    ~BindingResidencyGuard() {
        bindings.stream_experts = stream_experts;
        bindings.expert_host_copy = expert_host_copy;
    }
};

} // namespace

MtpResidentExpertMode mtp_resident_expert_mode() noexcept {
    const char* value = std::getenv("NINFER_MTP_RESIDENT_EXPERTS");
    return value != nullptr ? parse_mtp_resident_expert_mode(value)
                            : MtpResidentExpertMode::Off;
}

MtpWeights bind_mtp(Bindings& b, const TextConfig& config, const TextWeights& target) {
    const auto h = config.hidden_size;
    MtpWeights out;
    // Task-72 experimental modes. Only MTP's routed experts are re-declared; non-expert draft
    // tensors keep normal residency. Mode 1 retains Host bytes for the q8_g32 transcode/promote
    // path. Mode 2 binds the expert block Device directly, so the original Q8_0 bytes and the
    // original GGML arithmetic are preserved. Default is the original streamed/shared-pool bind.
    BindingResidencyGuard residency{b, b.stream_experts, b.expert_host_copy};
    const auto resident_mode = mtp_resident_expert_mode();
    if (resident_mode == MtpResidentExpertMode::Q8G32) {
        b.stream_experts = true;
        b.expert_host_copy = true;
    } else if (resident_mode == MtpResidentExpertMode::RawGgmlQ8) {
        b.stream_experts = false;
        b.expert_host_copy = false;
    }
    // The artifact states which stem it carries: the split pair keeps `fc_embedding` and `fc_hidden`
    // apart (the fused [h,2h] geometry has no registered kernel route at h=2560), while the
    // single-matrix form ships one projection.
    if (b.artifact_has("mtp/fc_embedding") && b.artifact_has("mtp/fc_hidden")) {
        out.fc_embedding = b.parameter("mtp/fc_embedding", {h, h}, {"mtp/normalized_embedding"});
        out.fc_hidden    = b.parameter("mtp/fc_hidden", {h, h}, {"mtp/normalized_hidden"});
    } else {
        out.input_projection =
            b.parameter("mtp/input_projection", {h, 2ULL * h}, {"mtp/stem_input"});
    }
    out.embedding_norm   = b.direct("mtp/embedding_norm", {h});
    out.hidden_norm      = b.direct("mtp/hidden_norm", {norm_width(config)});
    if (config.hc) {
        // The draft head's norm lives inside its final correction: the family's own spelling.
        const auto* rules = ::ninfer::models::text_binding_rules(config.architecture);
        if (rules == nullptr || rules->mtp_norm == nullptr ||
            rules->mtp_final_correction == nullptr) {
            throw artifact::ArtifactError(
                "the family's rules do not bind the draft head's final correction");
        }
        rules->mtp_norm(b, config, out);
        // The draft layer is an indexed (QSA) block in the source artifact. The engine binds its
        // four indexer matrices and the output-gate alias so the artifact is read faithfully, but
        // the draft mixer runs DENSE full attention: QSA block selection is not wired on this
        // layer, which is a declared capability downgrade (docs/weight-conversion.md), not a
        // silent one.
        const bool indexed = config.indexer.has_value();
        out.layer          = bind_block(b, config, "mtp/layers/0/",
                                        indexed ? MixerKind::IndexedAttention
                                                : MixerKind::FullAttention);
        rules->mtp_final_correction(b, config, out);
    } else {
        out.final_norm = b.direct("mtp/final_norm", {h});
        out.layer      = bind_block(b, config, "mtp/layers/0/", MixerKind::FullAttention);
    }
    out.token_embedding = target.token_embedding;
    out.output_head     = target.output_head;
    // Model-version rule (2026-12-14): the Qwen4-35B artifact carries the MTP sidecar's RAW norm
    // weights - upstream's MTP runtime applies them as scale*x*gamma with no unit offset - while
    // the Qwen3.8-era artifacts were converted with the engine's folded gain-1 convention and need
    // the +1 the norm ops add. The artifact model name names the version; a future converter can
    // also write an explicit marker into the mtp component config.
    const auto& metadata = b.binder.reader().directory().metadata;
    const std::string model_name =
        metadata.contains("name") && metadata.at("name").is_string()
            ? metadata.at("name").get<std::string>()
            : std::string{};
    out.norm_unit_offset = model_name.rfind("Qwen4-35B", 0) != 0;
    std::fprintf(stderr, "[mtp] norm offset: %s (raw sidecar values) for %s\n",
                 out.norm_unit_offset ? "unit" : "none",
                 model_name.empty() ? "<unnamed artifact>" : model_name.c_str());
    std::fflush(stderr);
    return out;
}

} // namespace ninfer::models::text_arch::loading
