#include "models/common/text_arch/load.h"
#include "artifact/reader.h"
#include "models/common/text_arch/load/ple.h"
#include "models/common/text_arch/expert_priority_source.h"
#include "models/common/text_arch/load/bindings.h"
#include "core/q8_0_transcode.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <utility>

namespace ninfer::models::text_arch {

struct LoadPlan::Impl {
    Config config;
    LoadOptions options;
    ModelWeights weights;
    std::vector<loading::PendingWeight> pending;
    artifact::MaterializationPlan materialization;
    FrontendResources resources;
    InstanceInfo info;
    std::shared_ptr<const ple::TableSource> ple_table;
    std::int32_t ple_eos         = -1;
    bool experts_per_object      = false;
    ExpertPriorityTable expert_priority;
    std::optional<artifact::ObjectHandle> dflash2_pack;
    std::vector<artifact::ObjectHandle> mtp_q8_resident_objects;
};

namespace {

std::vector<artifact::ObjectHandle> mtp_q8_expert_objects(
    const std::vector<loading::PendingWeight>& pending, const artifact::Reader& reader,
    artifact::Residency expected_residency) {
    std::vector<artifact::ObjectHandle> handles;
    for (const auto& item : pending) {
        if (item.reference.name.rfind("mtp/", 0) != 0 ||
            item.reference.name.find("/moe/experts/") == std::string::npos) {
            continue;
        }
        if (item.reference.residency != expected_residency) {
            throw artifact::ArtifactError(
                "NINFER_MTP_RESIDENT_EXPERTS: MTP expert binding has unexpected residency");
        }
        for (const auto& part : item.reference.binding.parts) {
            if (!is_q8_0_bank(reader.geometry(part.object))) {
                throw artifact::ArtifactError(
                    "NINFER_MTP_RESIDENT_EXPERTS requires MTP expert banks stored as rank-two "
                    "GGML Q8_0");
            }
            if (std::find(handles.begin(), handles.end(), part.object) == handles.end()) {
                handles.push_back(part.object);
            }
        }
    }
    std::sort(handles.begin(), handles.end(),
              [](artifact::ObjectHandle a, artifact::ObjectHandle b) { return a.index < b.index; });
    return handles;
}

std::uint64_t mtp_q8_promotion_bytes(std::span<const artifact::ObjectHandle> handles,
                                     const artifact::Reader& reader,
                                     std::uint64_t existing_capacity) {
    // Materialize allocates all ordinary device objects first. Its arena cursor is therefore the
    // existing capacity; reserve from that offset so alignment padding before the first promoted
    // bank is included in the added capacity.
    std::uint64_t total = existing_capacity;
    for (const auto handle : handles) {
        const auto target = q8_g32_geometry_from_q8_0(reader.geometry(handle));
        const auto alignment = std::max<std::uint64_t>(1, target.alignment);
        total = (total + alignment - 1) / alignment * alignment;
        total += target.bytes;
    }
    return total - existing_capacity;
}

} // namespace

LoadPlan::LoadPlan(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

LoadPlan::~LoadPlan()                              = default;
LoadPlan::LoadPlan(LoadPlan&&) noexcept            = default;
LoadPlan& LoadPlan::operator=(LoadPlan&&) noexcept = default;

const Config& LoadPlan::config() const { return impl_->config; }

const ModelWeights& LoadPlan::weights() const { return impl_->weights; }

const FrontendResources& LoadPlan::resources() const { return impl_->resources; }

const artifact::MaterializationPlan& LoadPlan::materialization() const {
    return impl_->materialization;
}

const artifact::ParameterReference& LoadPlan::parameter(WeightId id) const {
    return impl_->pending.at(id.index).reference;
}

std::span<const WeightUse> LoadPlan::uses(WeightId id) const {
    return impl_->pending.at(id.index).uses;
}

bool LoadPlan::experts_per_object() const { return impl_->experts_per_object; }

const std::shared_ptr<const ple::TableSource>& LoadPlan::ple_table() const {
    return impl_->ple_table;
}

std::int32_t LoadPlan::ple_eos() const { return impl_->ple_eos; }

const std::optional<artifact::ObjectHandle>& LoadPlan::dflash2_pack() const {
    return impl_->dflash2_pack;
}

LoadPlan plan_load(const artifact::Reader& reader, LoadOptions options) {
    auto out     = std::make_unique<LoadPlan::Impl>();
    out->options = options;
    out->config  = parse_config(reader.directory(), options);

    // A window past the trained one uses the artifact's own YaRN table. The served window is a
    // deployment choice, so --max-context selects the scaling; NINFER_ROPE_SCALING still overrides
    // for A/B. Refusing here names the factor the request would need instead of failing later with
    // "max_context exceeds the configured position capacity".
    if (auto& rope = out->config.text.rope_parameters; rope && !rope->yarn && rope->yarn_declared &&
                                                         options.requested_context != 0 &&
                                                         std::getenv("NINFER_ROPE_SCALING") == nullptr) {
        const auto original = rope->yarn_declared_original_max_position_embeddings;
        if (original != 0 && options.requested_context > original) {
            const std::uint64_t needed = (options.requested_context + original - 1) / original;
            if (static_cast<double>(rope->yarn_declared_factor) + 1e-6 <
                static_cast<double>(needed)) {
                throw artifact::ArtifactError(
                    "requested context " + std::to_string(options.requested_context) +
                    " needs YaRN factor >= " + std::to_string(needed) +
                    ", the artifact declares factor " +
                    std::to_string(static_cast<double>(rope->yarn_declared_factor)));
            }
            enable_yarn(*rope);
        }
    }
    // The rotary window this run will actually use. The artifact states what it was trained with
    // and may carry a YaRN table; NINFER_ROPE_SCALING picks between them (native is the trained
    // theta table and the trained capacity, yarn applies the table and multiplies the capacity by
    // its factor). Printed so a run is never ambiguous about which window it ran.
    if (const auto& rope = out->config.text.rope_parameters) {
        const auto capacity = rope->scaled_position_capacity(out->config.text.max_position_embeddings);
        std::fprintf(stderr,
                     "[rope] scaling=%s type=%s factor=%g original_max=%u capacity=%llu "
                     "declared=%s declared_factor=%g declared_original_max=%u\n",
                     rope->yarn ? "yarn" : "native", rope->applied_rope_type(),
                     static_cast<double>(rope->yarn ? rope->yarn_factor : 1.0f),
                     rope->yarn ? rope->yarn_original_max_position_embeddings
                                : out->config.text.max_position_embeddings,
                     static_cast<unsigned long long>(capacity), rope->declared_rope_type.c_str(),
                     static_cast<double>(rope->yarn_declared_factor),
                     rope->yarn_declared_original_max_position_embeddings);
        std::fflush(stderr);
    }
    // The PLE-off arm. The n-gram embedding is a config feature, so the only honest way to measure
    // "the model without it" is to drop the layers the config names - then nothing binds, no table
    // is opened, no block carries a PLE parameter, and the text path is the one that shipped before
    // PLE existed. Set NINFER_PLE_OFF=1 to select that arm; it is not a tuning knob.
    const bool ple_off = [] {
        const char* value = std::getenv("NINFER_PLE_OFF");
        return value != nullptr && *value != '\0' && std::strtol(value, nullptr, 10) != 0;
    }();
    if (ple_off && out->config.text.ple) {
        std::fprintf(stderr, "[ple] NINFER_PLE_OFF: running without the n-gram layers\n");
        out->config.text.ple.reset();
    }
    // V10-14 (upstream c996baa8): the cold-start expert prior. Resolved here because this is the one
    // place that holds both the artifact's metadata (already parsed) and the geometry every row has to
    // describe; the parameter mapping then hands each layer its row to the stream, which reads it only
    // while the observed heat is tied. An artifact with no calibration and no override resolves to an
    // empty table, and the stream keeps the id order - there is no compiled-in table to fall back to.
    if (const auto* moe = std::get_if<MoeConfig>(&out->config.text.ffn)) {
        auto override_file = out->options.expert_priority_file;
        if (override_file.empty()) { override_file = expert_priority_override_path(); }
        auto prior = resolve_expert_priority(reader.directory(), reader.path(), override_file,
                                             out->config.text.num_hidden_layers, moe->num_experts);
        if (prior.source != ExpertPrioritySource::None) {
            std::fprintf(stderr,
                         "[priority] cold-start expert prior: source=%s rows=%zu experts=%u origin=%s\n",
                         prior.source == ExpertPrioritySource::Override ? "override" : "artifact",
                         prior.table.layers(), static_cast<unsigned>(moe->num_experts),
                         prior.origin.c_str());
            std::fflush(stderr);
        }
        out->expert_priority = std::move(prior.table);
    }
    artifact::Binder binder(reader);
    out->resources = loading::bind_resources(binder, out->config);
    loading::Bindings bindings(binder);
    bindings.stream_experts = options.stream_experts;
    bindings.expert_host_copy = options.expert_host_copy;
    // DFlash2 has two artifact encodings: the parameter-based component the Flash-Next drafter reads
    // (`dflash2/...` tensors), and the upstream DF2P v1 pack embedded as the component's `pack`
    // resource. The pack route binds no draft weights at all: the pack-native drafter in ops/dflash2
    // owns them, and the resource's host bytes are kept for it. Resolve which one before any binding,
    // because the pack route also owns its head's final-hidden use.
    if (out->config.draft && out->config.draft->dflash2) {
        const std::string component(options.speculative_component());
        const auto& companion = reader.directory().component(component);
        const auto pack       = companion.resources.find("pack");
        if (pack != companion.resources.end()) {
            out->config.draft->pack_native = true;
            out->dflash2_pack              = binder.resource(component, "pack");
            std::fprintf(stderr,
                         "[dflash2] %s: DF2P pack artifact, the pack-native drafter runs it\n",
                         component.c_str());
            std::fflush(stderr);
        }
    }
    const bool masked_draft_head_use = !(out->config.draft && out->config.draft->pack_native);
    const auto& text  = out->config.text;
    out->weights.text = loading::bind_text(bindings, text, options, masked_draft_head_use);
    if (out->config.vision) {
        out->weights.vision = loading::bind_vision(bindings, *out->config.vision, text);
    }
    if (out->config.mtp) {
        out->weights.mtp = loading::bind_mtp(bindings, text, out->weights.text);
    }
    if (out->config.draft && !out->config.draft->pack_native) {
        out->weights.draft =
            loading::bind_draft(bindings, *out->config.draft, text, out->weights.text,
                                std::string(options.speculative_component()));
    }
    if (options.proposal_enabled()) {
        const auto& proposal = reader.directory().component("text").proposal;
        if (!proposal) {
            throw artifact::ArtifactError(
                "selected proposal head (--proposal-head optimized / legacy --lm-head-draft) is "
                "absent from this artifact: it carries no text.proposal component; use "
                "--proposal-head full (or drop --lm-head-draft) to reuse the full output head");
        }
        out->weights.proposal = loading::bind_proposal(bindings, *proposal, text, options,
                                                       out->resources.public_token_count);
        if (out->config.draft && out->config.draft->dflash2) {
            const auto domain =
                proposal->indexed ? proposal->rows : out->resources.public_token_count;
            if (out->config.draft->dflash2->selector_top_k > domain) {
                throw artifact::ArtifactError(
                    "proposal domain is smaller than DFlash2 selector_top_k");
            }
        }
        if (out->weights.mtp) { out->weights.mtp->output_head = out->weights.proposal->head; }
        if (out->weights.draft) { out->weights.draft->output_head = out->weights.proposal->head; }
    }
    out->weights.text.output_head_use =
        bindings.use(out->weights.text.output_head, "text/final_hidden");
    if (out->weights.mtp) {
        out->weights.mtp->output_head_use =
            bindings.use(out->weights.mtp->output_head, "mtp/final_hidden");
    }
    if (out->weights.draft) {
        out->weights.draft->output_head_use =
            bindings.use(out->weights.draft->output_head,
                         std::string(options.speculative_component()) + "/final_hidden");
    }
    out->experts_per_object = bindings.experts_per_object;
    out->pending         = std::move(bindings.weights);
    // The PLE table is opened here, while the artifact's object tables are still reachable. The
    // source owns its own read handles, so the plan - not the caller - decides its lifetime.
    if (text.ple) {
        out->ple_table = text_arch::loading::open_ple_table(
            reader, binder, out->pending, out->weights.text, text);
        out->ple_eos   = text_arch::loading::ple_eos_token(reader.directory());
    }
    out->materialization = std::move(binder).finish();
    const auto resident_mode = loading::mtp_resident_expert_mode();
    if (out->config.mtp && resident_mode != loading::MtpResidentExpertMode::Off) {
        const bool transcode = resident_mode == loading::MtpResidentExpertMode::Q8G32;
        const auto mtp_q8_handles = mtp_q8_expert_objects(
            out->pending, *out->materialization.source,
            transcode ? artifact::Residency::Host : artifact::Residency::Device);
        if (mtp_q8_handles.empty()) {
            throw artifact::ArtifactError(
                "NINFER_MTP_RESIDENT_EXPERTS requires GGML Q8_0 routed expert banks");
        }
        if (transcode) {
            out->mtp_q8_resident_objects = mtp_q8_handles;
            const auto extra = mtp_q8_promotion_bytes(
                mtp_q8_handles, *out->materialization.source,
                out->materialization.device_capacity_bytes);
            out->materialization.device_capacity_bytes += extra;
            std::fprintf(stderr,
                         "[mtp] NINFER_MTP_RESIDENT_EXPERTS: reserved %llu bytes (%.1f MiB) to "
                         "transcode %zu Q8_0 bank(s) into resident q8_g32\n",
                         static_cast<unsigned long long>(extra),
                         static_cast<double>(extra) / (1024.0 * 1024.0), mtp_q8_handles.size());
        } else {
            std::uint64_t raw_bytes = 0;
            for (const auto handle : mtp_q8_handles) {
                raw_bytes += out->materialization.source->geometry(handle).bytes;
            }
            std::fprintf(stderr,
                         "[mtp] NINFER_MTP_RESIDENT_EXPERTS=2: raw GGML_Q8_0 device-resident for "
                         "%zu bank(s), %llu bytes (%.1f MiB); no Host copy, transcode or promote\n",
                         mtp_q8_handles.size(), static_cast<unsigned long long>(raw_bytes),
                         static_cast<double>(raw_bytes) / (1024.0 * 1024.0));
        }
        std::fflush(stderr);
    }
    out->info.name       = reader.directory().metadata.value(
        "name", std::string(architecture_name(text.architecture)));
    out->info.metadata_json   = reader.directory().metadata.dump();
    out->info.provenance_json = reader.directory().provenance.dump();
    out->info.artifact_id     = reader.artifact_id();
    return LoadPlan(std::move(out));
}

std::unique_ptr<Model> materialize_model(LoadPlan&& plan, DeviceContext& device,
                                         const StartupObserver* observer) {
    if (!plan.impl_) { throw artifact::ArtifactError("load plan was already consumed"); }
    auto data    = std::move(plan.impl_);
    const auto& mtp_q8_handles = data->mtp_q8_resident_objects;
    auto backing = artifact::materialize(*data->materialization.source,
                                         std::move(data->materialization), device, observer);
    if (!mtp_q8_handles.empty()) {
        backing.promote_q8_0_host_objects_to_device(device, mtp_q8_handles);
        for (auto& item : data->pending) {
            if (item.reference.name.rfind("mtp/", 0) != 0 ||
                item.reference.residency != artifact::Residency::Host) {
                continue;
            }
            const bool promoted =
                std::any_of(item.reference.binding.parts.begin(),
                            item.reference.binding.parts.end(),
                            [&](const artifact::Part& part) {
                                return std::find(mtp_q8_handles.begin(), mtp_q8_handles.end(),
                                                 part.object) != mtp_q8_handles.end();
                            });
            if (promoted) { item.reference.residency = artifact::Residency::Device; }
        }
    }
    auto bound   = loading::resolve_weights(std::move(data->pending), backing);
    auto model = std::unique_ptr<Model>(new Model(
        std::move(data->config), data->options, std::move(data->weights), std::move(bound),
        std::move(data->resources), std::move(data->info), std::move(data->expert_priority),
        std::move(data->dflash2_pack), std::move(backing)));
    return model;
}

std::unique_ptr<Model> load_model(const std::filesystem::path& path, LoadOptions options,
                                  DeviceContext& device, const StartupObserver* observer) {
    artifact::Reader reader(path);
    return materialize_model(plan_load(reader, options), device, observer);
}

} // namespace ninfer::models::text_arch
