#include "models/common/text_arch/model.h"

#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <utility>

namespace ninfer::models::text_arch {

Model::Model(Config config, LoadOptions options, ModelWeights weights,
             std::vector<BoundWeight> bound, FrontendResources resources, InstanceInfo info,
             ExpertPriorityTable expert_priority, std::optional<artifact::ObjectHandle> dflash2_pack,
             artifact::MaterializedArtifact backing)
    : backing_(std::move(backing)), config_(std::move(config)), options_(options),
      weights_(std::move(weights)), bound_(std::move(bound)), resources_(std::move(resources)),
      info_(std::move(info)), dflash2_pack_(dflash2_pack),
      expert_priority_(std::move(expert_priority)) {
    if (weights_.vision) {
        std::vector<const WeightParent*> seen;
        std::uint64_t bytes = 0;
        for (const auto& weight : bound_) {
            if (weight.name.rfind("vision/", 0) != 0) { continue; }
            for (const auto& part : weight.view.parts) {
                if (!part.parent) { continue; }
                bool known = false;
                for (const auto* parent : seen) {
                    if (parent == part.parent) { known = true; break; }
                }
                if (known) { continue; }
                seen.push_back(part.parent);
                bytes += part.parent->geometry.bytes;
            }
        }
        std::fprintf(stderr,
                     "[vision] host-resident weights: %llu bytes (%.1f MiB) in %zu objects; "
                     "device upload deferred to first image request\n",
                     static_cast<unsigned long long>(bytes),
                     static_cast<double>(bytes) / (1024.0 * 1024.0), seen.size());
        std::fflush(stderr);
    }
}

Model::~Model() = default;

ops::WeightInput Model::input(WeightUseId id) const {
    const auto& parameter = weight(id.parameter);
    const auto& use       = parameter.uses.at(id.use_index);
    return {parameter.view, use.policy, use.activation_input_divisor};
}

void Model::ensure_vision_weights_device(DeviceContext& device) const {
    if (!weights_.vision) { return; }
    std::vector<artifact::ObjectHandle> handles;
    for (const auto& bound : bound_) {
        if (bound.name.rfind("vision/", 0) != 0) { continue; }
        for (const auto& part : bound.view.parts) {
            if (part.parent == nullptr) { continue; }
            if (part.parent->device.type() == DeviceType::CPU) {
                handles.push_back(artifact::ObjectHandle{part.parent->source_object});
            }
        }
    }
    if (handles.empty()) { return; }
    backing_.promote_host_objects_to_device(device, handles);
    // The Host parents stay alive (and keep their bytes for diagnostics), but every vision view
    // now names the promoted device parents. Text/draft/proposal views are never touched.
    for (auto& bound : bound_) {
        if (bound.name.rfind("vision/", 0) != 0) { continue; }
        for (auto& part : bound.view.parts) {
            if (part.parent == nullptr) { continue; }
            const artifact::ObjectHandle handle{part.parent->source_object};
            if (backing_.has_device(handle)) {
                part.parent = &backing_.device_parent(handle);
            }
        }
    }
}

ops::WeightInput Model::input(WeightId id) const {
    if (weight(id).uses.size() != 1) {
        throw std::invalid_argument("weight input requires an explicit mathematical use");
    }
    return input(WeightUseId{id, 0});
}

} // namespace ninfer::models::text_arch
