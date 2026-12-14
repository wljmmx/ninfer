#pragma once

#include "models/common/text_arch/model.h"

#include <filesystem>
#include <memory>
#include <span>

namespace ninfer::artifact {
class Reader;
struct ParameterReference;
} // namespace ninfer::artifact

namespace ninfer::models::ple {
class TableSource;
} // namespace ninfer::models::ple

namespace ninfer::models::text_arch {

// Cold load plan borrows its Reader until materialization. Its selected Host bytes and parsed
// resources already have owners; no Program or device allocation is needed for plan_load.
class LoadPlan {
public:
    ~LoadPlan();
    LoadPlan(LoadPlan&&) noexcept;
    LoadPlan& operator=(LoadPlan&&) noexcept;
    LoadPlan(const LoadPlan&)            = delete;
    LoadPlan& operator=(const LoadPlan&) = delete;

    [[nodiscard]] const Config& config() const;
    [[nodiscard]] const ModelWeights& weights() const;
    [[nodiscard]] const FrontendResources& resources() const;
    [[nodiscard]] const artifact::MaterializationPlan& materialization() const;
    [[nodiscard]] const artifact::ParameterReference& parameter(WeightId id) const;
    [[nodiscard]] std::span<const WeightUse> uses(WeightId id) const;
    // port (sm_89): the plan binds the routed experts as one object per expert, so the FFN's
    // resident form has no bank parent to read and the run needs a pool. False for a banked
    // artifact, whose experts can be read resident.
    [[nodiscard]] bool experts_per_object() const;
    // The PLE n-gram table's disk source, built while the artifact was open; null when the config
    // declares no PLE. It owns its read handles, so it stays valid after the Reader is gone, and
    // the caller hands it to the Parameters the text context runs from.
    [[nodiscard]] const std::shared_ptr<const ple::TableSource>& ple_table() const;
    // The token id the n-gram hash substitutes for missing history (-1 when undeclared).
    [[nodiscard]] std::int32_t ple_eos() const;
    // The dflash2 component's raw DF2P pack object when the artifact carries one (pack-native
    // DFlash2); empty for a parameter-based dflash2 component.
    [[nodiscard]] const std::optional<artifact::ObjectHandle>& dflash2_pack() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    explicit LoadPlan(std::unique_ptr<Impl> impl);
    friend LoadPlan plan_load(const artifact::Reader&, LoadOptions);
    friend std::unique_ptr<Model> materialize_model(LoadPlan&&, DeviceContext&,
                                                    const StartupObserver*);
};

[[nodiscard]] LoadPlan plan_load(const artifact::Reader& reader, LoadOptions options = {});
[[nodiscard]] std::unique_ptr<Model> materialize_model(LoadPlan&& plan, DeviceContext& device,
                                                       const StartupObserver* observer = nullptr);
[[nodiscard]] std::unique_ptr<Model> load_model(const std::filesystem::path& path,
                                                LoadOptions options, DeviceContext& device,
                                                const StartupObserver* observer = nullptr);

} // namespace ninfer::models::text_arch
