#include "models/common/ple.h"
#include "models/common/ple_scratch.h"

#include "models/common/text_arch/execution/parameters.h"
#include "models/common/text_arch/execution/ple_layer.h"
#include "models/common/text_arch/ple/prepare.h"
#include "ninfer/types.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <utility>
#include <vector>

// The one file that knows which family implements `ple::Stage`. The text engine calls
// `ple::make_stage`; everything family-specific about building one lives below. Keeping the bridge
// here, rather than in the engine or in the family, is what lets `models/qwen3_5` name no
// `qwen3_8_flash` type while the implementation still sits with the family that owns it.
namespace ninfer::models::ple {
namespace {

std::vector<std::optional<PleLayerWeights>>
ple_layers(const text_arch::execution::Parameters& parameters) {
    std::vector<std::optional<PleLayerWeights>> layers;
    layers.reserve(parameters.text.layers.size());
    for (const auto& block : parameters.text.layers) {
        if (!block.ple) {
            layers.push_back(std::nullopt);
            continue;
        }
        PleLayerWeights weights;
        weights.projection  = block.ple->projection.weight;
        weights.policy      = block.ple->projection.policy;
        weights.norm_key    = block.ple->norm_key;
        weights.norm_query  = block.ple->norm_query;
        weights.norm_conv   = block.ple->norm_conv;
        weights.convolution = block.ple->convolution;
        weights.rms_epsilon = parameters.model.config().text.rms_norm_eps;
        layers.push_back(std::move(weights));
    }
    return layers;
}

} // namespace

std::unique_ptr<Stage> make_stage(const text_arch::execution::Parameters& parameters,
                                  const DeviceContext& context, std::uint32_t prefill_chunk) {
    if (!parameters.model.config().text.ple) { return nullptr; }
    // A config that declares PLE layers gets a stage or an error: running the blocks without their
    // n-gram embeddings would be a different model.
    if (!parameters.text.ple_table) {
        throw std::invalid_argument(
            "text: the config declares ple_layer_ids but no table source was provided; PLE needs "
            "a table reader, which only the load path can build from a Reader");
    }
    if (parameters.text.ple_eos < 0) {
        throw std::invalid_argument(
            "text: PLE requires the request's EOS id for the n-gram hash; the Program owns it");
    }
    text_arch::PlePrepareOptions options;
    // One window per pass, four so a step's reads overlap the next step's commit. The staging now
    // holds `prefill_chunk` prepared positions: one wide prefill row, or a batch rectangle of at
    // most that many columns, and the stage refuses a window wider than that.
    options.max_positions = prefill_chunk;
    options.windows       = 4;
    const auto built_at   = std::chrono::steady_clock::now();
    auto stage            = std::make_unique<text_arch::PleTextStage>(
        *parameters.text.ple_table, parameters.text.ple_eos, context, ple_layers(parameters),
        prefill_chunk, static_cast<std::uint32_t>(kMaximumConcurrency),
        static_cast<std::uint32_t>(kMaximumConcurrency), options);
    if (std::getenv("NINFER_PLE_TIMING") != nullptr) {
        const auto ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - built_at)
                            .count();
        std::fprintf(stderr, "[ple-t] stage built in %.1f ms (io_depth=%u, %zu bytes device)\n", ms,
                     options.io_depth, stage->device_bytes());
        std::fflush(stderr);
    }
    return stage;
}

void prepare_step(Stage& stage, std::uint32_t tokens, std::uint32_t batch) {
    auto* const concrete = dynamic_cast<text_arch::PleTextStage*>(&stage);
    if (concrete == nullptr) {
        throw std::logic_error("ple stage does not support step scratch preparation");
    }
    concrete->prepare_step(tokens, batch);
}

} // namespace ninfer::models::ple
