#include "models/common/text_arch/load/bindings.h"
#include "models/common/text_arch/frontend/resources.h"

namespace ninfer::models::text_arch::loading {
namespace {

// The Qwen4-35B-A3B companion carries the tower as an mmproj and its clip_metadata, not the
// processor JSON files the Qwen3.5 delivery ships. The compiled pixel pipeline is fixed anyway
// (16/2/2 patch geometry, bicubic, [0.5]^3 normalization, 1/255 rescale), so the missing files are
// synthesized from that same contract instead of refusing a valid artifact. A delivery that does
// carry the files still wins: these are only the fallback.
constexpr std::string_view kDefaultImagePreprocessor = R"({
  "do_resize": true, "do_rescale": true, "do_normalize": true, "do_convert_rgb": true,
  "resample": 3, "patch_size": 16, "temporal_patch_size": 2, "merge_size": 2,
  "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
  "rescale_factor": 0.00392156862745098,
  "size": {"shortest_edge": 65536, "longest_edge": 16777216}
})";
constexpr std::string_view kDefaultVideoPreprocessor = R"({
  "do_resize": true, "do_rescale": true, "do_normalize": true, "do_convert_rgb": true,
  "resample": 3, "patch_size": 16, "temporal_patch_size": 2, "merge_size": 2,
  "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
  "rescale_factor": 0.00392156862745098, "fps": 2.0, "min_frames": 4, "max_frames": 768,
  "size": {"shortest_edge": 65536, "longest_edge": 16777216}
})";

}  // namespace

FrontendResources bind_resources(artifact::Binder& binder, const Config& config) {
    const auto resource = [&](std::string_view component, std::string_view role) {
        const auto bytes = binder.host_object(binder.resource(component, role));
        return std::string_view(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    };
    FrontendResources out;
    out.tokenizer_json         = resource("text", "tokenizer.json");
    out.tokenizer_config_json  = resource("text", "tokenizer_config.json");
    out.chat_template_jinja    = resource("text", "chat_template.jinja");
    out.generation_config_json = resource("text", "generation_config.json");
    if (config.vision) {
        const auto& vision = binder.reader().directory().component("vision");
        const auto present = [&](std::string_view role) {
            return vision.resources.find(std::string(role)) != vision.resources.end();
        };
        out.preprocessor_config_json = present("preprocessor_config.json")
                                           ? resource("vision", "preprocessor_config.json")
                                           : kDefaultImagePreprocessor;
        out.video_preprocessor_config_json =
            present("video_preprocessor_config.json")
                ? resource("vision", "video_preprocessor_config.json")
                : kDefaultVideoPreprocessor;
    }
    parse_resources(out, config);
    return out;
}

} // namespace ninfer::models::text_arch::loading