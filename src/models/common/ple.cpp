#include "models/common/ple.h"

#include "artifact/formats.h"
#include "core/weight.h"

#include <cstdio>
#include <stdexcept>
#include <string>

namespace ninfer::models::ple {

void require_supported_ple_table(const PleTableRequirement& requirement) {
    const bool supported =
        supported_ple_table(requirement.format, requirement.layout, requirement.width);
    // format_name/layout_name return string_view, and `%s` reads a char*: passing the view itself
    // is undefined behaviour and printed mojibake, so the views are materialised first.
    const std::string format = std::string(artifact::format_name(requirement.format));
    const std::string layout = std::string(artifact::layout_name(requirement.layout));
    std::fprintf(stderr, "[ple] table %s: encoding %s/%s, %llu rows x %llu, %s\n",
                 requirement.parameter.c_str(), format.c_str(), layout.c_str(),
                 static_cast<unsigned long long>(requirement.rows),
                 static_cast<unsigned long long>(requirement.width),
                 supported ? "supported" : "unsupported");
    std::fflush(stderr);
    if (supported) return;
    throw std::invalid_argument(
        requirement.parameter + ": 表编码 " + std::string(artifact::format_name(requirement.format)) +
        "/" + std::string(artifact::layout_name(requirement.layout)) + "（" +
        std::to_string(requirement.rows) + " 行 × " +
        std::to_string(requirement.width) + "，每行 " + std::to_string(kPleRowElements) +
        " 个特征）不受支持，可选：转码 / 加解码器（读取器服务 nf4_g16_e4m3fn / "
        "row_paged_g16_4k_v1，每行 90 B；ggml_iq4_nl / ggml_block_v1，每行 90 B；"
        "以及 q4_g64_fp16 / row_split_k128_v1，每行 "
        "128 B 码平面 + 8 B fp16 尺度平面）");
}

} // namespace ninfer::models::ple
