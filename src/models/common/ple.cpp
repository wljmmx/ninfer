#include "models/common/ple.h"

#include "artifact/formats.h"
#include "core/weight.h"

#include <cstdio>
#include <stdexcept>
#include <string>

namespace ninfer::models::ple {

PleShape& ple_shape() noexcept {
    static PleShape shape;
    return shape;
}

void set_ple_shape(std::size_t row_elements) {
    if (row_elements == 0 || row_elements % 16 != 0 || row_elements > kPleMaxRowElements) {
        throw std::invalid_argument("ple: a " + std::to_string(row_elements) +
                                    "-word row is not a whole number of 16-value groups");
    }
    PleShape shape;
    shape.row_elements = row_elements;
    shape.row_bytes = row_elements / 2 + row_elements / 16;   // 4-bit codes + 16-bit group scale
    // A row_split q4 row is padded to a whole number of 128 lanes before the code plane is cut into
    // 64-lane groups (core/weight_view.cpp), so its encoded size is the *padded* size: 32 code bytes
    // plus one binary16 scale per group. A 160-word row therefore stores 136 bytes, not 90.
    const std::size_t q4_lanes = (row_elements + 127) / 128 * 128;
    shape.q4_row_bytes = q4_lanes / 2 + (q4_lanes / 64) * 2;
    shape.embedding_elements = row_elements * kPleHeads;
    shape.width = shape.embedding_elements;
    shape.channels = shape.embedding_elements * kPleStreams;
    shape.projection_rows = shape.channels + shape.embedding_elements;
    ple_shape() = shape;
}

void require_supported_ple_table(const PleTableRequirement& requirement) {
    const bool supported =
        supported_ple_table(requirement.format, requirement.layout, requirement.width);
    if (supported) set_ple_shape(static_cast<std::size_t>(requirement.width));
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
        std::to_string(requirement.width) + "，每行 " + std::to_string(ple_shape().row_elements) +
        " 个特征）不受支持，可选：转码 / 加解码器（读取器服务 nf4_g16_e4m3fn / "
        "row_paged_g16_4k_v1，每行 90 B；ggml_iq4_nl / ggml_block_v1，每行 90 B；"
        "以及 q4_g64_fp16 / row_split_k128_v1，每行 "
        "128 B 码平面 + 8 B fp16 尺度平面）");
}

} // namespace ninfer::models::ple
