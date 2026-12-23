#include "core/q8_0_transcode.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace ninfer {

bool is_q8_0_bank(const WeightGeometry& source) noexcept {
    return source.format == QType::GGML_Q8_0 && source.layout == QuantLayout::GgmlBlock &&
           source.shape.size() == 2;
}

WeightGeometry q8_g32_geometry_from_q8_0(const WeightGeometry& source) {
    if (!is_q8_0_bank(source)) {
        throw std::invalid_argument("q8_g32: source must be a rank-two GGML Q8_0 tensor");
    }
    if (source.padded_columns == 0 || source.padded_columns % 32 != 0) {
        throw std::invalid_argument("q8_g32: Q8_0 columns must be a multiple of 32");
    }
    auto out = weight_geometry(QType::Q8_G32_FP16, QuantLayout::RowSplit, source.shape);
    if (out.elements != source.elements) {
        throw std::logic_error("q8_g32: transcode changed the element count");
    }
    return out;
}

void transcode_q8_0_to_q8_g32(std::span<const std::byte> source,
                              std::span<std::byte> destination,
                              const WeightGeometry& source_geometry) {
    const auto target = q8_g32_geometry_from_q8_0(source_geometry);
    if (source.size() != source_geometry.bytes) {
        throw std::invalid_argument("q8_g32: Q8_0 source byte count differs from geometry");
    }
    if (destination.size() != target.bytes) {
        throw std::invalid_argument("q8_g32: destination byte count differs from geometry");
    }
    const auto columns = source_geometry.shape.back();
    const auto rows     = source_geometry.elements / columns;
    const auto groups   = columns / 32;
    // Padded columns and their scale slots stay zero: the destination is a complete plane pair.
    std::fill(destination.begin(), destination.end(), std::byte{0});
    for (std::uint64_t row = 0; row < rows; ++row) {
        const auto* src_row = source.data() + row * source_geometry.code_bytes_per_row;
        auto* codes_row     = destination.data() + row * target.code_bytes_per_row;
        auto* scales_row =
            destination.data() + target.scale_offset + row * target.scale_bytes_per_row;
        for (std::uint64_t group = 0; group < groups; ++group) {
            const auto* block = src_row + group * 34;
            std::memcpy(scales_row + group * 2, block, 2);
            std::memcpy(codes_row + group * 32, block + 2, 32);
        }
    }
}

} // namespace ninfer
