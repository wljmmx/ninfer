// Task-72: Q8_0 -> q8_g32 is a byte-preserving layout transcode. The oracle here reads the
// original GGML blocks and checks every code, every scale and the zero padding independently of
// the production loop.

#include "core/q8_0_transcode.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

int failures = 0;

void check(bool condition, const char* what) {
    if (condition) { return; }
    std::fprintf(stderr, "FAIL [q8_0_transcode] %s\n", what);
    ++failures;
}

void check_shape(std::uint64_t rows, std::uint64_t columns) {
    const std::array<std::uint64_t, 2> shape{rows, columns};
    const auto source_geometry =
        ninfer::weight_geometry(ninfer::QType::GGML_Q8_0, ninfer::QuantLayout::GgmlBlock, shape);
    const auto target_geometry = ninfer::q8_g32_geometry_from_q8_0(source_geometry);
    check(source_geometry.bytes == rows * (columns / 32) * 34, "Q8_0 source size");
    check(target_geometry.format == ninfer::QType::Q8_G32_FP16, "target format");
    check(target_geometry.layout == ninfer::QuantLayout::RowSplit, "target layout");
    check(target_geometry.bytes ==
              target_geometry.scale_offset + rows * target_geometry.scale_bytes_per_row,
          "q8_g32 target size");

    std::vector<std::byte> source(static_cast<std::size_t>(source_geometry.bytes));
    auto* bytes = reinterpret_cast<std::uint8_t*>(source.data());
    const auto groups = columns / 32;
    for (std::uint64_t block = 0; block < rows * groups; ++block) {
        bytes[block * 34] = static_cast<std::uint8_t>(0x20 + (block & 0x1f));
        bytes[block * 34 + 1] = static_cast<std::uint8_t>(0x80 + (block & 0x3f));
        for (unsigned code = 0; code < 32; ++code) {
            bytes[block * 34 + 2 + code] =
                static_cast<std::uint8_t>((block * 7 + code * 11) & 0xff);
        }
    }
    std::vector<std::byte> target(static_cast<std::size_t>(target_geometry.bytes));
    ninfer::transcode_q8_0_to_q8_g32(source, target, source_geometry);

    const auto* out = reinterpret_cast<const std::uint8_t*>(target.data());
    for (std::uint64_t row = 0; row < rows; ++row) {
        const auto* source_row = bytes + row * groups * 34;
        const auto* codes_row =
            out + row * target_geometry.code_bytes_per_row;
        const auto* scales_row =
            out + target_geometry.scale_offset + row * target_geometry.scale_bytes_per_row;
        for (std::uint64_t group = 0; group < groups; ++group) {
            const auto* block = source_row + group * 34;
            check(std::memcmp(scales_row + group * 2, block, 2) == 0, "scale bytes preserved");
            check(std::memcmp(codes_row + group * 32, block + 2, 32) == 0,
                  "code bytes preserved");
        }
        // Columns are a multiple of 32 but not necessarily 128; the padded part stays zero.
        for (std::uint64_t column = columns; column < target_geometry.padded_columns; ++column) {
            check(codes_row[column] == 0, "padded code byte is zero");
        }
        for (std::uint64_t group = groups; group < target_geometry.padded_columns / 32; ++group) {
            check(scales_row[group * 2] == 0 && scales_row[group * 2 + 1] == 0,
                  "padded scale is zero");
        }
    }
}

} // namespace

int main() {
    // 64 exercises no column padding; 96 exercises a row padded to 128.
    check_shape(3, 64);
    check_shape(2, 96);
    // The two real MTP bank shapes must retain the 285,212,672-byte payload of the artifact.
    for (const auto& shape : {std::array<std::uint64_t, 2>{131072, 2048},
                              std::array<std::uint64_t, 2>{524288, 512}}) {
        const auto source =
            ninfer::weight_geometry(ninfer::QType::GGML_Q8_0, ninfer::QuantLayout::GgmlBlock,
                                    shape);
        check(ninfer::q8_g32_geometry_from_q8_0(source).bytes == 285212672,
              "MTP bank payload size");
    }
    const std::array<std::uint64_t, 2> contiguous{2, 64};
    const auto plain = ninfer::weight_geometry(ninfer::QType::Q8_G32_FP16,
                                                 ninfer::QuantLayout::Contiguous,
                                                 contiguous);
    check(!ninfer::is_q8_0_bank(plain), "non-Q8_0 source is refused");
    if (failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    std::printf("q8_0 -> q8_g32: codes, scales and padding match the block-layout oracle\n");
    return 0;
}
