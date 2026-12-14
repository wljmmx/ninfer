#include "ops/linear/bf16/bf16_dispatch.h"
#include "ops/linear/bf16/bf16_shapes.h"
#include <array>
#include <stdexcept>
#include <string>

namespace ninfer::ops::detail {
namespace {
struct ShapeEntry {
    std::int32_t n, k;
    Bf16Launch (*select)(std::int32_t);
};

constexpr std::array kShapes{
    ShapeEntry{14336, 5120, select_bf16_n14336_k5120},
    ShapeEntry{5120, 6144, select_bf16_n5120_k6144},
    ShapeEntry{48, 2560, select_bf16_n48_k2560},
    ShapeEntry{96, 2560, select_bf16_n96_k2560},
    ShapeEntry{1664, 2560, select_bf16_n1664_k2560},
    ShapeEntry{324, 10240, select_bf16_n324_k10240},
    ShapeEntry{320, 10240, select_bf16_n320_k10240},
    ShapeEntry{10240, 320, select_bf16_n10240_k320},
    ShapeEntry{12800, 2560, select_bf16_n12800_k2560},
    ShapeEntry{248320, 2560, select_bf16_n248320_k2560},
    ShapeEntry{13952, 2560, select_bf16_n13952_k2560},
    ShapeEntry{2560, 6144, select_bf16_n2560_k6144},
    ShapeEntry{2560, 2560, select_bf16_n2560_k2560},
    ShapeEntry{1152, 1536, select_bf16_n1152_k1536},
    ShapeEntry{3456, 1152, select_bf16_n3456_k1152},
    ShapeEntry{1152, 1152, select_bf16_n1152_k1152},
    ShapeEntry{4304, 1152, select_bf16_n4304_k1152},
    ShapeEntry{1152, 4304, select_bf16_n1152_k4304},
    ShapeEntry{4608, 4608, select_bf16_n4608_k4608},
    ShapeEntry{2560, 4608, select_bf16_n2560_k4608},
    ShapeEntry{256, 5120, select_bf16_n256_k5120},
    ShapeEntry{256, 2560, select_bf16_n256_k2560},
    ShapeEntry{512, 2560, select_bf16_n512_k2560},
    ShapeEntry{128, 2560, select_bf16_n128_k2560},
    // Qwen4-35B-A3B (hidden 2048): the QSA indexer's query (4 x 128) and key (1 x 128) projections.
    // K = 2048 is a whole number of every K tile both ladders use (512 sliced-K, 256 and 128 MMA),
    // so the same schedules serve it; only the K stage count changes.
    ShapeEntry{512, 2048, select_bf16_n512_k2048},
    ShapeEntry{128, 2048, select_bf16_n128_k2048},
    // Qwen4-35B-A3B's MTP draft stem: two [2048, 2048] projections (fc_embedding / fc_hidden).
    ShapeEntry{2048, 2048, select_bf16_n2048_k2048},
    // Qwen4-35B-A3B's PLE layer-1 embedding projection [10240, 2048]. The K = 2048 ladder is exact
    // (a whole number of 512/256/128 tiles); the decode path only needs the row tiles to divide
    // 10240, and 10240 = 640 x 16 = 320 x 32 = 160 x 64.
    ShapeEntry{10240, 2048, select_bf16_n10240_k2048},
    // Qwen4-35B-A3B's DFlash2 draft: the K/V projections [256, 2048] and the five-tap feature
    // projection [2048, 10240].
    ShapeEntry{256, 2048, select_bf16_n256_k2048},
    ShapeEntry{2048, 10240, select_bf16_n2048_k10240},
};
} // namespace

Bf16Launch select_bf16_a16_launch(std::int32_t n, std::int32_t k, std::int32_t t) {
    if (t <= 0) throw std::invalid_argument("bf16 linear: T must be positive");
    for (const auto& entry : kShapes) {
        if (entry.n == n && entry.k == k) return entry.select(t);
    }
    throw std::invalid_argument("bf16 linear: unsupported shape (n=" + std::to_string(n) +
                                " k=" + std::to_string(k) + " t=" + std::to_string(t) + ")");
}

Bf16Launch select_bf16_launch(std::int32_t n, std::int32_t k, std::int32_t t, LinearPolicy policy) {
    if (!valid_linear_policy(policy))
        throw std::invalid_argument("bf16 linear: unsupported policy");
    return select_bf16_a16_launch(n, k, t);
}

void bf16_dispatch(const Tensor& x, const Weight& weight, Tensor& out, LinearPolicy policy,
                   cudaStream_t stream) {
    select_bf16_launch(weight.n, weight.k, x.ne[1], policy)(x, weight, out, stream);
}
} // namespace ninfer::ops::detail
