#pragma once

#include "ops/linear/bf16/bf16_launch.h"

namespace ninfer::ops::detail {

[[nodiscard]] Bf16Launch select_bf16_n14336_k5120(std::int32_t tokens);
[[nodiscard]] Bf16Launch select_bf16_n5120_k6144(std::int32_t tokens);
[[nodiscard]] Bf16Launch select_bf16_n48_k2560(std::int32_t tokens);
[[nodiscard]] Bf16Launch select_bf16_n96_k2560(std::int32_t tokens);
[[nodiscard]] Bf16Launch select_bf16_n1664_k2560(std::int32_t tokens);
[[nodiscard]] Bf16Launch select_bf16_n256_k5120(std::int32_t tokens);
[[nodiscard]] Bf16Launch select_bf16_n256_k2560(std::int32_t tokens);
// The Qwen4Exp MoE router: hidden (2560) onto the expert count (512).
[[nodiscard]] Bf16Launch select_bf16_n512_k2560(std::int32_t tokens);
[[nodiscard]] Bf16Launch select_bf16_n128_k2560(std::int32_t tokens);

// Qwen4-35B-A3B's QSA indexer: hidden (2048) onto the 512-row query rank space and the 128-row key
// rank space. Same ladders as the 2560 siblings; K = 2048 halves the K stages (a whole number of
// them), so only the instance's K constant changes.
[[nodiscard]] Bf16Launch select_bf16_n512_k2048(std::int32_t tokens);
[[nodiscard]] Bf16Launch select_bf16_n128_k2048(std::int32_t tokens);
// Qwen4-35B-A3B's MTP draft stem (`mtp/fc_embedding` / `mtp/fc_hidden`, both [2048, 2048]). The
// same K = 2048 ladder as the indexer sibling; only the shape key differs.
[[nodiscard]] Bf16Launch select_bf16_n2048_k2048(std::int32_t tokens);
// Qwen4-35B-A3B's PLE layer-1 embedding projection: hidden (2048) onto the 10240-row PLE space.
// Same K = 2048 ladder as the indexer siblings; the row tiles 16/32/64 all divide 10240.
[[nodiscard]] Bf16Launch select_bf16_n10240_k2048(std::int32_t tokens);
// Qwen4-35B-A3B's DFlash2 draft K/V and context K/V projections: hidden (2048) onto 256 rows.
[[nodiscard]] Bf16Launch select_bf16_n256_k2048(std::int32_t tokens);
// Qwen4-35B-A3B's DFlash2 draft feature projection: 5 target taps (5 x 2048 = 10240) onto 2048.
[[nodiscard]] Bf16Launch select_bf16_n2048_k10240(std::int32_t tokens);
[[nodiscard]] Bf16Launch select_bf16_n324_k10240(std::int32_t tokens);
[[nodiscard]] Bf16Launch select_bf16_n320_k10240(std::int32_t tokens);
[[nodiscard]] Bf16Launch select_bf16_n10240_k320(std::int32_t tokens);
[[nodiscard]] Bf16Launch select_bf16_n12800_k2560(std::int32_t tokens);
[[nodiscard]] Bf16Launch select_bf16_n248320_k2560(std::int32_t tokens);

[[nodiscard]] Bf16Launch select_bf16_n13952_k2560(std::int32_t tokens);

[[nodiscard]] Bf16Launch select_bf16_n2560_k6144(std::int32_t tokens);

[[nodiscard]] Bf16Launch select_bf16_n2560_k2560(std::int32_t tokens);

[[nodiscard]] Bf16Launch select_bf16_n1152_k1536(std::int32_t tokens);
[[nodiscard]] Bf16Launch select_bf16_n3456_k1152(std::int32_t tokens);

[[nodiscard]] Bf16Launch select_bf16_n1152_k1152(std::int32_t tokens);

[[nodiscard]] Bf16Launch select_bf16_n4304_k1152(std::int32_t tokens);
[[nodiscard]] Bf16Launch select_bf16_n1152_k4304(std::int32_t tokens);

[[nodiscard]] Bf16Launch select_bf16_n4608_k4608(std::int32_t tokens);

[[nodiscard]] Bf16Launch select_bf16_n2560_k4608(std::int32_t tokens);

} // namespace ninfer::ops::detail
