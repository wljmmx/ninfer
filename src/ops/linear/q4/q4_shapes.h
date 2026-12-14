#pragma once

#include "ops/linear/q4/q4_launch.h"

namespace ninfer::ops::detail {

[[nodiscard]] Q4Launch select_q4_n1024_k5120(std::int32_t tokens);
[[nodiscard]] Q4Launch select_q4_n4096_k5120(std::int32_t tokens);
[[nodiscard]] Q4Launch select_q4_n5120_k6144(std::int32_t tokens);
[[nodiscard]] Q4Launch select_q4_n6144_k5120(std::int32_t tokens);
[[nodiscard]] Q4Launch select_q4_n7168_k5120(std::int32_t tokens);
[[nodiscard]] Q4Launch select_q4_n34816_k5120(std::int32_t tokens);
[[nodiscard]] Q4Launch select_q4_n131072_k5120(std::int32_t tokens);
[[nodiscard]] Q4Launch select_q4_n131072_k2048(std::int32_t tokens);
// Full-vocabulary Q4 proposal head for Qwen4-35B-A3B (248,320 x 2,048); reuses the 131072x2048
// schedule because the kernel tiles in n at runtime.
[[nodiscard]] Q4Launch select_q4_n248320_k2048(std::int32_t tokens);
[[nodiscard]] Q4Launch select_q4_n3456_k1152(std::int32_t tokens);
[[nodiscard]] Q4Launch select_q4_n4304_k1152(std::int32_t tokens);
// Qwen4Exp (hidden 2560): the GDN query/key and value/z projections.
[[nodiscard]] Q4Launch select_q4_n2048_k2560(std::int32_t tokens);
[[nodiscard]] Q4Launch select_q4_n6144_k2560(std::int32_t tokens);
// Qwen4Exp (hidden 2560): the QSA layer's key/index_query [512,2560] and index_key [128,2560].
[[nodiscard]] Q4Launch select_q4_n512_k2560(std::int32_t tokens);
[[nodiscard]] Q4Launch select_q4_n128_k2560(std::int32_t tokens);

} // namespace ninfer::ops::detail
