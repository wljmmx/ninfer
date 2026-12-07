#include "ops/linear/q8/q8_shapes.h"

namespace ninfer::ops::detail {

Q8Launch select_q8_n512_k2048(std::int32_t tokens) {
    // Qwen4-35B-A3B's shared expert gate/up projections: hidden 2048 -> 512 gene rows.
    // N = 512 is a whole number of every row tile this ladder uses (512 = 32 x 16 = 64 x 8),
    // K = 2048 is 32 whole 64-wide G32 groups (the MMA block K), 4 whole 512-wide sliced-K
    // tiles (KWarps 8) and 8 whole 256-wide ones (KWarps 4), and it is a multiple of 256 so
    // the padding-free MMA specialization applies. No partial K tile is ever left over.
    if (tokens <= 4) return launch_q8_a16_simt_r8_t4;
    if (tokens <= 80) return launch_q8_a16_sliced_r16_t16_w8_s2;
    if (tokens <= 96) return launch_q8_a16_sliced_r16_t16_w4_s2;
    if (tokens <= 128) return launch_q8_a16_sliced_r16_t32_w4_s2;
    return launch_q8_a16_mma_r32_t128;
}

} // namespace ninfer::ops::detail
