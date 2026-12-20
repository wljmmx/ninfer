#include "ops/linear/q8/q8_shapes.h"
#include <cstdlib>

namespace ninfer::ops::detail {

Q8Launch select_q8_n2048_k512(std::int32_t tokens) {
    // Qwen4-35B-A3B's shared expert down projection: 512 gene rows -> hidden 2048.
    // N = 2048 is a whole number of every row tile in this ladder (2048 = 64 x 32 = 128 x 16),
    // K = 512 is 8 whole 64-wide G32 groups (the MMA block K), exactly one 512-wide sliced-K
    // tile (KWarps 8) and 2 whole 256-wide ones (KWarps 4), and it is a multiple of 256 so the
    // padding-free MMA specialization applies. No partial K tile is ever left over.
    static const int decode_t8_mode = [] {
        const char* value = std::getenv("NINFER_DEC_Q8_SHARED");
        return value == nullptr || *value == '\0' ? 0 : (value[0] - '0');
    }();
    if (tokens == 8 && decode_t8_mode == 1) return launch_q8_a16_shared_t8_k512;
    if (tokens <= 4) return launch_q8_a16_simt_r8_t4;
    if (tokens <= 80) return launch_q8_a16_sliced_r16_t16_w8_s2;
    if (tokens <= 96) return launch_q8_a16_sliced_r16_t16_w4_s2;
    if (tokens <= 128) return launch_q8_a16_sliced_r16_t32_w4_s2;
    return launch_q8_a16_mma_r32_t128;
}

} // namespace ninfer::ops::detail
