#include "ops/linear/q4/q4_shapes.h"

namespace ninfer::ops::detail {
Q4Launch select_q4_n248320_k2048(std::int32_t tokens) {
    // The full-vocabulary Q4 proposal head: 248,320 rows x 2,048 hidden, q4_g64 row-split. The
    // kernels tile in n at runtime (operands.rows), so the 131072x2048 schedule applies unchanged:
    // the 248,320-row head is a multiple of the 64-row block and k=2048 fills complete 128-wide
    // tiles. `--proposal-head optimized` reaches this through the MTP proposal projection.
    return select_q4_n131072_k2048(tokens);
}
} // namespace ninfer::ops::detail
