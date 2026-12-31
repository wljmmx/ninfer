#pragma once

#include <cstdint>

// Tree-16 PLE per-node device ops (task-51). Kept in their own TU beside dflash2_tree16.cu so the
// tree PLE work does not widen the merge surface of the dflash2 selector/accept file.
namespace strata::kernels {

// Tree-aware counterpart of ops::ple_conv_add_norm for one verify rectangle whose columns are
// tree nodes (BF16, Qwen4Exp PLE geometry: features H, channels D = H * 4 streams, four taps).
//
//   residual, gated, updated, normalized  contiguous BF16 [H, C, columns, batch]
//   kernel                                BF16 [D, 4] (channel fastest, tap stride D)
//   history                               BF16 [D, 9, slots_count] (persistent nine-column pool)
//   records                               BF16 [D, columns, batch] (this layer's ple_gate output)
//   parents                               Device I32 [batch * columns] row-major (b * columns + u):
//                                         parent[u] in [0, u) for live nodes, -1 for the anchor
//                                         (column 0) and inert tail columns
//   valid_nodes                           Device I32 [batch]: live node count T per row
//   slots                                 Device I32 [batch]: persistent history slot per row
//   norm                                  BF16 [H, C] offset gains of the following block
//
// For each live node u at depth d on its ancestor chain (root = column 0):
//   N[c, k] = history[c, k + 9, slots[b]]   for k < 0 (k >= -9; the persistent history)
//           = records[c, chain[k], b]       for 0 <= k <= d
//   v[c]    = sum_{tap=0..3} kernel[c, tap] * N[c, d - 9 + 3 * tap]
//   Y       = BF16_rn(residual + gated + SiLU(v)); normalized = Norm(Y, 1 + norm)
// using the exact BF16 Y words for the norm (mirrors ops::ple_conv_add_norm). Sibling nodes never
// see each other's records. Inactive/invalid columns write exact BF16 +0 to both outputs.
// `updated` may equal `residual`; `normalized` must be disjoint. No history/records mutation.
// Correctness-first per-(node, stream, row) CTA route for the eager tree verify path.
void df2_tree16_ple_conv_add_norm(const void* residual, const void* gated, const void* kernel,
                                  const void* history, const void* records, const void* norm,
                                  const std::int32_t* parents, const std::int32_t* valid_nodes,
                                  const std::int32_t* slots, void* updated, void* normalized,
                                  int features, int channels, int columns, int batch,
                                  int slots_count, float epsilon, void* stream);

} // namespace strata::kernels
