#pragma once

#include "core/weight.h"
#include "ninfer/ops/linear.h"

#include <cuda_runtime.h>

namespace ninfer::ops {

// One launch for a group of block-decode Linears that share one input row (decode only):
//   y_i[N_i, 1] = w_i x,  i < count
// Each output element is the same per-row block reduction and the same lane-0 bf16 store as `linear`,
// so a group is bit-identical to the individual launches it replaces. Returns false - and launches
// nothing - when the group is outside that form (prefill widths, a weight that is not a block
// encoding, members that disagree about K, unpacked destinations, more than four matrices, or
// NINFER_LINEAR_GROUP=0), and the caller keeps its individual calls.
bool linear_group(const Tensor& x, const Weight* const* weights, Tensor* const* outs, int count,
                  LinearPolicy policy, cudaStream_t stream);

} // namespace ninfer::ops
