#pragma once

#include "core/weight.h"
#include "ninfer/ops/linear.h"

namespace ninfer::ops::detail::ggml {

// One quantised Linear for a `ggml_block_v1` weight: y[N,T] = w[N,K] x[K,T], the weight read in its
// stored encoding. Shapes are validated by the caller (ops::linear); this only refuses a geometry the
// block layout cannot express.
void launch_linear(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream);

// The same product accumulated into an existing residual, y[N,T] += w[N,K] x[K,T]. The kernel owns no
// scratch, so this is the whole implementation of `linear_add` for these encodings.
void launch_linear_add(const Tensor& x, const Weight& w, Tensor& residual_out, cudaStream_t stream);

// One launch for a group of block-decode Linears that share one input row (decode, T == 1):
//   y_i[N_i, 1] = w_i x,  i < count,  count <= 4
// Each output element runs the same `row_of` reduction and the same lane-0 bf16 store as an
// individual `launch_linear`, so a group is bit-identical to the calls it replaces. Returns false -
// launching nothing - when the group is outside that form (T != 1, a weight that is not a GGML block
// encoding, members that disagree about K, a destination that is not a packed [N,1] bf16 tensor, or
// more than four matrices); the caller then keeps its individual launches.
bool launch_linear_group(const Tensor& x, const Weight* const* weights, Tensor* const* outs,
                         int count, cudaStream_t stream);

// SiLU(gate * x) * (up * x) in one launch: the two projections share the activation row and the lane-0
// epilogue applies the same bf16 rounding of each projection that the storing form applies. Returns
// false when the geometry is outside the block-decode form (the caller then keeps the three launches).
bool launch_swiglu_pair(const Tensor& x, const Weight& gate, const Weight& up, Tensor& act,
                        cudaStream_t stream);

// (w * x) folded onto a sigmoid-scaled residual, residual[N,t] += coefficient[t] * float(bf16(w*x)),
// in one launch. Returns false when the geometry is outside the block-decode form.
bool launch_linear_scaled_add(const Tensor& x, const Weight& w, const Tensor& coefficient,
                              Tensor& residual_out, cudaStream_t stream);

// Both of the above as one cooperative launch: SiLU(gate * x) * (up * x) into `act`, a grid-wide
// barrier, then the down projection folded onto the residual. Same per-row arithmetic and roundings,
// one submission instead of two. Returns false when the geometry is outside the block-decode form or
// the grid cannot be co-resident (the caller then keeps the pair).
bool launch_swiglu_pair_tail(const Tensor& x, const Weight& gate, const Weight& up,
                             const Weight& down, const Tensor& coefficient, Tensor& act,
                             Tensor& residual_out, cudaStream_t stream, bool write = false);

} // namespace ninfer::ops::detail::ggml
