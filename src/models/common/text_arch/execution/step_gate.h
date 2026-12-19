#pragma once

#include <cstdint>

namespace ninfer::models::text_arch::execution {

// port (sm_89): O1's step verdict, one mapped word for the whole model. A replay asks "did ANY layer
// of this step drop a route", not which layer, so the answer has to be readable where the step ends -
// the sampling synchronise in the decode batch, which already waits for every kernel. The kernels add
// to it exactly as they add to the per-bank counter; the host resets it at the start of a step and
// reads it once at the end. Null (and nothing counted) unless NINFER_O1_STEP_GATE is set.
//
// Its own header because the two readers sit far apart: ffn.cpp hands the pointer to the kernel, the
// decode batch reads the word, and neither should have to pull in the expert cache to do it.
std::uint32_t* step_miss_device();
// Only valid once the step's work has synchronised.
std::uint32_t step_miss_read();
void step_miss_reset();

// Whether the layer should run without a read-back. Only the decode batch arms this, and only when
// it is prepared to replay the whole token on a dirty verdict - a layer that skips its read-back
// cannot hand its routes to the host half, so nothing else may turn this on.
bool o1_skip_armed();
void o1_arm_skip(bool armed);
// Set when a dirty step has to be re-run through the normal path.
bool o1_force_fetch();
void o1_force_fetch(bool force);

// Whether a read-back-free step was asked for at all: NINFER_O1_SKIP drops the fetch, and
// NINFER_O1_DEVICE also drops ensure()'s own read-back on the strength of the previous verdict. Both
// are only taken when the step verdict below can catch a wrong prediction, so the gate follows them
// rather than being a separate thing a caller can forget to set.
bool o1_skip_requested();

// Graph-doorbell mode (NINFER_CPU_DOORBELL_GRAPH): a prefill chunk republishes the split MoE
// masks from its own dynamic window set. The first decode step after a prefill must therefore run
// eagerly so ensure_split() rebuilds the static decode partition before a captured graph replays
// against it. split_moe_ffn marks on columns > 1; decode.cpp takes (and clears) it for one step.
void o1_mark_prefill_rearm();
bool o1_take_prefill_rearm();

} // namespace ninfer::models::text_arch::execution
