#pragma once

#include "ops/gated_residual/mix/workspace.h"

namespace ninfer::ops::detail::hc::mix {
void launch(Kind kind, Operands operands, Plan plan, Scratch scratch,
            DeviceExecutionView execution);
// The folded Up half alone: reads scratch.activation (the down projection's low-rank rows)
// and writes the block input. The fused pair's down kernel fills that activation itself.
void launch_up_only(Kind kind, Operands operands, Plan plan, Scratch scratch,
                    DeviceExecutionView execution);
} // namespace ninfer::ops::detail::hc::mix
