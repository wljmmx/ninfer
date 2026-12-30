#pragma once

#include "models/common/ple.h"

#include <cstdint>

namespace ninfer::models::ple {

// Allocates the concrete stage's per-(tokens,batch) step scratch without running apply/commit.
// Host-only: the caller must invoke it outside any stream capture and before the captured body
// names those buffers.
void prepare_step(Stage& stage, std::uint32_t tokens, std::uint32_t batch);

} // namespace ninfer::models::ple
