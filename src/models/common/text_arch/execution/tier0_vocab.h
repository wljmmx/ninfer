#pragma once

#include "models/common/text_arch/execution/parameters.h"

#include <cuda_runtime.h>

namespace ninfer::models::text_arch::execution {

// Returns the shared process-lifetime prefix copy of `base`, building it on first use. The cache
// belongs to the target model's output head and is shared by MTP and DFlash2 pack proposals; both
// read the same Q5 head rows while the controller tier-0 policy is active. Returns nullptr when the
// rows are unusable or the head cannot be cached.
const LinearParameters* tier0_vocab_prefix_head(const LinearParameters& base, int rows,
                                                cudaStream_t stream, int* out_rows) noexcept;

} // namespace ninfer::models::text_arch::execution
