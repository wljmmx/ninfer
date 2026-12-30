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

// The single owner of the proposal head used by the MTP tier-0 cache. An explicit optimized
// proposal head is identity-row only when it carries no token mapping; otherwise the full output
// head is used. DFlash2 uses the same shared cache in its proposal path.
[[nodiscard]] inline const LinearParameters*
mtp_tier0_proposal_head(const Parameters& parameters) noexcept {
    if (parameters.proposal.has_value()) {
        if (parameters.proposal->token_ids.has_value()) { return nullptr; }
        return &parameters.proposal->head;
    }
    if (parameters.mtp.has_value()) { return &parameters.mtp->output_head; }
    return nullptr;
}

} // namespace ninfer::models::text_arch::execution
