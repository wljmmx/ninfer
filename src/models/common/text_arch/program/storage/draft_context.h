#pragma once
#include "models/common/text_arch/program/internal.h"

#include "core/cyclic_kv_cache.h"
#include "models/common/text_arch/program/planning/startup.h"

#include <cuda_runtime_api.h>

#include <cstdint>
#include <memory>

namespace ninfer::models::text_arch::detail {

struct DFlashPersistentState {
    CyclicKVCache& local;
    std::optional<text_arch::PagedKVCache> full;
    Tensor prefill_features;
    Tensor prefill_positions;
    Tensor pending_features;
    // The pack-native DFlash2 drafter (ops/dflash2/PackDrafter) when the artifact carries its
    // drafter as the upstream DF2P pack. Type-erased so this header does not depend on the ops tree;
    // draft.cpp owns the concrete type.
    std::shared_ptr<void> pack_drafter;

    DFlashPersistentState(DeviceSpan backing, const DFlashPersistentLayout& layout,
                          CyclicKVCache& local_state);

    [[nodiscard]] CyclicKVCacheLayerView local_layer(std::uint32_t layer) const;
    [[nodiscard]] PagedKVBatchLayerView full_batch_layer(std::uint32_t layer) const;
    void save_rewrite_checkpoint(std::int32_t source_slot, std::int32_t destination_slot,
                                 cudaStream_t stream);
};

} // namespace ninfer::models::text_arch::detail
