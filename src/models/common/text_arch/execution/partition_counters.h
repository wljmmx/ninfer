#pragma once

#include <cstdlib>

// Ledger 125, observation only. The partition table below the layer loop needs one number it does
// not own: the exposed slab/turn wait that ExpertStream::ensure_split measures while it waits for
// the staging ring. It is a plain double behind NINFER_PARTITION, so the two translation units that
// measure the wall can print a table that adds up without a second synchronise and without a
// linkage dependency on ExpertStream.
namespace ninfer::models::text_arch::execution::partition_detail {

inline bool enabled_from_env() {
    static const bool on = std::getenv("NINFER_PARTITION") != nullptr;
    return on;
}

inline double& upload_wait_ms() {
    static double value = 0.0;
    return value;
}

} // namespace ninfer::models::text_arch::execution::partition_detail
