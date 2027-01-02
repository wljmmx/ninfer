// State image import: the inverse of export_state, and the point where a fingerprint earns its keep.
//
// The order is deliberate. Fingerprint first, then the shard join, then any allocation. A restore
// that allocated a Host slot before deciding the payload was for a different configuration would
// have to unwind it, and the unwind path is exactly where a partial restore hides.
//
// The result is a StateImageHandle that owns a published Host replica. Attaching it to a checkpoint
// record is the caller's job (it also needs the KV prefix and the frontier), which is why this
// returns the handle rather than a checkpoint.

#include "core/checkpoint_fingerprint.h"
#include "core/state_image_shards.h"
#include "models/common/text_arch/program/program_impl.h"
#include "models/common/text_arch/state/state_image_finite.h"

#include <cstring>
#include <string>
#include <vector>

namespace ninfer::models::text_arch::detail {

std::optional<StateImageHandle> ProgramImpl::import_state(
    const std::vector<std::string>& shards, const ninfer::core::fingerprint::CheckpointFingerprint& want,
    std::string& error) {
    error.clear();
    if (!state_store || !host_state_images) {
        error = "no state storage in this program";
        return std::nullopt;
    }

    // 1. Would this payload even belong here?
    ninfer::core::fingerprint::CheckpointFingerprint have;
    host_state_fingerprint(have);
    if (!core::fingerprint::matches_state(have, want, error)) {
        error = "checkpoint fingerprint does not match this process: " + error;
        return std::nullopt;
    }

    // 2. Reassemble. The join already refuses gaps, overlaps and short payloads, so a failure here
    //    is a corrupt transfer rather than a configuration problem.
    std::string image;
    if (!ninfer::core::state_shards::join(shards, image, error)) {
        error = "state shards: " + error;
        return std::nullopt;
    }
    if (image.size() != want.state_image_bytes) {
        error = "state image is " + std::to_string(image.size()) + " B, fingerprint says " +
                std::to_string(want.state_image_bytes) + " B";
        return std::nullopt;
    }

    // 163: a payload with NaN/Inf in its FP32 state slices is corrupt; drop it before it can
    // occupy a Host slot. Layout-aware: BF16 slices and the alignment gaps are not scanned.
    if (const char* slice = state_image_nonfinite_slice(
            reinterpret_cast<const std::byte*>(image.data()), image.size(),
            host_state_images->layout())) {
        error = std::string("state image contains a non-finite ") + slice + " value";
        return std::nullopt;
    }

    // 3. Only now touch the pool.
    const auto slot = host_state_images->allocate();
    if (!slot) {
        error = "no free Host state slot";
        return std::nullopt;
    }
    const auto view = host_state_images->writable_view(*slot);
    if (view.data == nullptr || view.layout == nullptr ||
        view.layout->image_bytes != image.size()) {
        (void)host_state_images->release(*slot);
        error = "Host state slot does not fit this image";
        return std::nullopt;
    }
    std::memcpy(view.data, image.data(), image.size());
    if (!host_state_images->publish(*slot)) {
        (void)host_state_images->release(*slot);
        error = "Host state slot could not be published";
        return std::nullopt;
    }

    // 4. Give the filled slot an object to belong to.
    std::optional<StateImageHandle> handle = state_store->reserve_logical_destination();
    if (!handle) {
        (void)host_state_images->release(*slot);
        error = "no free state handle";
        return std::nullopt;
    }
    if (!state_store->adopt_host_replica(*handle, *slot)) {
        (void)state_store->release(*handle);
        (void)host_state_images->release(*slot);
        error = "could not attach the Host replica to a state handle";
        return std::nullopt;
    }
    return handle;
}

void ProgramImpl::host_state_fingerprint(ninfer::core::fingerprint::CheckpointFingerprint& out) const {
    out = {};
    // The KV half, from the same live layout the export and the transport use. Without this the
    // fields stayed 0 on BOTH sides of every comparison, so `matches()` reported agreement between
    // two zeroes: a guard that could never fire. It still cannot see inside a cache payload (those
    // are opaque bytes, and the cache validates exact sizes), which is why the format also travels in
    // the cache key -- but a dump or a transaction that carries a fingerprint now carries these.
    if (text_kv_pages && host_kv_extents) {
        const HostKVPageLayout& page = host_kv_extents->page_layout(*text_kv_pages);
        out.kv_page_bytes      = static_cast<std::uint32_t>(page.page_stride);
        out.kv_tokens_per_page = static_cast<std::uint32_t>(page.geometry.page_tokens);
        // KVDtype mirrors KvCacheStorage number for number (checkpoint_fingerprint.h).
        out.kv_dtype = static_cast<ninfer::core::fingerprint::KVDtype>(
            static_cast<std::uint8_t>(kv_storage));
        // The paged layout holds a K and a V vector per layer; a fused layout would say 1.
        out.kv_planes = 2;
    }
    if (!host_state_images) { return; }
    const text_arch::StateImageHostLayout& layout = host_state_images->layout();
    out.state_image_bytes = layout.image_bytes;
    out.state_layer_bytes = layout.linear_recurrent_layer_bytes;
    out.state_conv_bytes  = layout.linear_conv_layer_bytes * layout.spec.linear.layers;
    out.state_layers      = layout.spec.linear.layers;
    out.features.dflash_local = layout.spec.dflash_local.has_value();
}

} // namespace ninfer::models::text_arch::detail
