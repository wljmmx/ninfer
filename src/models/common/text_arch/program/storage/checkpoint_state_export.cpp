// State image export: the other half of a checkpoint.
//
// KV pages alone are not a resumable checkpoint. This model keeps recurrent state (the linear
// attention conv/recurrent slices plus, when speculative decoding is on, the draft-local K/V), and a
// restore that skipped prefill without it would resume from a state that never existed.
//
// All the pieces were already present: HostStatePool has view()/writable_view() and the layout's
// image_bytes, and StateImageStore can demote a Device replica to Host. What was missing was any way
// to name the Host slot from outside the store -- see StateImageStore::host_slot(). This file is the
// wiring, not a new mechanism.
//
// Export is read-only in spirit: when a Host replica already exists we copy it and stop. When the
// state is Device-only we materialise one and keep the source replica (keep_source_replica = true),
// so an export never costs the model its Device copy.

#include "models/common/text_arch/program/program_impl.h"
#include "models/common/text_arch/state/state_image_finite.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace ninfer::models::text_arch::detail {

std::optional<CheckpointStateExport> ProgramImpl::export_state(CheckpointHandle handle) {
    if (!valid_checkpoint(handle)) { return std::nullopt; }
    const CheckpointState& record = checkpoint(handle);
    if (!state_store || !host_state_images) { return std::nullopt; }
    if (!state_store->valid(record.state)) { return std::nullopt; }

    CheckpointStateExport out;
    if (!state_store->host_resident(record.state)) {
        auto transfer = state_store->begin_device_to_host(record.state, device.transfer_stream);
        if (!transfer) { return std::nullopt; }
        if (cudaStreamSynchronize(device.transfer_stream) != cudaSuccess) {
            state_store->abort_transfer(std::move(*transfer));
            return std::nullopt;
        }
        state_store->publish_transfer(std::move(*transfer), /*keep_source_replica=*/true);
        out.materialised_host_copy = true;
        // The transfer only publishes on success; if it did not, there is nothing to copy.
        if (!state_store->host_resident(record.state)) { return std::nullopt; }
    }

    const text_arch::HostStateSlotHandle slot = state_store->host_slot(record.state);
    const text_arch::HostStateImageConstView view = host_state_images->view(slot);
    if (view.data == nullptr || view.layout == nullptr) { return std::nullopt; }
    const text_arch::StateImageHostLayout& layout = *view.layout;
    if (layout.image_bytes == 0) { return std::nullopt; }

    // 163: refuse to hand a corrupted state to the writer. Only the FP32 slices are inspected;
    // BF16 slices and the alignment gaps between regions are not float32 and are never read.
    if (state_image_nonfinite_slice(view.data, layout.image_bytes, layout) != nullptr) {
        return std::nullopt;
    }

    out.image_bytes = layout.image_bytes;
    // L6-b: the length this state belongs to. record.frontier is the token count the capture
    // committed (the KV pages cover it), while page_count * page_tokens is only how much room the
    // pages happen to have. Exporting the former is what lets the tier report the real length.
    out.valid_tokens = record.frontier;
    out.layers      = layout.spec.linear.layers;
    out.conv_channels  = layout.spec.linear.conv_channels;
    out.value_heads    = layout.spec.linear.value_heads;
    out.value_head_dim = layout.spec.linear.value_head_dim;
    out.key_head_dim   = layout.spec.linear.key_head_dim;
    out.hidden         = layout.spec.hidden;
    out.has_dflash_local = layout.spec.dflash_local.has_value();

    // Diagnostics: the image is a fixed size whatever the prefix is, so the only way to say what a
    // smaller one would have to drop is to name its parts.
    if (std::getenv("NINFER_STATE_DUMP") != nullptr) {
        std::fprintf(stderr,
                     "[state] image %zu B | conv %zu | recurrent %zu | hidden %zu | "
                     "dflash_k %zu | dflash_v %zu\n",
                     layout.image_bytes, layout.linear_conv.bytes,
                     layout.linear_recurrent.bytes, layout.continuation_hidden.bytes,
                     layout.dflash_local_k ? layout.dflash_local_k->bytes : 0,
                     layout.dflash_local_v ? layout.dflash_local_v->bytes : 0);
        std::fflush(stderr);
    }

    out.bytes.assign(view.data, view.data + layout.image_bytes);
    // The PLE sidecar travels with the state: a restored checkpoint's KV + recurrent state without
    // the n-gram history would make binding refuse the request (or worse, resume with an empty
    // convolution history). The snapshot is immutable and shared; the export only borrows it.
    out.ple = record.ple;
    // QSA per-state-slot tail is outside StateImage (decoder_state.h). It is keyed by the physical
    // state slot, so export exactly the slot this checkpoint's image currently occupies. A state
    // with no published Device replica has no slot to read; leave the tail empty and let the tier
    // reader refuse the payload rather than guess. Non-QSA models have no tail (zero bytes).
    if (tier_ple_payload_enabled()) {
        const std::size_t qsa_bytes = decoder->text_kv.qsa_tail_slot_bytes();
        if (qsa_bytes != 0) {
            if (state_store->device_resident(record.state)) {
                out.qsa_tail.resize(qsa_bytes);
                decoder->text_kv.copy_qsa_tail_slot_to(state_store->physical_slot(record.state),
                                                       out.qsa_tail.data(),
                                                       device.transfer_stream);
                if (cudaStreamSynchronize(device.transfer_stream) != cudaSuccess) {
                    out.qsa_tail.clear();
                    return std::nullopt;
                }
                out.qsa_tail_slot =
                    static_cast<std::uint32_t>(state_store->physical_slot(record.state));
                out.qsa_tail_slots = decoder->text_kv.qsa_state_slots();
            } else if (!record.qsa_tail.empty()) {
                // Loop/T>=2 capture: by the time the finish-time publish exports the checkpoint,
                // the state image has been demoted to Host, so there is no Device slot to read the
                // tail from. The capture itself saved the same per-slot tail outside StateImage;
                // use that snapshot (it belongs to the captured frontier, not to the later
                // decode state). Without this a streamed-QSA T>=2 LMCache record lost qsa_tail
                // and every restore was refused by the QSA tail size check.
                if (record.qsa_tail.size() != qsa_bytes) {
                    out.qsa_tail.clear();
                    return std::nullopt;
                }
                out.qsa_tail       = record.qsa_tail;
                out.qsa_tail_slot  = 0U;
                out.qsa_tail_slots = decoder->text_kv.qsa_state_slots();
            }
        }
    }
    return out;
}

bool ProgramImpl::state_bytes(StateImageHandle state, std::vector<std::byte>& out) const {
    out.clear();
    if (!state_store || !host_state_images) { return false; }
    if (!state_store->valid(state) || !state_store->host_resident(state)) { return false; }
    const text_arch::HostStateSlotHandle slot = state_store->host_slot(state);
    const text_arch::HostStateImageConstView view = host_state_images->view(slot);
    if (view.data == nullptr || view.layout == nullptr) { return false; }
    out.assign(view.data, view.data + view.layout->image_bytes);
    return true;
}
} // namespace ninfer::models::text_arch::detail
