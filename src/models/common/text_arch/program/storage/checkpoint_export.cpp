#include "models/common/text_arch/program/program_impl.h"
#include "models/common/text_arch/state/qsa_stream_runtime.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>

namespace ninfer::models::text_arch::detail {

// Export copies a checkpoint's KV prefix out, page by page, from whichever replica still holds it.
// The three cases are all real:
//   Device  the authoritative bytes; a Host copy may never have been made.
//   Host    the page was demoted; its Device replica may be gone.
//   Spill   the Host extent was given back to the file tier; both other copies are gone.
// Refusing the Spill case (as the first version did) makes export depend on eviction luck.
//
// The Device case borrows a Host extent for the copy and aborts it: copy_to_host only writes into a
// HostKVAllocationView, and leaving the extent published would attach a Host replica to every page
// on what is meant to be a read-only operation.
std::optional<CheckpointExport> ProgramImpl::export_checkpoint(CheckpointHandle handle) {
    if (!valid_checkpoint(handle)) { return std::nullopt; }
    const CheckpointState& record = checkpoint(handle);
    if (!record.kv || !text_kv_pages || !text_kv_addresses || !host_kv_extents) {
        return std::nullopt;
    }
    const KVAddressSpaceHandle address = record.kv->text;
    if (!text_kv_addresses->valid(address)) { return std::nullopt; }

    const std::uint32_t pages = text_kv_addresses->page_count(address);
    if (pages == 0) { return std::nullopt; }
    const std::size_t stride = host_kv_extents->page_layout(*text_kv_pages).page_stride;
    if (stride == 0) { return std::nullopt; }

    CheckpointExport out;
    out.frontier   = record.frontier;
    out.page_count = pages;
    out.page_bytes = stride;
    out.epochs.reserve(pages);
    out.kv_bytes.resize(stride * static_cast<std::size_t>(pages));

    std::byte* destination = out.kv_bytes.data();
    for (std::uint32_t index = 0; index < pages; ++index) {
        const LogicalKVPageHandle page = text_kv_addresses->logical_page(address, index);
        std::byte* slot = destination + static_cast<std::size_t>(index) * stride;
        bool copied = false;

        // A page can hold both replicas -- an imported checkpoint does, because it was written from
        // a Host extent and then copied down. Prefer the Host copy when it exists: the Device path
        // borrows a temporary extent, and prepare() refuses a page that is already Host-resident,
        // so taking the Device branch first would fail on a page that has perfectly good bytes.
        if (index == 0 && std::getenv("NINFER_KVT_DEBUG") != nullptr) {
            const bool hosted = text_kv_pages->host_resident(page);
            std::fprintf(stderr, "[ckpt] export page0: host=%d device=%d spilled=%d",
                         hosted ? 1 : 0, text_kv_pages->device_resident(page) ? 1 : 0,
                         text_kv_pages->spilled(page) ? 1 : 0);
            if (hosted) {
                const auto replica = text_kv_pages->host_replica(page);
                std::fprintf(stderr, " off=%u cols=%u epoch=%llu", replica.page_offset,
                             replica.committed_columns,
                             static_cast<unsigned long long>(replica.content_epoch));
            }
            std::fprintf(stderr, "\n");
        }
        if (text_kv_pages->host_resident(page)) {
            const auto view = host_kv_extents->page_view(*text_kv_pages, page);
            if (!view || !view->valid() || view->page_count() != 1 ||
                view->layout().page_stride != stride) {
                return std::nullopt;
            }
            std::memcpy(slot, view->data(), stride);
            copied = true;
        } else if (text_kv_pages->device_resident(page)) {
            const std::array<LogicalKVPageHandle, 1> one{page};
            const std::array<DeviceKVPageHandle, 1> device_page{text_kv_pages->physical(page)};
            auto reservation = host_kv_extents->prepare(*text_kv_pages, one);
            if (!reservation) { return std::nullopt; }
            const auto host = host_kv_extents->writable_view(*reservation);
            (void)text_kv_pages->physical_pool().copy_to_host(
                std::span<const DeviceKVPageHandle>(device_page), host, device.transfer_stream);
            if (cudaStreamSynchronize(device.transfer_stream) != cudaSuccess) {
                host_kv_extents->abort(*reservation);
                return std::nullopt;
            }
            std::memcpy(slot, host.data(), stride);
            host_kv_extents->abort(*reservation);
            copied = true;
        } else if (text_kv_pages->spilled(page)) {
            const auto replica = text_kv_pages->host_replica(page);
            KVSpillFile* file  = host_kv_extents->spill_file();
            if (!file || !replica.spill_slot.has_value() || file->extent_bytes() != stride) {
                return std::nullopt;
            }
            file->read(*replica.spill_slot, std::span<std::byte>(slot, stride));
            copied = true;
        }

        if (!copied) { return std::nullopt; }  // no replica at all: refuse rather than emit a hole
        out.epochs.push_back(text_kv_pages->content_epoch(page));
    }
    // QSA's page-major index planes live in their own tensors (not in the page payload). Export
    // them in the same logical page order when every page still has a Device replica to read from.
    // A page without one leaves the qsa_index empty: the tier reader then declines the payload.
    const std::size_t qsa_page_bytes =
        tier_ple_payload_enabled() ? decoder->text_kv.qsa_index_page_bytes() : 0;
    if (qsa_page_bytes != 0) {
        std::vector<std::int32_t> physical;
        physical.reserve(pages);
        bool all_resident = true;
        for (std::uint32_t index = 0; index < pages; ++index) {
            const LogicalKVPageHandle page = text_kv_addresses->logical_page(address, index);
            if (!text_kv_pages->device_resident(page)) {
                all_resident = false;
                break;
            }
            physical.push_back(text_kv_pages->physical_pool().page_index(
                text_kv_pages->physical(page)));
        }
        if (all_resident) {
            out.qsa_index.resize(qsa_page_bytes * static_cast<std::size_t>(pages));
            decoder->text_kv.copy_qsa_index_pages_to(physical, out.qsa_index.data(),
                                                     device.transfer_stream);
            if (cudaStreamSynchronize(device.transfer_stream) != cudaSuccess) {
                out.qsa_index.clear();
                return std::nullopt;
            }
            out.qsa_index_pages = pages;
        }
    }
    // Streamed QSA: the paged run above is only the dummy plane inventory. The real prefix KV
    // lives in the stream runtime's 4-token-block host authority, keyed by the table row this
    // checkpoint's KV address is bound to. Export that row's blocks for ceil(frontier/4) blocks
    // (the host tier is flushed block by block) and the matching index-plane slices. A missing
    // row / oversized block count leaves the vectors empty and the tier reader will decline.
    if (tier_ple_payload_enabled() && decoder->text_kv.qsa_stream_enabled()) {
        auto* stream = decoder->text_kv.qsa_stream_runtime();
        if (stream != nullptr && stream->enabled() && out.frontier != 0) {
            const std::int32_t row = text_kv_addresses->bound_row(address);
            const std::uint32_t blocks = (out.frontier + 3U) / 4U;
            if (std::getenv("NINFER_KVT_DEBUG") != nullptr) {
                std::fprintf(stderr,
                             "[tier-stream-export] frontier=%u row=%d blocks=%u blocks_per_row=%lld\n",
                             out.frontier, row, blocks,
                             static_cast<long long>(stream->blocks_per_row()));
                std::fflush(stderr);
            }
            if (row >= 0 && blocks <= static_cast<std::uint32_t>(stream->blocks_per_row())) {
                const std::size_t kv_bytes = stream->checkpoint_row_kv_bytes(blocks);
                const std::size_t index_bytes = stream->checkpoint_row_index_bytes(blocks);
                if (kv_bytes != 0) {
                    out.qsa_stream_kv.resize(kv_bytes);
                    stream->copy_checkpoint_row_kv_to(static_cast<std::uint32_t>(row), blocks,
                                                      out.qsa_stream_kv.data());
                    out.qsa_stream_index.resize(index_bytes);
                    stream->copy_checkpoint_row_index_to(static_cast<std::uint32_t>(row), blocks,
                                                         out.qsa_stream_index.data(),
                                                         device.transfer_stream);
                    if (cudaStreamSynchronize(device.transfer_stream) != cudaSuccess) {
                        out.qsa_stream_kv.clear();
                        out.qsa_stream_index.clear();
                        return std::nullopt;
                    }
                    out.qsa_stream_blocks = blocks;
                    out.qsa_stream_source_row = static_cast<std::uint32_t>(row);
                }
            }
        }
    }
    return out;
}

CheckpointTierGeometry ProgramImpl::checkpoint_geometry() const {
    CheckpointTierGeometry out;
    // Same stride export_checkpoint reports per page. Asking the layout rather than a model constant
    // is what keeps the transport and the pages from disagreeing.
    if (text_kv_pages && host_kv_extents) {
        const HostKVPageLayout& layout = host_kv_extents->page_layout(*text_kv_pages);
        out.page_bytes  = layout.page_stride;
        out.page_tokens = static_cast<std::int64_t>(layout.geometry.page_tokens);
    }
    // The format tag travels with the sizes so a cache key can name it. KVDtype is declared to mirror
    // KvCacheStorage number for number (checkpoint_fingerprint.h), which is the only reason the cast
    // below is a translation rather than a guess; unknown values stay unknown at the far end.
    out.kv_dtype_tag = static_cast<std::uint32_t>(kv_storage);
    // The paged layout always carries a K and a V vector; a fused layout would report 1 here when one
    // exists.
    out.kv_planes = 2;
    if (state_store) { out.state_image_bytes = state_store->image_bytes(); }
    return out;
}

CheckpointPoolHeadroom ProgramImpl::checkpoint_pool_headroom() const {
    if (!text_kv_pages) { return {}; }
    // Read, never cached: the point of the number is that it changes with every request.
    const DeviceKVPagePool& pool = text_kv_pages->physical_pool();
    return CheckpointPoolHeadroom{.capacity_pages  = pool.capacity_pages(),
                                  .available_pages = pool.available_pages()};
}

} // namespace ninfer::models::text_arch::detail
