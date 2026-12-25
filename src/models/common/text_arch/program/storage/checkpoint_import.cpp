// Restoring a checkpoint: KV pages and state image into one record.
//
// The two halves are imported by different code paths because they live in different stores, but
// they become a checkpoint together or not at all: a record holding KV without its state resumes
// from a state that never existed, which is exactly the trap this whole item exists to avoid.
//
// Order: state first, then KV pages, then the record. The state import validates the fingerprint and
// can refuse cheaply; doing it before allocating pages means a mismatched payload costs nothing.
//
// What this deliberately does not do: build a PrefixShortlistKey. An imported checkpoint is
// addressable by handle and can be exported and read, but prefix lookup will not find it until a
// caller supplies the sequence digests -- those come from the token stream at restore time, not from
// the bytes. Stated here rather than left as a surprise later.

#include "core/checkpoint_fingerprint.h"
#include "core/lmcache_spec_records.h"
#include "core/state_image_shards.h"
#include "models/common/text_arch/program/program_impl.h"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "models/common/text_arch/state/qsa_stream_runtime.h"
#include "ops/loop/loop_adapter.hpp"

namespace ninfer::models::text_arch::detail {
namespace {

// A cache and the third tier store the image as one blob (neither has a reason to shard it), while
// the import path joins self-describing shards and refuses anything without a header. Splitting here
// keeps that requirement local: the caller hands over what it has, and the format it has to be in
// stays a property of this path rather than something every producer must know. A shard that already
// carries a header also arrives as one element; split() refusing it is the signal to pass it through
// untouched rather than a failure.
std::vector<std::string> with_shard_headers(
    const ninfer::core::fingerprint::CheckpointFingerprint& want,
    const std::vector<std::string>& shards) {
    std::vector<std::string> split = shards;
    if (split.size() == 1 && !split[0].empty()) {
        ninfer::core::state_shards::RegionSizes sizes;
        sizes.conv_bytes  = want.state_conv_bytes;
        sizes.layer_bytes = want.state_layer_bytes;
        sizes.layers      = want.state_layers;
        const std::uint64_t covered = sizes.conv_bytes + sizes.layer_bytes * sizes.layers;
        sizes.tail_bytes = want.state_image_bytes > covered ? want.state_image_bytes - covered : 0;
        const auto parts = ninfer::core::state_shards::split(split[0], sizes, 6ull * 1024 * 1024);
        if (parts.ok) { split = parts.shards; }
    }
    return split;
}

} // namespace

std::optional<TierSource> ProgramImpl::import_checkpoint_source_current_layout(
    const CheckpointExport& kv, const std::vector<std::string>& state_shards, std::string* error,
    bool pin_pages) {
    ninfer::core::fingerprint::CheckpointFingerprint want;
    host_state_fingerprint(want);
    std::string local;
    auto source = import_checkpoint_source(kv, with_shard_headers(want, state_shards), want, local,
                                           pin_pages);
    if (!source && error != nullptr) { *error = std::move(local); }
    return source;
}

std::optional<CheckpointHandle> ProgramImpl::import_checkpoint_current_layout(
    const CheckpointExport& kv, const std::vector<std::string>& state_shards,
    std::shared_ptr<const PreparedCaptureBacking> identity, const PrefixShortlistKey* key,
    std::string* error, bool pin_pages, const CheckpointStateExport* sidecar,
    runtime::CheckpointRole role) {
    // Same rule the disk tier states for itself in `tier_open`: a record that arrived as bytes
    // carries the main KV run and the state image, never the draft/backend KV. Restoring it under a
    // speculative backend is allowed by default because that backend only proposes -- the target
    // verifies every token, so the missing draft prefix costs acceptance at worst. Measured, with
    // identical greedy output: MTP 35.2% cold vs 35.5% restored, DFlash2 24.5% both. The switch and
    // its opt-out live in core/lmcache_spec_records.h.
    if (speculative_backend != SpeculativeBackend::None &&
        !ninfer::core::lmcache_accepts_spec_records()) {
        if (error != nullptr) {
            *error = speculative_backend == SpeculativeBackend::Mtp
                         ? "a checkpoint-cache record carries no MTP draft KV; this engine runs MTP"
                         : "a checkpoint-cache record carries no draft/backend KV; this engine runs "
                           "a speculative backend";
        }
        return std::nullopt;
    }
    std::string why;
    auto source = import_checkpoint_source_current_layout(kv, state_shards, &why, pin_pages);
    if (!source) {
        if (error != nullptr) { *error = std::move(why); }
        return std::nullopt;
    }
    // Q54 LMCache sidecars: the image and pages are brand new here, so PLE/QSA state that was
    // outside StateImage/KV has to travel with the record (a local reuse keeps its lane slot and
    // needs none of this). A model that needs a sidecar refuses a record without it instead of
    // binding with stale PLE/QSA state.
    const bool need_ple = ple != nullptr && ple->present();
    if (need_ple && (sidecar == nullptr || !sidecar->ple || !sidecar->ple->valid)) {
        discard_tier_source(*source);
        if (error != nullptr) { *error = "a PLE model's cache record carries no PLE sidecar"; }
        return std::nullopt;
    }
    if (sidecar != nullptr) {
        if (sidecar->ple) { source->ple = sidecar->ple; }
        source->qsa_tail = sidecar->qsa_tail;
    }
    const std::size_t qsa_tail_bytes = decoder->text_kv.qsa_tail_slot_bytes();
    if (qsa_tail_bytes != 0 && source->qsa_tail.size() != qsa_tail_bytes) {
        discard_tier_source(*source);
        if (error != nullptr) {
            *error = "cache record QSA tail size does not match this model's state slot";
        }
        return std::nullopt;
    }
    if (qsa_tail_bytes == 0 && !source->qsa_tail.empty()) {
        discard_tier_source(*source);
        if (error != nullptr) { *error = "cache record carries a QSA tail for a model without one"; }
        return std::nullopt;
    }
    const std::size_t qsa_index_page_bytes = decoder->text_kv.qsa_index_page_bytes();
    if (qsa_index_page_bytes != 0) {
        if (kv.qsa_index_pages != kv.page_count ||
            kv.qsa_index.size() != qsa_index_page_bytes * static_cast<std::size_t>(kv.page_count)) {
            discard_tier_source(*source);
            if (error != nullptr) {
                *error = "cache record QSA index planes do not match its page run";
            }
            return std::nullopt;
        }
        // The imported pages are new physical pages: the page-major index planes travel in logical
        // page order and have to be written to the physical page each logical page landed on.
        std::vector<std::int32_t> physical;
        physical.reserve(kv.page_count);
        for (std::uint32_t index = 0; index < kv.page_count; ++index) {
            const auto logical = text_kv_addresses->logical_page(*source->text, index);
            physical.push_back(text_kv_pages->physical_pool().page_index(
                text_kv_pages->physical(logical)));
        }
        decoder->text_kv.copy_qsa_index_pages_from(physical, kv.qsa_index.data(),
                                                  device.transfer_stream);
        if (cudaStreamSynchronize(device.transfer_stream) != cudaSuccess) {
            discard_tier_source(*source);
            if (error != nullptr) { *error = "QSA index restore copy failed"; }
            return std::nullopt;
        }
    } else if (!kv.qsa_index.empty() || kv.qsa_index_pages != 0) {
        discard_tier_source(*source);
        if (error != nullptr) { *error = "cache record carries QSA index for a model without it"; }
        return std::nullopt;
    }
    auto* qsa_stream = decoder->text_kv.qsa_stream_runtime();
    const bool stream_model = qsa_stream != nullptr && qsa_stream->enabled();
    if (stream_model) {
        const std::uint32_t blocks = (kv.frontier + 3U) / 4U;
        if (kv.qsa_stream_blocks != blocks ||
            kv.qsa_stream_kv.size() != qsa_stream->checkpoint_row_kv_bytes(blocks) ||
            kv.qsa_stream_index.size() != qsa_stream->checkpoint_row_index_bytes(blocks) ||
            kv.qsa_stream_source_row >= qsa_stream->table_rows()) {
            discard_tier_source(*source);
            if (error != nullptr) {
                char detail[320];
                std::snprintf(detail, sizeof detail,
                              "cache record streamed-QSA blocks do not match its frontier "
                              "(frontier=%u blocks=%u want=%u kv=%zu want=%zu index=%zu want=%zu "
                              "row=%u rows=%llu)",
                              kv.frontier, kv.qsa_stream_blocks, blocks, kv.qsa_stream_kv.size(),
                              qsa_stream->checkpoint_row_kv_bytes(blocks),
                              kv.qsa_stream_index.size(),
                              qsa_stream->checkpoint_row_index_bytes(blocks),
                              kv.qsa_stream_source_row,
                              static_cast<unsigned long long>(qsa_stream->table_rows()));
                *error = detail;
            }
            return std::nullopt;
        }
        source->qsa_stream_kv = kv.qsa_stream_kv;
        source->qsa_stream_index = kv.qsa_stream_index;
        source->qsa_stream_blocks = kv.qsa_stream_blocks;
        source->qsa_stream_source_row = kv.qsa_stream_source_row;
    } else if (kv.qsa_stream_blocks != 0 || !kv.qsa_stream_kv.empty() ||
               !kv.qsa_stream_index.empty()) {
        discard_tier_source(*source);
        if (error != nullptr) {
            *error = "cache record carries streamed-QSA blocks for a non-streamed cache";
        }
        return std::nullopt;
    }
    if (!kv.loop_kv_bytes.empty()) {
        const auto& loop = ninfer::loop::loop_adapter();
        const std::size_t passes = kv.loop_kv_bytes.size();
        if (!loop.loaded() || loop.active_passes < 2 ||
            static_cast<std::size_t>(loop.active_passes) != passes + 1U) {
            discard_tier_source(*source);
            if (error != nullptr) {
                *error = "cache record loop pass count does not match the loaded loop adapter";
            }
            return std::nullopt;
        }
        if (!kv.loop_state || kv.loop_state->passes.size() != passes ||
            kv.loop_state->qsa_tails.size() != passes) {
            discard_tier_source(*source);
            if (error != nullptr) { *error = "cache record loop sidecar is incomplete"; }
            return std::nullopt;
        }
        const std::size_t image_bytes = state_images->host_layout().image_bytes;
        for (std::size_t pass = 0; pass < passes; ++pass) {
            if (kv.loop_state->passes[pass].size() != image_bytes ||
                kv.loop_state->qsa_tails[pass].size() != qsa_tail_bytes) {
                discard_tier_source(*source);
                if (error != nullptr) {
                    *error = "cache record extra StateImage/QSA tail size does not match this model";
                }
                return std::nullopt;
            }
        }
        if (stream_model) {
            const std::uint32_t blocks = (kv.frontier + 3U) / 4U;
            if (!kv.qsa_stream_rows || kv.qsa_stream_rows->blocks != blocks ||
                kv.qsa_stream_rows->kv.size() != passes + 1U ||
                kv.qsa_stream_rows->index.size() != passes + 1U) {
                discard_tier_source(*source);
                if (error != nullptr) { *error = "cache record loop streamed-QSA rows are missing"; }
                return std::nullopt;
            }
            for (std::size_t pass = 0; pass < passes + 1U; ++pass) {
                if (kv.qsa_stream_rows->kv[pass].size() !=
                        qsa_stream->checkpoint_row_kv_bytes(blocks) ||
                    kv.qsa_stream_rows->index[pass].size() !=
                        qsa_stream->checkpoint_row_index_bytes(blocks)) {
                    discard_tier_source(*source);
                    if (error != nullptr) {
                        *error = "cache record loop streamed-QSA row size does not match this model";
                    }
                    return std::nullopt;
                }
            }
        } else if (kv.qsa_stream_rows) {
            discard_tier_source(*source);
            if (error != nullptr) {
                *error = "cache record carries loop streamed-QSA rows for a non-streamed cache";
            }
            return std::nullopt;
        }
        source->qsa_stream_rows = kv.qsa_stream_rows;
        source->loop_state      = kv.loop_state;
    }
    auto adopted =
        adopt_checkpoint_source(std::move(*source), std::move(identity), key, why, role);
    if (!adopted && error != nullptr) { *error = std::move(why); }
    return adopted;
}

std::optional<TierSource> ProgramImpl::import_checkpoint_source(
    const CheckpointExport& kv, const std::vector<std::string>& state_shards,
    const ninfer::core::fingerprint::CheckpointFingerprint& want, std::string& error,
    bool pin_pages) {
    error.clear();
    if (!text_kv_pages || !text_kv_addresses || !host_kv_extents) {
        error = "no KV storage in this program";
        return std::nullopt;
    }
    if (kv.page_count == 0 || kv.page_bytes == 0) {
        error = "checkpoint export carries no pages";
        return std::nullopt;
    }
    // Two shapes of the same record: bytes in hand, or a producer that writes them on demand. The
    // checks below are about the SHAPE, so they are stated once for both -- a streamed record states
    // its page count instead of dividing a byte vector.
    const bool streamed = static_cast<bool>(kv.fill);
    if (std::getenv("NINFER_KVT_DEBUG") != nullptr) {
        std::fprintf(stderr, "[kvt] import: streamed=%d pages=%u bytes=%zu fill=%d\n",
                     streamed ? 1 : 0, kv.page_count, kv.kv_bytes.size(), kv.fill ? 1 : 0);
        std::fflush(stderr);
    }
    if (streamed && kv.page_count == 0) {
        error = "a streamed checkpoint must state its page count";
        return std::nullopt;
    }
    if (!streamed &&
        kv.kv_bytes.size() != kv.page_bytes * static_cast<std::size_t>(kv.page_count)) {
        error = "KV bytes do not match page_count x page_bytes";
        return std::nullopt;
    }

    // Coverage and pages have to describe the same amount of text. A record whose frontier says 384
    // while its payload holds 8 pages would commit an address whose pages and coverage disagree --
    // that is wrong KV, not a miss, and nothing downstream would notice.
    //
    // The rule is "exactly enough pages for the coverage", not "pages x tokens == coverage": the
    // engine's own export is routinely NOT page aligned (a capture at 467 tokens holds 8 pages, the
    // last one partly filled), so demanding an exact product refuses records this engine produced.
    const auto geometry = checkpoint_geometry();
    const auto page_tokens = static_cast<std::uint64_t>(geometry.page_tokens);
    if (page_tokens > 0) {
        const std::uint64_t needed =
            (static_cast<std::uint64_t>(kv.frontier) + page_tokens - 1) / page_tokens;
        if (needed != kv.page_count) {
            if (error.empty()) {
                error = "frontier " + std::to_string(kv.frontier) + " needs " +
                        std::to_string(needed) + " page(s) of " + std::to_string(page_tokens) +
                        " token(s); the payload holds " + std::to_string(kv.page_count);
            }
            return std::nullopt;
        }
    }

    // Loop adapter (T>=2) record: kv.loop_kv_bytes carries the pass>=1 KV runs (same page
    // geometry as the main run) and kv.loop_state carries the extra StateImage bytes + QSA tails.
    // Validate the shape against the loaded adapter before anything is allocated.
    {
        const std::size_t loop_passes = kv.loop_kv_bytes.size();
        if (loop_passes != 0) {
            const auto& loop = ninfer::loop::loop_adapter();
            if (!loop.loaded() || loop.active_passes < 2 ||
                static_cast<std::size_t>(loop.active_passes) != loop_passes + 1U) {
                error = "loop checkpoint carries a different pass count than the loaded loop adapter";
                return std::nullopt;
            }
            for (const auto& run : kv.loop_kv_bytes) {
                if (run.size() != kv.page_bytes * static_cast<std::size_t>(kv.page_count)) {
                    error = "loop pass KV bytes do not match page_count x page_bytes";
                    return std::nullopt;
                }
            }
            if (!kv.loop_state || kv.loop_state->passes.size() != loop_passes ||
                kv.loop_state->qsa_tails.size() != loop_passes) {
                error = "loop checkpoint has no matching extra StateImage/QSA sidecar";
                return std::nullopt;
            }
        } else if (kv.loop_state || kv.qsa_stream_rows) {
            error = "loop sidecar without per-pass KV runs";
            return std::nullopt;
        }
    }

    // 1. State first: it validates the fingerprint and refuses before anything is allocated.
    const auto state = import_state(state_shards, want, error);
    if (!state) { return std::nullopt; }
    // adopt_host_replica already left it CheckpointImmutable, and freeze() cannot help here:
    // it demands a Device slot, which a restored image does not have.
    //
    // No checkpoint reference is taken here, deliberately. A reference exists so a RECORD's image
    // survives as long as the record does; an import has no record yet, and the image is held by
    // this handle until someone either adopts it into one or hands it to a request.

    // 2. Device first, because a logical page is born in VRAM: can_pin_source() and
    //    can_pin_active_source() both require a Device replica, so a page without one can never be
    //    given a Host extent. Restoring straight into Host memory is not a path this store has.
    auto device_pages = text_kv_pages->physical_pool().reserve(kv.page_count);
    if (!device_pages) {
        // The state image was adopted first, so it is the one thing to give back here. Releasing it
        // returns the Host slot; leaving it behind would make the state pool shrink by one image per
        // failed import.
        (void)state_store->release(*state);
        error = "no free Device pages for the restored checkpoint";
        return std::nullopt;
    }
    std::vector<LogicalKVPageHandle> pages(kv.page_count);
    text_kv_pages->materialize(*device_pages, std::span<LogicalKVPageHandle>(pages));

    // 3. Write the bytes into a Host extent (now legal -- the pages have Device replicas), then
    //    copy them down. The Host copy stays as the demoted tier; without this the Device pages
    //    would be published but empty, and readers would take them as authoritative.
    // Declared out here so every later failure can give the extent back. Publishing is the point of
    // no return: after it the pages hold real bytes and both the extent and the page descriptors are
    // ours to release.
    std::optional<HostKVExtentCapability> published;
    {
        auto reservation = host_kv_extents->prepare(*text_kv_pages, pages);
        if (!reservation) {
            // A refusal here used to be one string, which cannot distinguish "the arena is full" from
            // "the policy said no". Both numbers are cheap and they are the reason this path fails.
            std::fprintf(stderr,
                         "[kvt] no Host extent: %u page(s) of %zu B, extents %u/%u occupied, "
                         "state image %llu B\n",
                         kv.page_count, host_kv_extents->page_layout(*text_kv_pages).page_stride,
                         host_kv_extents->occupied(), host_kv_extents->capacity(),
                         static_cast<unsigned long long>(want.state_image_bytes));
            std::fflush(stderr);
            // Nothing is published yet, so the pages are the only thing to give back. Releasing them
            // returns their Device leases too; without this a run of failed imports would drain the
            // page pool and the symptom would look like "allocation stopped working" much later.
            for (const LogicalKVPageHandle page : pages) { (void)text_kv_pages->release(page); }
            (void)state_store->release(*state);
            error = "no Host extent for the restored pages";
            return std::nullopt;
        }
        const auto view = host_kv_extents->writable_view(*reservation);
        const std::size_t expected = kv.page_bytes * static_cast<std::size_t>(kv.page_count);
        const std::size_t available =
            static_cast<std::size_t>(view.page_count()) * view.layout().page_stride;
        if (view.data() == nullptr || available < expected) {
            host_kv_extents->abort(*reservation);
            for (const LogicalKVPageHandle page : pages) { (void)text_kv_pages->release(page); }
            (void)state_store->release(*state);
            error = "Host extent is smaller than the restored payload";
            return std::nullopt;
        }
        if (kv.fill) {
            // The producer writes the extent itself. Same destination, same length, same failure
            // contract as the memcpy below -- the only difference is that the bytes were never held
            // anywhere else, which is the whole point at 2.5 GB.
            std::string fill_error;
            if (!kv.fill(std::span<std::byte>(view.data(), expected), &fill_error)) {
                host_kv_extents->abort(*reservation);
                for (const LogicalKVPageHandle page : pages) { (void)text_kv_pages->release(page); }
                (void)state_store->release(*state);
                error = fill_error.empty() ? "the checkpoint source could not fill the pages"
                                           : std::move(fill_error);
                return std::nullopt;
            }
        } else {
            std::memcpy(view.data(), kv.kv_bytes.data(), expected);
        }
        if (std::getenv("NINFER_KVT_DEBUG") != nullptr) {
            std::fprintf(stderr,
                         "[kvt-debug] import write view=%p first=%02x last=%02x expected=%zu "
                         "stride=%zu pages=%u\n",
                         static_cast<const void*>(view.data()),
                         static_cast<unsigned>(view.data()[0]),
                         static_cast<unsigned>(view.data()[expected - 1]), expected,
                         host_kv_extents->page_layout(*text_kv_pages).page_stride, kv.page_count);
            std::fflush(stderr);
        }
        // No diagnostics here. There was a pair of fprintf calls printing the first byte before and
        // after publish while the byte-for-byte mismatch was being chased; they belong to that
        // investigation, not to every restore, and they printed payload bytes into the server log.
        published = host_kv_extents->publish(std::move(*reservation));
        if (std::getenv("NINFER_KVT_DEBUG") != nullptr) {
            const auto check = host_kv_extents->page_view(*text_kv_pages, pages.front());
            std::fprintf(stderr, "[kvt-debug] import publish: view=%d first=%02x\n",
                         check ? 1 : 0,
                         check && check->valid() ? static_cast<unsigned>(check->data()[0]) : 0u);
            std::fflush(stderr);
        }

        // The Device replicas reserved in step 2 exist but hold nothing: every byte went into the Host
        // extent. Two consequences, and they have to be fixed together:
        //
        //   * a request that extends this prefix forks it Device -> Device, so an empty replica keeps
        //     the copy and hands zeros forward, with nothing downstream noticing;
        //   * prepare_prefix_fork() also refuses the page, because materialize() leaves it a writer
        //     (writer_references == 1) and can_pin_source() requires 0.
        //
        // So the bytes are copied down here and the pages are then marked read-only. This is NOT the
        // eager copy that was tried before and left the Host extent reading as zeros: that one went
        // through the writable view, this one reads the published extent and only writes to Device.
        bool rollback_pending = false;
        for (const LogicalKVPageHandle page : pages) {
            const auto page_host = host_kv_extents->page_view(*text_kv_pages, page);
            if (!page_host || !page_host->valid()) {
                rollback_pending = true;
                break;
            }
            const std::array<DeviceKVPageHandle, 1> destination{text_kv_pages->physical(page)};
            (void)text_kv_pages->physical_pool().copy_from_host(*page_host, destination,
                                                                device.transfer_stream);
        }
        if (!rollback_pending &&
            cudaStreamSynchronize(device.transfer_stream) != cudaSuccess) {
            rollback_pending = true;
        }
        if (rollback_pending) {
            if (published) { (void)host_kv_extents->release(*published); }
            for (const LogicalKVPageHandle page : pages) { (void)text_kv_pages->release(page); }
            (void)state_store->release(*state);
            error = "could not fill the Device copies of the restored pages";
            return std::nullopt;
        }
    }
    if (std::getenv("NINFER_KVT_DEBUG") != nullptr) {
        const auto check = host_kv_extents->page_view(*text_kv_pages, pages.front());
        std::fprintf(stderr, "[kvt-debug] after device copy: view=%d first=%02x\n", check ? 1 : 0,
                     check && check->valid() ? static_cast<unsigned>(check->data()[0]) : 0u);
        std::fflush(stderr);
    }
    // From here on, a failure has to give back the published extent and the pages behind it. The
    // pages come with their Device leases, so one release per page covers both tiers.
    const auto rollback = [&]() {
        if (published) { (void)host_kv_extents->release(*published); }
        for (const LogicalKVPageHandle page : pages) { (void)text_kv_pages->release(page); }
        // The state image is the other half of the source and is still ours at this point.
        (void)state_store->release(*state);
    };

    // 4. Map them into a fresh inactive address.
    std::optional<KVAddressSpaceHandle> address = text_kv_addresses->create_inactive();
    if (!address) {
        rollback();
        error = "no free KV address space";
        return std::nullopt;
    }
    if (!text_kv_addresses->adopt_pages(*address, pages)) {
        (void)text_kv_addresses->release(*address);
        rollback();
        error = "could not map the restored pages";
        return std::nullopt;
    }
    // Commit the frontier and protect it. commit_frontier() is for active addresses only, so the
    // inactive twin does the same work here: it also fills each page's committed_columns, which
    // materialize() left at 0 -- without that the pages look empty to anything reading coverage, and
    // the protection below would refuse a frontier above zero.
    if (std::getenv("NINFER_KVT_DEBUG") != nullptr) {
        const auto check = host_kv_extents->page_view(*text_kv_pages, pages.front());
        std::fprintf(stderr, "[kvt-debug] before commit: view=%d first=%02x\n", check ? 1 : 0,
                     check && check->valid() ? static_cast<unsigned>(check->data()[0]) : 0u);
        std::fflush(stderr);
    }
    text_kv_addresses->commit_inactive_frontier(*address, kv.frontier);
    if (std::getenv("NINFER_KVT_DEBUG") != nullptr) {
        std::fprintf(stderr, "[kvt-debug] import adopt: addr_page0_is_first=%d host=%d\n",
                     text_kv_addresses->logical_page(*address, 0) == pages.front() ? 1 : 0,
                     text_kv_pages->host_resident(pages.front()) ? 1 : 0);
        std::fflush(stderr);
    }
    if (std::getenv("NINFER_KVT_DEBUG") != nullptr) {
        const auto check = host_kv_extents->page_view(*text_kv_pages, pages.front());
        std::fprintf(stderr, "[kvt-debug] after commit: view=%d first=%02x\n", check ? 1 : 0,
                     check && check->valid() ? static_cast<unsigned>(check->data()[0]) : 0u);
        std::fflush(stderr);
    }
    // port (sm_89): a record restored from the third tier is NOT protected here.
    //
    // The requirement exists so a checkpoint a request is still using cannot be evicted. For an
    // import it does the opposite of what the caller needs: it pins the pages, and the adopt path
    // moves or copies exactly those pages, so pinning turns "take this over" into "copy these and
    // find room", which the capacity account then refuses. The authoritative copy is on disk, so
    // there is nothing here worth protecting - if this one is evicted, load it again.
    if (pin_pages) { text_kv_addresses->set_checkpoint_requirement(*address, kv.frontier); }

    // Only now are the pages made read-only, and the order is not cosmetic: commit_coverage() above
    // requires writer_references == 1, while can_pin_source() -- what a later fork needs -- requires
    // 0. Clearing the flag before the commit made the import itself throw "committed coverage is not
    // monotonic"; clearing it after leaves these pages in the state a captured-then-demoted record
    // has, which is what the fork path expects.

    // port (sm_89): give back the creator's reference.
    //
    // materialize() sets references = 1 so the code that made the page can hand it on, and
    // adopt_pages() retains a second for the address. A page that is meant to live in exactly one
    // address has to end at 1: at 2, movable() refuses it, and every restore is priced as a copy
    // instead of a hand-over - which the capacity account then declines, so the request fails with
    // every resource reading zero. Measured before this: addr_refs=2 where 1 was required.
    //
    // Only on the unpinned path. A record that keeps its checkpoint requirement is one a request is
    // still using, and source_pins == 1 with references == 1 makes the release refuse by design.
    if (!pin_pages) {
        for (const LogicalKVPageHandle page : pages) {
            (void)text_kv_pages->release_reference(page, false);
        }
    }

    for (const LogicalKVPageHandle page : pages) {
        if (text_kv_pages->writer_references(page) != 0) {
            text_kv_pages->set_writer(page, false);
        }
    }

    if (std::getenv("NINFER_KVT_DEBUG") != nullptr) {
        const auto check = host_kv_extents->page_view(*text_kv_pages, pages.front());
        std::fprintf(stderr, "[kvt-debug] after refs/writer: view=%d first=%02x\n", check ? 1 : 0,
                     check && check->valid() ? static_cast<unsigned>(check->data()[0]) : 0u);
        std::fflush(stderr);
    }

    if (!pin_pages) {
        // port (sm_89): the readings the adopt path decides on, taken at the moment the source is
        // complete. Without them "the import cannot be taken over" is a guess about three counters.
        const auto tail_index = text_kv_addresses->page_count(*address) - 1U;
        const auto tail       = text_kv_addresses->logical_page(*address, tail_index);
        std::fprintf(stderr,
                     "[kvt] import refs: addr_refs=%u src_pins=%d truncate=%d state_refs=%u "
                     "state_pins=%d tail_page=%u/%u\n",
                     text_kv_pages->address_references(tail), text_kv_pages->source_pins(tail) ? 1 : 0,
                     text_kv_addresses->can_destructive_truncate_inactive(*address, kv.frontier, true)
                         ? 1
                         : 0,
                     state_store->checkpoint_references(*state),
                     state_store->source_pins(*state) ? 1 : 0, tail_index,
                     text_kv_addresses->page_count(*address));
        std::fflush(stderr);
    }

    // Loop adapter (T>=2): import the pass>=1 KV runs. Each is the same page geometry as the main
    // run and comes from kv.loop_kv_bytes. The steps mirror the main run above: reserve Device
    // pages -> Host extent -> publish -> Device copy -> inactive address -> adopt -> commit.
    std::vector<KVAddressSpaceHandle> loop_addresses;
    loop_addresses.reserve(kv.loop_kv_bytes.size());
    const auto fail_after_main = [&](std::string message) -> std::optional<TierSource> {
        TierSource partial;
        partial.text                   = *address;
        partial.state                  = *state;
        partial.loop_passes            = loop_addresses;
        partial.materialised_host_copy = true;
        discard_tier_source(partial);
        error = std::move(message);
        return std::nullopt;
    };
    for (const auto& run_bytes : kv.loop_kv_bytes) {
        auto device_run = text_kv_pages->physical_pool().reserve(kv.page_count);
        if (!device_run) {
            return fail_after_main("no free Device pages for a loop pass KV run");
        }
        std::vector<LogicalKVPageHandle> loop_pages(kv.page_count);
        text_kv_pages->materialize(*device_run, std::span<LogicalKVPageHandle>(loop_pages));
        const auto drop_extra_pages = [&]() {
            for (const LogicalKVPageHandle page : loop_pages) {
                (void)text_kv_pages->release(page);
            }
        };
        std::optional<HostKVExtentCapability> extra_published;
        {
            auto reservation = host_kv_extents->prepare(*text_kv_pages, loop_pages);
            if (!reservation) {
                drop_extra_pages();
                return fail_after_main("no Host extent for a loop pass KV run");
            }
            const auto view = host_kv_extents->writable_view(*reservation);
            const std::size_t expected = run_bytes.size();
            const std::size_t available =
                static_cast<std::size_t>(view.page_count()) * view.layout().page_stride;
            if (view.data() == nullptr || available < expected) {
                host_kv_extents->abort(*reservation);
                drop_extra_pages();
                return fail_after_main("Host extent is smaller than a loop pass KV run");
            }
            std::memcpy(view.data(), run_bytes.data(), expected);
            extra_published = host_kv_extents->publish(std::move(*reservation));
            if (!extra_published) {
                drop_extra_pages();
                return fail_after_main("could not publish a loop pass Host extent");
            }
            bool failed = false;
            for (const LogicalKVPageHandle page : loop_pages) {
                const auto page_host = host_kv_extents->page_view(*text_kv_pages, page);
                if (!page_host || !page_host->valid()) { failed = true; break; }
                const std::array<DeviceKVPageHandle, 1> destination{text_kv_pages->physical(page)};
                (void)text_kv_pages->physical_pool().copy_from_host(*page_host, destination,
                                                                    device.transfer_stream);
            }
            if (!failed && cudaStreamSynchronize(device.transfer_stream) != cudaSuccess) {
                failed = true;
            }
            if (failed) {
                (void)host_kv_extents->release(*extra_published);
                drop_extra_pages();
                return fail_after_main("could not fill the Device copies of a loop pass KV run");
            }
        }
        auto extra_address = text_kv_addresses->create_inactive();
        if (!extra_address) {
            (void)host_kv_extents->release(*extra_published);
            drop_extra_pages();
            return fail_after_main("no free KV address space for a loop pass");
        }
        if (!text_kv_addresses->adopt_pages(*extra_address, loop_pages)) {
            (void)text_kv_addresses->release(*extra_address);
            (void)host_kv_extents->release(*extra_published);
            drop_extra_pages();
            return fail_after_main("could not map a loop pass KV run");
        }
        text_kv_addresses->commit_inactive_frontier(*extra_address, kv.frontier);
        if (pin_pages) {
            text_kv_addresses->set_checkpoint_requirement(*extra_address, kv.frontier);
        } else {
            for (const LogicalKVPageHandle page : loop_pages) {
                (void)text_kv_pages->release_reference(page, false);
            }
        }
        for (const LogicalKVPageHandle page : loop_pages) {
            if (text_kv_pages->writer_references(page) != 0) {
                text_kv_pages->set_writer(page, false);
            }
        }
        loop_addresses.push_back(*extra_address);
    }

    if (std::getenv("NINFER_TIER_HASH_PROBE") != nullptr && !loop_addresses.empty()) {
        std::uint64_t hash = 1469598103934665603ULL;
        bool read_ok = true;
        for (const auto loop_address : loop_addresses) {
            for (std::uint32_t index = 0; index < kv.page_count && read_ok; ++index) {
                const auto page = text_kv_addresses->logical_page(loop_address, index);
                const auto view = host_kv_extents->page_view(*text_kv_pages, page);
                if (!view || !view->valid()) { read_ok = false; break; }
                for (const auto byte : std::span<const std::byte>(view->data(), kv.page_bytes)) {
                    hash ^= static_cast<unsigned char>(byte);
                    hash *= 1099511628211ULL;
                }
            }
        }
        std::fprintf(stderr, "[tier-loop-hash] import passes=%zu kv=%016llx read=%d\n",
                     loop_addresses.size(), static_cast<unsigned long long>(hash),
                     read_ok ? 1 : 0);
        std::fflush(stderr);
    }

    // Both halves leave in one struct. Nothing is attached to a record, nothing is pinned, and no
    // handle is retained twice: the caller either adopts this into a record (which takes the
    // reference) or hands it to a request (which takes the ownership).
    TierSource source;
    source.loop_passes            = std::move(loop_addresses);
    source.qsa_stream_rows        = kv.qsa_stream_rows;
    source.loop_state             = kv.loop_state;
    source.text                   = *address;
    source.frontier               = kv.frontier;
    source.state                  = *state;
    source.materialised_host_copy = true;
    return source;
}

std::optional<CheckpointHandle> ProgramImpl::adopt_checkpoint_source(
    TierSource&& source, std::shared_ptr<const PreparedCaptureBacking> identity,
    const PrefixShortlistKey* key, std::string& error, runtime::CheckpointRole role) {
    // 5. The record. Everything below has both halves in hand, so the only failure left is a full
    //    slot pool -- and one call gives them back rather than each branch repeating the unwind.
    const auto handle = reserve_checkpoint();
    if (!handle) {
        discard_tier_source(source);
        error = "no free checkpoint slot";
        return std::nullopt;
    }
    // A record owns its image through a checkpoint reference; the import carried none because no
    // record existed. Taken here, after the slot exists, so a refused adoption never leaves one.
    state_store->retain_checkpoint_reference(*source.state);
    auto history  = std::make_shared<KVHistory>();
    history->text = *source.text;
    // The record's address goes back when the last holder of the history does. Without this an
    // imported record releases its state image but leaves its address run allocated, which is a
    // slow leak that reads as "the page pool shrank for no reason".
    history->owner = this;
    history->loop_passes = std::move(source.loop_passes);
    if (source.backend) { history->backend = *source.backend; }
    // Identity and key come from the request that is restoring this prefix. Without them the record
    // is readable but checkpoint_matches() will never accept it -- the comparison is on token
    // content, not on bytes, so nothing about the payload can substitute for them.
    checkpoints[handle->index].value =
        CheckpointState{.kv       = std::move(history),
                        .role     = role,
                        .state    = *source.state,
                        .identity = std::move(identity),
                        .key      = key != nullptr ? *key : PrefixShortlistKey{},
                        .frontier = source.frontier,
                        .ple      = source.ple,
                        .qsa_tail = std::move(source.qsa_tail),
                        .qsa_stream_kv = std::move(source.qsa_stream_kv),
                        .qsa_stream_index = std::move(source.qsa_stream_index),
                        .qsa_stream_blocks = source.qsa_stream_blocks,
                        .qsa_stream_source_row = source.qsa_stream_source_row,
                        .local_qsa_stream = std::move(source.qsa_stream_rows),
                        .local_loop_state = std::move(source.loop_state)};
    checkpoints[handle->index].reserved = false;
    source.text.reset();
    source.state.reset();
    source.ple.reset();
    source.materialised_host_copy = false;
    return handle;
}

void ProgramImpl::discard_tier_source(TierSource& source) noexcept {
    // Give back exactly what the import took, in the reverse of the order it took it, and only what
    // is still here: each field is cleared as it is released, so a second call is a no-op and the
    // transaction abort and the pre-transaction guard cannot both release the same page run.
    try {
        if (source.text) {
            // A pinned run protects a checkpoint a request may still be using. A discard is the one
            // caller that knows nothing else will, so the pin goes first -- otherwise the release
            // below refuses and this terminates.
            text_kv_addresses->set_checkpoint_requirement(*source.text, 0);
            if (!text_kv_addresses->release_after_deactivate(*source.text)) { std::terminate(); }
            source.text.reset();
        }
        if (source.backend) {
            backend_kv_addresses->set_checkpoint_requirement(*source.backend, 0);
            if (!backend_kv_addresses->release_after_deactivate(*source.backend)) {
                std::terminate();
            }
            source.backend.reset();
        }
        // Loop pass>=1 KV runs are owned exactly like the main text run: release every remaining
        // one and clear the vector so a second discard is a no-op.
        for (auto& handle : source.loop_passes) {
            if (!text_kv_addresses->valid(handle)) { continue; }
            text_kv_addresses->set_checkpoint_requirement(handle, 0);
            if (!text_kv_addresses->release_after_deactivate(handle)) { std::terminate(); }
        }
        source.loop_passes.clear();
        source.qsa_stream_rows.reset();
        source.loop_state.reset();
        if (source.materialised_host_copy && host_kv_extents) {
            // The pages are unreferenced now, and a Host extent only goes back when every page in it
            // does. A source that never became a record has no history to run this on its way out.
            (void)host_kv_extents->release_unreferenced();
            source.materialised_host_copy = false;
        }
        if (source.state) {
            if (!state_store->release(*source.state)) { std::terminate(); }
            source.state.reset();
        }
    } catch (...) { std::terminate(); }
}

std::optional<CheckpointHandle> ProgramImpl::import_checkpoint(
    const CheckpointExport& kv, const std::vector<std::string>& state_shards,
    const ninfer::core::fingerprint::CheckpointFingerprint& want, std::string& error,
    std::shared_ptr<const PreparedCaptureBacking> identity, const PrefixShortlistKey* key,
    bool pin_pages) {
    auto source = import_checkpoint_source(kv, state_shards, want, error, pin_pages);
    if (!source) { return std::nullopt; }
    return adopt_checkpoint_source(std::move(*source), std::move(identity), key, error);
}

// Diagnostic entry point, kept out of the dump hook so that hook stays one call long. Importing a
// checkpoint's own export and comparing the bytes back is the cheapest way to prove that
// create_host_backed_page, adopt_pages, import_state and import_checkpoint agree with the export.
void ProgramImpl::verify_import_round_trip(CheckpointHandle handle) {
    const auto source = export_checkpoint(handle);
    const auto source_state = export_state(handle);
    if (!source || !source_state) {
        std::fprintf(stderr, "[ckpt] import check: nothing to export\n");
        return;
    }

    ninfer::core::fingerprint::CheckpointFingerprint print;
    host_state_fingerprint(print);
    ninfer::core::state_shards::RegionSizes sizes;
    sizes.conv_bytes  = print.state_conv_bytes;
    sizes.layer_bytes = print.state_layer_bytes;
    sizes.layers      = print.state_layers;
    const std::uint64_t covered = sizes.conv_bytes + sizes.layer_bytes * sizes.layers;
    sizes.tail_bytes = print.state_image_bytes > covered ? print.state_image_bytes - covered : 0;

    const std::string image(reinterpret_cast<const char*>(source_state->bytes.data()),
                            source_state->bytes.size());
    const auto split = ninfer::core::state_shards::split(image, sizes, 6ull * 1024 * 1024);
    if (!split.ok) {
        std::fprintf(stderr, "[ckpt] import check: split failed: %s\n", split.error.c_str());
        return;
    }

    std::string why;
    const auto started = std::chrono::steady_clock::now();
    const auto imported = import_checkpoint(*source, split.shards, print, why);
    const double import_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
    if (imported) {
        std::fprintf(stderr, "[ckpt] import check: import took %.2f ms for %u pages + %zu B state\n",
                     import_ms, source->page_count, source_state->bytes.size());
    }
    if (!imported) {
        std::fprintf(stderr, "[ckpt] import check: REFUSED %s\n", why.c_str());
        return;
    }
    const auto again = export_checkpoint(*imported);
    if (!again) {
        // One of two things refuses the export; say which rather than guessing.
        const bool slot_valid = valid_checkpoint(*imported);
        std::uint32_t pages = 0;
        bool address_valid = false;
        if (slot_valid) {
            const CheckpointState& record = checkpoint(*imported);
            if (record.kv && text_kv_addresses->valid(record.kv->text)) {
                address_valid = true;
                pages = text_kv_addresses->page_count(record.kv->text);
            }
        }
        std::fprintf(stderr,
                     "[ckpt] import check: export refused (slot_valid=%d, address_valid=%d, "
                     "pages=%u)\n",
                     slot_valid ? 1 : 0, address_valid ? 1 : 0, pages);
        if (address_valid) {
            const CheckpointState& record = checkpoint(*imported);
            const std::size_t stride =
                host_kv_extents->page_layout(*text_kv_pages).page_stride;
            std::size_t dev = 0;
            std::size_t host = 0;
            std::size_t spilled = 0;
            for (std::uint32_t i = 0; i < pages; ++i) {
                const LogicalKVPageHandle page =
                    text_kv_addresses->logical_page(record.kv->text, i);
                if (text_kv_pages->device_resident(page)) { ++dev; }
                if (text_kv_pages->host_resident(page)) { ++host; }
                if (text_kv_pages->spilled(page)) { ++spilled; }
            }
            std::fprintf(stderr,
                         "[ckpt] import check: stride=%zu device=%zu host=%zu spilled=%zu of %u\n",
                         stride, dev, host, spilled, pages);
        }
    }
    // Page by page, then byte by byte: "the bytes differ" is not actionable, but "page 0 differs at
    // byte 0" points at the copy, and "page 3 differs at byte 0" points at ordering or offsets.
    bool same = again.has_value() && again->kv_bytes.size() == source->kv_bytes.size() &&
                again->frontier == source->frontier;
    if (same) {
        for (std::uint32_t page = 0; page < source->page_count; ++page) {
            const std::size_t base = static_cast<std::size_t>(page) * source->page_bytes;
            if (std::memcmp(again->kv_bytes.data() + base, source->kv_bytes.data() + base,
                            source->page_bytes) == 0) {
                continue;
            }
            std::size_t offset = 0;
            while (offset < source->page_bytes &&
                   again->kv_bytes[base + offset] == source->kv_bytes[base + offset]) {
                ++offset;
            }
            std::fprintf(stderr,
                         "[ckpt] import check: first difference page %u, byte %zu of %zu "
                         "(0x%02X vs 0x%02X)\n",
                         page, offset, source->page_bytes,
                         static_cast<unsigned>(again->kv_bytes[base + offset]),
                         static_cast<unsigned>(source->kv_bytes[base + offset]));
            same = false;
            break;
        }
    }
    std::fprintf(stderr, "[ckpt] import check: %s (%u pages, %zu B)\n",
                 same ? "KV round-trip OK" : "KV MISMATCH",
                 again ? again->page_count : 0u,
                 again ? again->kv_bytes.size() : 0);
}

// Forces the one failure that is easy to provoke and expensive to leak: the state image imports,
// then the Device reservation cannot be satisfied. A payload asking for the whole page pool is the
// cheapest way to guarantee that -- the pool always has something in use by the time a checkpoint
// exists.
void ProgramImpl::verify_import_rollback(CheckpointHandle handle) {
    const auto source = export_checkpoint(handle);
    const auto source_state = export_state(handle);
    if (!source || !source_state) {
        std::fprintf(stderr, "[ckpt] rollback check: nothing to export\n");
        return;
    }

    ninfer::core::fingerprint::CheckpointFingerprint print;
    host_state_fingerprint(print);
    ninfer::core::state_shards::RegionSizes sizes;
    sizes.conv_bytes  = print.state_conv_bytes;
    sizes.layer_bytes = print.state_layer_bytes;
    sizes.layers      = print.state_layers;
    const std::uint64_t covered = sizes.conv_bytes + sizes.layer_bytes * sizes.layers;
    sizes.tail_bytes = print.state_image_bytes > covered ? print.state_image_bytes - covered : 0;

    const std::string image(reinterpret_cast<const char*>(source_state->bytes.data()),
                            source_state->bytes.size());
    const auto split = ninfer::core::state_shards::split(image, sizes, 6ull * 1024 * 1024);
    if (!split.ok) {
        std::fprintf(stderr, "[ckpt] rollback check: split failed: %s\n", split.error.c_str());
        return;
    }

    CheckpointExport oversize;
    oversize.frontier   = source->frontier;
    oversize.page_bytes = source->page_bytes;
    oversize.page_count = text_kv_pages->physical_pool().capacity_pages();
    oversize.kv_bytes.assign(oversize.page_bytes * oversize.page_count, std::byte{0});

    const std::uint32_t state_before = host_state_images ? host_state_images->occupied() : 0;
    const std::uint32_t pages_before = text_kv_pages->occupied();
    const std::uint32_t devices_before =
        text_kv_pages->physical_pool().capacity_pages() - pages_before;

    std::string why;
    const auto refused = import_checkpoint(oversize, split.shards, print, why);

    const std::uint32_t state_after = host_state_images ? host_state_images->occupied() : 0;
    const std::uint32_t pages_after = text_kv_pages->occupied();
    const bool clean = refused == std::nullopt && state_after == state_before &&
                       pages_after == pages_before;
    std::fprintf(stderr,
                 "[ckpt] rollback check: %s (refused=%d: %s; state %u->%u, pages %u->%u, "
                 "free device before=%u)\n",
                 clean ? "CLEAN" : "LEAKED", refused ? 0 : 1, why.c_str(), state_before, state_after,
                 pages_before, pages_after, devices_before);
}
} // namespace ninfer::models::text_arch::detail
