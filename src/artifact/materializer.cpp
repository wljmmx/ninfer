#include "artifact/materializer.h"

#include "artifact/file_io.h"
#include "artifact/framing.h"
#include "artifact/reader.h"
#include "core/device_scope.h"
#include "core/q8_0_transcode.h"
#include "core/startup.h"
#include "core/transfer.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <bit>
#include <chrono>
#include <cmath>
#include <limits>
#include <string>
#include <tuple>

namespace ninfer::artifact {
namespace {

constexpr std::size_t kSlotBytes        = 64ULL * 1024 * 1024;
constexpr std::size_t kMaximumSlotCount = 4;

void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw ArtifactError(std::string(operation) + ": " + cudaGetErrorName(status) + ": " +
                            cudaGetErrorString(status));
    }
}

class Slot {
public:
    explicit Slot(std::size_t bytes) : buffer(bytes) {
        check_cuda(cudaEventCreateWithFlags(&event, cudaEventDisableTiming),
                   "create weight staging completion event");
    }

    ~Slot() {
        if (pending) { (void)cudaEventSynchronize(event); }
        if (event) { (void)cudaEventDestroy(event); }
    }

    void wait() {
        if (pending) {
            check_cuda(cudaEventSynchronize(event), "wait for weight staging transfer");
            pending = false;
        }
    }

    PinnedHostBuffer buffer;
    DirectReadState read;
    cudaEvent_t event = nullptr;
    bool pending      = false;
};

// Also covers failure between a queued copy and its event record. Destruct before slots.
struct TransferCompletion {
    cudaStream_t stream;
    bool pending = true;

    ~TransferCompletion() {
        if (pending) { (void)cudaStreamSynchronize(stream); }
    }

    void finish() {
        check_cuda(cudaStreamSynchronize(stream), "complete weight upload");
        pending = false;
    }
};

struct CopyRange {
    std::size_t file       = 0;
    std::uint64_t begin    = 0;
    std::uint64_t end      = 0;
    std::byte* destination = nullptr;
};

struct ReadSpan {
    std::size_t file    = 0;
    std::uint64_t begin = 0;
    std::uint64_t end   = 0;
};

// One FP32 word per declared divisor domain: a batched or stacked bank declares one per expert, so
// every word is checked here rather than only the first - a mixture with one bad expert would
// otherwise run that expert at a silent 1.0 multiplier.
std::vector<float> read_divisors(const Reader& reader, ObjectHandle handle,
                                 const WeightGeometry& geometry, std::span<const std::byte> host,
                                 MaterializationStats& stats) {
    std::vector<float> out;
    if (geometry.format != QType::NVFP4 || !geometry.divisor_count) { return out; }
    const auto bytes = checked_mul(geometry.divisor_count, 4, "weight divisor plane");
    if (bytes > std::numeric_limits<std::size_t>::max()) {
        throw ArtifactError("weight divisor plane exceeds size_t");
    }
    std::vector<std::byte> words(static_cast<std::size_t>(bytes));
    if (!host.empty()) {
        std::copy_n(host.data() + geometry.divisor_offset, words.size(), words.data());
    } else {
        const auto& object = reader.directory().tensor(handle);
        reader.read_into(checked_add(object.offset, geometry.divisor_offset, "weight divisor"),
                         words);
        stats.read_bytes = checked_add(stats.read_bytes, bytes, "read bytes");
    }
    out.reserve(static_cast<std::size_t>(geometry.divisor_count));
    for (std::uint64_t index = 0; index < geometry.divisor_count; ++index) {
        const auto value = std::bit_cast<float>(read_u32_le(words.data() + index * 4));
        if (!std::isfinite(value) || value <= 0) {
            throw ArtifactError(reader.directory().tensor(handle).id +
                                ": invalid NVFP4 weight divisor " + std::to_string(index) + " of " +
                                std::to_string(geometry.divisor_count));
        }
        out.push_back(value);
    }
    return out;
}

// The single scalar the native ABI carries, or zero when the parent holds a mixture of domains and
// no one value describes it; the per-expert array above is what a bank reads.
float scalar_divisor(const std::vector<float>& divisors) {
    return divisors.size() == 1 ? divisors.front() : 0.0F;
}

} // namespace

const WeightParent& MaterializedArtifact::device_parent(ObjectHandle handle) const {
    if (!has_device(handle)) { throw ArtifactError("object has no device weight backing"); }
    return *objects_[handle.index].device;
}

const WeightParent& MaterializedArtifact::host_parent(ObjectHandle handle) const {
    if (handle.index >= objects_.size() || !objects_[handle.index].host) {
        throw ArtifactError("object has no Host weight backing");
    }
    return *objects_[handle.index].host;
}

std::span<const std::byte> MaterializedArtifact::host_bytes(ObjectHandle handle) const {
    if (handle.index >= objects_.size() || objects_[handle.index].host_data.empty()) {
        throw ArtifactError("object has no retained Host bytes");
    }
    return objects_[handle.index].host_data;
}

bool MaterializedArtifact::has_device(ObjectHandle handle) const noexcept {
    return handle.index < objects_.size() && objects_[handle.index].device.has_value();
}

const WeightParent& MaterializedArtifact::streamed_parent(ObjectHandle handle) const {
    if (handle.index >= streamed_.size() || !streamed_[handle.index]) {
        throw ArtifactError("object has no streamed weight description");
    }
    return *streamed_[handle.index];
}

MaterializedArtifact materialize(const Reader& reader, MaterializationPlan&& plan,
                                 DeviceContext& device, const StartupObserver* startup_observer) {
    if (plan.source != &reader || plan.object_count != reader.directory().objects.size()) {
        throw ArtifactError("materialization plan belongs to another load session");
    }
    const StartupObserver no_observer;
    const auto& observer = startup_observer ? *startup_observer : no_observer;
    std::uint64_t total  = 0;
    for (const auto& placement : plan.device_objects) {
        total = checked_add(total, placement.bytes, "device payload bytes");
    }
    StartupPhaseScope phase(observer, StartupPhase::WeightsMaterialize, StartupProgressUnit::Bytes,
                            total);
    MaterializedArtifact out;
    out.objects_.resize(plan.object_count);
    out.cuda_ordinal_ = device.device;
    out.host_registrations_.resize(plan.object_count);
    out.streamed_.resize(plan.object_count);
    for (const auto& placement : plan.streamed_objects) {
        out.streamed_[placement.object.index] =
            WeightParent{placement.geometry, nullptr, 0.0F, Device::cpu(), {},
                         placement.object.index};
    }
    out.stats_.file_bytes            = reader.file_bytes();
    out.stats_.read_bytes            = plan.prior_read_bytes;
    out.stats_.owned_value_bytes     = plan.owned_value_bytes;
    out.stats_.device_capacity_bytes = plan.device_capacity_bytes;
    out.stats_.device_object_count   = plan.device_objects.size();
    out.stats_.host_object_count     = plan.host_objects.size();
    if (plan.device_capacity_bytes > std::numeric_limits<std::size_t>::max()) {
        throw ArtifactError("device backing exceeds size_t");
    }
    if (plan.device_capacity_bytes) {
        out.arena_ =
            std::make_unique<DeviceArena>(static_cast<std::size_t>(plan.device_capacity_bytes));
    }
    for (auto& placement : plan.host_objects) {
        reader.validate_object(placement.object);
        auto& storage = out.objects_.at(placement.object.index);
        if (!storage.host_data.empty()) { throw ArtifactError("duplicate Host placement"); }
        const auto& object = reader.directory().object(placement.object);
        if (placement.data.empty()) {
            placement.data = reader.read_object(placement.object);
            out.stats_.read_bytes =
                checked_add(out.stats_.read_bytes, placement.data.size(), "Host read bytes");
        }
        if (placement.data.size() != object_bytes(object)) {
            throw ArtifactError("Host placement size differs from object");
        }
        storage.host_data = std::move(placement.data);
        out.stats_.retained_host_bytes =
            checked_add(out.stats_.retained_host_bytes, storage.host_data.size(), "retained bytes");
        if (std::holds_alternative<TensorObject>(object)) {
            const auto& geometry = reader.geometry(placement.object);
            storage.weight_divisors =
                read_divisors(reader, placement.object, geometry, storage.host_data, out.stats_);
            storage.host                  = WeightParent{geometry, storage.host_data.data(),
                                                         scalar_divisor(storage.weight_divisors)};
            storage.host->weight_divisors = storage.weight_divisors;
            storage.host->device          = Device::cpu();
            // port (sm_89): a Host-resident object names itself, so a host-backed tier can map a
            // bank chunk back to this payload instead of assuming object 0.
            storage.host->source_object = placement.object.index;
        }
    }
    std::vector<CopyRange> ranges;
    for (const auto& placement : plan.device_objects) {
        const auto& geometry = reader.geometry(placement.object);
        auto& object         = out.objects_.at(placement.object.index);
        if (object.device || !out.arena_ || geometry.bytes != placement.bytes) {
            throw ArtifactError("invalid or duplicate device placement");
        }
        auto storage      = out.arena_->alloc_bytes(static_cast<std::size_t>(placement.bytes),
                                                    static_cast<std::size_t>(placement.alignment));
        const auto offset = static_cast<std::uint64_t>(static_cast<std::byte*>(storage.data) -
                                                       static_cast<std::byte*>(out.arena_->base()));
        if (offset != placement.offset) {
            throw ArtifactError("device offset differs from materialization plan");
        }
        if (!object.host) {
            object.weight_divisors =
                read_divisors(reader, placement.object, geometry, {}, out.stats_);
        }
        object.device = WeightParent{geometry, static_cast<const std::byte*>(storage.data),
                                     scalar_divisor(object.weight_divisors)};
        object.device->weight_divisors = object.weight_divisors;
        object.device->device          = Device::cuda(device.device);
        const auto& descriptor         = reader.directory().tensor(placement.object);
        for (const auto& segment : reader.segments(descriptor.offset, descriptor.bytes)) {
            ranges.push_back({segment.file_index, segment.file_offset,
                              checked_add(segment.file_offset, segment.bytes, "copy range"),
                              static_cast<std::byte*>(storage.data) + segment.destination_offset});
        }
    }
    if (ranges.empty()) {
        phase.complete();
        return out;
    }
    std::sort(ranges.begin(), ranges.end(), [](const auto& a, const auto& b) {
        return std::tie(a.file, a.begin) < std::tie(b.file, b.begin);
    });
    std::vector<ReadSpan> spans;
    std::uint64_t aligned_bytes = 0;
    for (std::size_t i = 0; i < ranges.size(); ++i) {
        const auto& range = ranges[i];
        if (i && ranges[i - 1].file == range.file && ranges[i - 1].end > range.begin) {
            throw ArtifactError("device source ranges overlap");
        }
        const auto begin = range.begin / kPayloadAlignment * kPayloadAlignment;
        if (spans.empty() || spans.back().file != range.file ||
            begin > align_up(spans.back().end, kPayloadAlignment, "direct range")) {
            spans.push_back({range.file, begin, range.end});
        } else {
            spans.back().end = std::max(spans.back().end, range.end);
        }
    }
    for (const auto& span : spans) {
        aligned_bytes = checked_add(
            aligned_bytes, align_up(span.end - span.begin, kPayloadAlignment, "direct range bytes"),
            "direct bytes");
    }
    const auto slot_bytes =
        static_cast<std::size_t>(std::min<std::uint64_t>(kSlotBytes, aligned_bytes));
    const auto slot_count = static_cast<std::size_t>(
        std::min<std::uint64_t>(kMaximumSlotCount, 1 + (aligned_bytes - 1) / slot_bytes));
    std::vector<std::unique_ptr<Slot>> slots;
    out.stats_.peak_staging_bytes = slot_bytes * slot_count;
    StartupPhaseScope pin_phase(observer, StartupPhase::WeightsStagingPin,
                                StartupProgressUnit::Bytes, out.stats_.peak_staging_bytes);
    for (std::size_t i = 0; i < slot_count; ++i) {
        slots.push_back(std::make_unique<Slot>(slot_bytes));
    }
    pin_phase.complete();
    TransferCompletion completion{device.transfer_stream};
    // Chunk plan for the read-ahead ring: one entry per slot-sized direct block.
    struct Chunk {
        std::size_t file;
        std::uint64_t source;
        std::size_t request;    // aligned bytes to read into the slot
        std::uint64_t span_end; // for the short-block check
    };
    std::vector<Chunk> chunks;
    for (const auto& span : spans) {
        for (auto source = span.begin; source < span.end; source += slot_bytes) {
            const auto remaining = span.end - source;
            const auto request   = static_cast<std::size_t>(std::min<std::uint64_t>(
                slot_bytes, align_up(remaining, kPayloadAlignment, "direct block bytes")));
            chunks.push_back({span.file, source, request, span.end});
        }
    }
    // Two-cursor read-ahead ring: up to slot_count direct reads are in flight
    // at once, giving the NVMe queue the depth it needs (a serialized read runs
    // at single-queue depth and starves cold starts). Chunks consume in order,
    // so range dispatch and progress reporting keep their existing semantics.
    std::size_t next_range = 0;
    std::uint64_t copied   = 0;
    std::size_t issued      = 0;
    std::size_t consumed   = 0;
    const auto start       = std::chrono::steady_clock::now();
    const auto begin_chunk = [&](std::size_t index) {
        const Chunk& chunk = chunks[index];
        Slot& slot         = *slots[index % slots.size()];
        slot.wait();  // the H2D from chunk (index - depth) has drained the slot
        reader.begin_direct_read(chunk.file, chunk.source,
                                 {static_cast<std::byte*>(slot.buffer.data()), chunk.request},
                                 slot.read);
    };
    const auto consume_chunk = [&](std::size_t index) {
        const Chunk& chunk = chunks[index];
        Slot& slot         = *slots[index % slots.size()];
        const auto received =
            reader.complete_direct_read(chunk.file, slot.read);
        if (received < std::min<std::uint64_t>(chunk.request, chunk.span_end - chunk.source)) {
            throw ArtifactError("direct read ended before the required payload");
        }
        out.stats_.read_bytes =
            checked_add(out.stats_.read_bytes, received, "read bytes");
        const auto chunk_end = checked_add(chunk.source, received, "read block end");
        while (next_range < ranges.size() && ranges[next_range].file == chunk.file &&
               ranges[next_range].begin < chunk_end) {
            const auto& range = ranges[next_range];
            const auto begin  = std::max(chunk.source, range.begin);
            const auto end    = std::min(chunk_end, range.end);
            if (begin < end) {
                check_cuda(core::copy_bytes_status(
                               range.destination + (begin - range.begin),
                               static_cast<const std::byte*>(slot.buffer.data()) +
                                   (begin - chunk.source),
                               static_cast<std::size_t>(end - begin),
                               core::TransferDirection::HostToDevice, device.transfer_stream),
                           "upload weight bytes");
                copied = checked_add(copied, end - begin, "copied bytes");
            }
            if (range.end > chunk_end) { break; }
            ++next_range;
        }
        check_cuda(cudaEventRecord(slot.event, device.transfer_stream),
                   "record weight staging completion");
        slot.pending = true;
        phase.progress(copied, total);
    };
    while (consumed < chunks.size()) {
        while (issued < chunks.size() && issued - consumed < slots.size()) {
            begin_chunk(issued++);
        }
        consume_chunk(consumed++);
    }
    for (const auto& slot : slots) { slot->wait(); }
    completion.finish();
    if (copied != total || next_range != ranges.size()) {
        throw ArtifactError("incomplete device upload");
    }
    out.stats_.h2d_bytes = copied;
    out.stats_.upload_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    slots.clear();
    phase.complete(copied, total);
    return out;
}

CudaHostView MaterializedArtifact::host_transfer_view(ObjectHandle handle) const {
    if (handle.index >= objects_.size()) {
        throw ArtifactError("object handle is outside the materialized artifact");
    }
    const auto& object = objects_[handle.index];
    if (!object.host) { throw ArtifactError("object has no Host backing"); }
    if (cuda_ordinal_ < 0) { throw ArtifactError("artifact was materialized without a CUDA device"); }
    auto& registration = host_registrations_[handle.index];
    if (!registration) {
        registration = std::make_unique<CudaHostRegistration>(
            const_cast<std::byte*>(object.host->data),
            static_cast<std::size_t>(object.host->geometry.bytes), cuda_ordinal_);
    }
    return registration->view();
}

void MaterializedArtifact::promote_host_objects_to_device(
    DeviceContext& device, std::span<const ObjectHandle> handles) {
    DeviceScope device_scope(Device::cuda(device.device));
    std::vector<std::uint8_t> seen(objects_.size(), 0);
    std::vector<ObjectHandle> unique;
    std::uint64_t capacity = 0;
    for (const auto handle : handles) {
        if (handle.index >= objects_.size()) {
            throw ArtifactError("promote object handle is outside the materialized artifact");
        }
        if (seen[handle.index]) { continue; }
        seen[handle.index] = 1;
        auto& storage = objects_[handle.index];
        if (storage.device) { continue; } // already promoted/copied; leave it resident
        if (!storage.host || storage.host_data.empty()) {
            throw ArtifactError("promote requires a retained Host weight object");
        }
        const auto alignment = std::max<std::uint64_t>(1, storage.host->geometry.alignment);
        if (capacity > std::numeric_limits<std::uint64_t>::max() - alignment) {
            throw ArtifactError("lazy promotion capacity overflow");
        }
        capacity = ((capacity + alignment - 1) / alignment) * alignment;
        const auto bytes = storage.host->geometry.bytes;
        if (capacity > std::numeric_limits<std::uint64_t>::max() - bytes) {
            throw ArtifactError("lazy promotion capacity overflow");
        }
        capacity += bytes;
        unique.push_back(handle);
    }
    if (unique.empty()) { return; }
    if (capacity > std::numeric_limits<std::size_t>::max()) {
        throw ArtifactError("lazy promotion capacity exceeds size_t");
    }
    auto arena = std::make_unique<DeviceArena>(static_cast<std::size_t>(capacity));
    struct Copied {
        ObjectHandle handle;
        void* device = nullptr;
    };
    std::vector<Copied> copied;
    copied.reserve(unique.size());
    const cudaStream_t stream = device.stream;
    for (const auto handle : unique) {
        auto& storage = objects_[handle.index];
        const auto& geometry = storage.host->geometry;
        auto destination = arena->alloc_bytes(static_cast<std::size_t>(geometry.bytes),
                                              static_cast<std::size_t>(geometry.alignment));
        core::copy_bytes(destination.data, storage.host_data.data(),
                         static_cast<std::size_t>(geometry.bytes),
                         core::TransferDirection::HostToDevice, stream);
        copied.push_back({handle, destination.data});
    }
    check_cuda(cudaStreamSynchronize(stream), "lazy Host weight upload sync");
    std::uint64_t uploaded = 0;
    for (const auto& item : copied) {
        auto& storage = objects_[item.handle.index];
        const auto& geometry = storage.host->geometry;
        storage.device = WeightParent{geometry, static_cast<const std::byte*>(item.device),
                                      storage.host->weight_scale_divisor,
                                      Device::cuda(device.device), storage.weight_divisors,
                                      static_cast<std::uint64_t>(item.handle.index)};
        uploaded += geometry.bytes;
        ++stats_.device_object_count;
    }
    stats_.device_capacity_bytes += capacity;
    stats_.h2d_bytes += uploaded;
    promoted_arenas_.push_back(std::move(arena));
    std::fprintf(stderr,
                 "[vision] promoted host-resident weights to device: %llu bytes (%.1f MiB) in "
                 "%zu objects; resident for reuse\n",
                 static_cast<unsigned long long>(uploaded),
                 static_cast<double>(uploaded) / (1024.0 * 1024.0), copied.size());
    std::fflush(stderr);
}

void MaterializedArtifact::promote_q8_0_host_objects_to_device(
    DeviceContext& device, std::span<const ObjectHandle> handles) {
    DeviceScope device_scope(Device::cuda(device.device));
    std::vector<std::uint8_t> seen(objects_.size(), 0);
    std::vector<ObjectHandle> unique;
    for (const auto handle : handles) {
        if (handle.index >= objects_.size()) {
            throw ArtifactError("q8_g32 promotion handle is outside the materialized artifact");
        }
        if (seen[handle.index]) { continue; }
        seen[handle.index] = 1;
        const auto& storage = objects_[handle.index];
        if (storage.device) {
            if (storage.device->geometry.format != QType::Q8_G32_FP16 ||
                storage.device->geometry.layout != QuantLayout::RowSplit) {
                throw ArtifactError("q8_g32 promotion found an incompatible device parent");
            }
            continue;
        }
        if (!storage.host || storage.host_data.empty()) {
            throw ArtifactError("q8_g32 promotion requires a retained Host weight object");
        }
        if (!is_q8_0_bank(storage.host->geometry)) {
            throw ArtifactError("q8_g32 promotion source is not a GGML Q8_0 bank");
        }
        unique.push_back(handle);
    }
    if (unique.empty()) { return; }
    if (!arena_) { throw ArtifactError("q8_g32 promotion requires a device arena"); }
    const auto start = static_cast<std::uint64_t>(arena_->used());
    std::uint64_t needed = start;
    std::vector<WeightGeometry> targets;
    targets.reserve(unique.size());
    for (const auto handle : unique) {
        const auto target = q8_g32_geometry_from_q8_0(objects_[handle.index].host->geometry);
        const auto alignment = std::max<std::uint64_t>(1, target.alignment);
        if (needed > std::numeric_limits<std::uint64_t>::max() - alignment) {
            throw ArtifactError("q8_g32 promotion capacity overflow");
        }
        needed = ((needed + alignment - 1) / alignment) * alignment;
        if (needed > std::numeric_limits<std::uint64_t>::max() - target.bytes) {
            throw ArtifactError("q8_g32 promotion capacity overflow");
        }
        needed += target.bytes;
        targets.push_back(target);
    }
    if (needed > arena_->capacity()) {
        throw ArtifactError("q8_g32 promotion exceeds the reserved device arena capacity");
    }
    const cudaStream_t stream = device.stream;
    for (std::size_t i = 0; i < unique.size(); ++i) {
        auto& storage = objects_[unique[i].index];
        const auto& target = targets[i];
        auto destination = arena_->alloc_bytes(static_cast<std::size_t>(target.bytes),
                                               static_cast<std::size_t>(target.alignment));
        std::vector<std::byte> transcoded(static_cast<std::size_t>(target.bytes));
        transcode_q8_0_to_q8_g32(storage.host_data, transcoded, storage.host->geometry);
        core::copy_bytes(destination.data, transcoded.data(), transcoded.size(),
                         core::TransferDirection::HostToDevice, stream);
        check_cuda(cudaStreamSynchronize(stream), "q8_g32 promotion upload sync");
        storage.device = WeightParent{target, static_cast<const std::byte*>(destination.data),
                                      storage.host->weight_scale_divisor,
                                      Device::cuda(device.device), {}, unique[i].index};
        stats_.h2d_bytes += target.bytes;
        ++stats_.device_object_count;
    }
    std::fprintf(stderr,
                 "[mtp] promoted %zu retained Q8_0 expert bank(s) to resident q8_g32 (%llu bytes, "
                 "%.1f MiB)\n",
                 unique.size(), static_cast<unsigned long long>(needed - start),
                 static_cast<double>(needed - start) / (1024.0 * 1024.0));
    std::fflush(stderr);
}

} // namespace ninfer::artifact
