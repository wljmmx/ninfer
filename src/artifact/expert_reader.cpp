#include "artifact/expert_reader.h"

#include "artifact/file_io.h"
#include "artifact/framing.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <utility>

namespace ninfer::artifact {
namespace {

// Direct reads need aligned offsets, lengths and buffers; artifact chunks are page sized in
// practice, and anything that is not falls back to the buffered path for that segment.
[[nodiscard]] bool direct_aligned(ReadMode mode, std::uint64_t file_offset, std::size_t bytes,
                                  const std::byte* destination) {
    return mode == ReadMode::Direct && file_offset % kPayloadAlignment == 0 &&
           bytes % kPayloadAlignment == 0 &&
           reinterpret_cast<std::uintptr_t>(destination) % kPayloadAlignment == 0;
}

void read_segment(InputFile& file, ReadMode mode, const ReadSegment& segment,
                  std::span<std::byte> target) {
    if (direct_aligned(mode, segment.file_offset, target.size(), target.data())) {
        (void)file.read_direct(segment.file_offset, target);
    } else {
        file.read_exact(segment.file_offset, target);
    }
}

} // namespace

ArtifactExpertReader::ArtifactExpertReader(std::filesystem::path path)
    : reader_(std::move(path)), files_(reader_.directory().files.size()),
      mode_(expert_read_mode(reader_.path(), reader_.file_bytes())) {}

bool ArtifactExpertReader::begin_entry(
    const ExpertFileEntry& entry, std::span<std::byte> destination,
    std::vector<std::unique_ptr<DirectReadState>>& states) const {
    // One state per chunk. An expert image is the gate/up/down planes as separate chunks, so the
    // single-chunk restriction this started with declined every entry; each chunk now gets its own
    // read. A chunk whose prefix is page aligned goes direct and its remainder is read buffered at
    // join time, which keeps the tier's own layout (images that are not page multiples) eligible.
    states.clear();
    if (entry.chunks.empty() || destination.size() < entry.image_bytes) { return false; }
    std::vector<std::pair<std::size_t, DirectReadState*>> issued;
    for (const auto& chunk : entry.chunks) {
        if (chunk.image_offset > entry.image_bytes ||
            chunk.bytes > entry.image_bytes - chunk.image_offset) {
            return false;
        }
        if (chunk.image_offset + chunk.bytes > destination.size()) { return false; }
        const auto segments = resolve(chunk.file_index, chunk.file_offset, chunk.bytes);
        for (const auto& segment : segments) {
            auto target = destination.subspan(
                static_cast<std::size_t>(chunk.image_offset) +
                    static_cast<std::size_t>(segment.destination_offset),
                static_cast<std::size_t>(segment.bytes));
            std::size_t head = target.size();
            const bool aligned = direct_aligned(mode_, segment.file_offset, target.size(),
                                                target.data());
            if (!aligned) {
                if (mode_ != ReadMode::Direct) { return false; }
                if (segment.file_offset % kPayloadAlignment != 0 ||
                    reinterpret_cast<std::uintptr_t>(target.data()) % kPayloadAlignment != 0) {
                    return false;
                }
                head = target.size() - (target.size() % kPayloadAlignment);
                if (head == 0) { return false; }
            }
            // A segment that cannot be issued leaves the caller on read_entry; the states issued so
            // far are joined and discarded by it, so nothing is lost.
            states.push_back(std::make_unique<DirectReadState>());
            auto& input = file(segment.file_index);
            input.begin_direct_read(segment.file_offset, target.first(head), *states.back());
            InflightRead info;
            info.file_index = segment.file_index;
            if (head < target.size()) {
                info.tail_offset = segment.file_offset + head;
                info.tail_bytes  = target.size() - head;
                info.tail_dest   = target.data() + head;
            }
            inflight_[states.back().get()] = info;
        }
    }
    (void)issued;
    return !states.empty();
}

std::size_t ArtifactExpertReader::complete_entry(
    std::vector<std::unique_ptr<DirectReadState>>& states) const {
    std::size_t total = 0;
    for (auto& state : states) {
        const auto it = inflight_.find(state.get());
        if (it == inflight_.end()) { continue; }
        const auto info = it->second;
        inflight_.erase(it);
        auto& input = file(info.file_index);
        std::size_t got = input.complete_direct_read(*state);
        if (info.tail_bytes != 0) {
            input.read_exact(info.tail_offset, {info.tail_dest, info.tail_bytes});
            got += info.tail_bytes;
        }
        total += got;
    }
    states.clear();
    return total;
}

std::size_t ArtifactExpertReader::fill_entries_deep(const ExpertFileEntry* const* entries,
                                                    std::byte* const* destinations,
                                                    std::size_t count, unsigned lane,
                                                    unsigned depth) const {
    if (count == 0 || depth == 0) { return 0; }
#ifndef _WIN32
    // The lane queue is the Windows overlapped one; elsewhere the caller's memcpy stays.
    (void)entries;
    (void)destinations;
    (void)lane;
    return 0;
#else
    struct Job {
        std::size_t   file_index = 0;
        std::uint64_t offset     = 0;
        std::byte*    destination = nullptr;
        std::size_t   bytes      = 0;
        bool          direct     = false;
    };
    // Plan first: every slice of every entry, in issue order. Planning is what resolve() is for, and
    // doing it up front is what keeps the queue full - the reads below only start and join.
    std::vector<Job> jobs;
    jobs.reserve(count * 2);
    for (std::size_t i = 0; i < count; ++i) {
        if (entries[i] == nullptr || destinations[i] == nullptr) { return 0; }
        const auto& entry = *entries[i];
        std::byte*  base  = destinations[i];
        for (const auto& chunk : entry.chunks) {
            if (chunk.image_offset > entry.image_bytes ||
                chunk.bytes > entry.image_bytes - chunk.image_offset) {
                return 0;
            }
            for (const auto& segment : resolve(chunk.file_index, chunk.file_offset, chunk.bytes)) {
                Job job;
                job.file_index = segment.file_index;
                job.offset     = segment.file_offset;
                job.destination =
                    base + chunk.image_offset + segment.destination_offset;
                job.bytes  = static_cast<std::size_t>(segment.bytes);
                job.direct = direct_aligned(mode_, job.offset, job.bytes, job.destination);
                jobs.push_back(job);
            }
        }
    }
    struct Pending {
        std::unique_ptr<DirectReadState> state;
        Job                              job;
    };
    std::vector<Pending> in_flight;
    in_flight.reserve(depth);
    std::size_t next = 0;
    try {
        while (next < jobs.size() || !in_flight.empty()) {
            while (next < jobs.size() && in_flight.size() < depth) {
                Pending pending;
                pending.state = std::make_unique<DirectReadState>();
                pending.job   = jobs[next++];
                file(pending.job.file_index)
                    .begin_lane_read(lane, pending.job.offset,
                                     {pending.job.destination, pending.job.bytes}, *pending.state,
                                     pending.job.direct);
                in_flight.push_back(std::move(pending));
            }
            // Retire what has landed before blocking, so the window slides instead of waiting on a
            // read that was issued last.
            std::size_t retired = in_flight.size();
            for (std::size_t i = 0; i < in_flight.size(); ++i) {
                if (!file(in_flight[i].job.file_index).direct_read_ready(*in_flight[i].state)) {
                    continue;
                }
                retired = i;
                break;
            }
            if (retired == in_flight.size()) { retired = 0; }
            const auto got = file(in_flight[retired].job.file_index)
                                 .complete_lane_read(*in_flight[retired].state);
            if (got != in_flight[retired].job.bytes) {
                // Short read: drop the queued work before the caller falls back to its own copy.
                for (auto& pending : in_flight) {
                    file(pending.job.file_index).cancel_lane_read(*pending.state);
                }
                in_flight.clear();
                return 0;
            }
            in_flight.erase(in_flight.begin() + static_cast<std::ptrdiff_t>(retired));
        }
    } catch (const ArtifactTimeoutError&) {
        // V13-AU: a volume that stopped completing reads is not a fallback. Cancel what is still in
        // flight (so no state destructor blocks on it) and let the caller fail the load with the
        // read that stopped completing instead of retrying the same stall bank after bank.
        for (auto& pending : in_flight) {
            file(pending.job.file_index).cancel_lane_read(*pending.state);
        }
        in_flight.clear();
        throw;
    } catch (const std::exception&) {
        // A leg that cannot drive its own reads is a fallback, not a failure: the caller rewrites
        // the entries with its own copy, so partially filled images are harmless.
        return 0;
    }
    return count;
#endif
}

InputFile& ArtifactExpertReader::file(std::size_t file_index) const {
    if (file_index >= files_.size()) {
        throw std::invalid_argument("expert read names an absent artifact file");
    }
    // Ledger 119: read on the staging preparer's lanes and on the step thread at the same time, so
    // the lazy open is exclusive. Once the handle exists this is one uncontended lock (a turn's read
    // is millions of bytes; this is tens of nanoseconds).
    std::lock_guard<std::mutex> guard(open_mutex_);
    auto& handle = files_[file_index];
    if (!handle) { handle = reader_.open_part(file_index); }
    return *handle;
}

std::vector<ReadSegment> ArtifactExpertReader::resolve(std::uint32_t object_index,
                                                       std::uint64_t offset,
                                                       std::uint64_t bytes) const {
    const auto& directory = reader_.directory();
    if (object_index >= directory.objects.size()) {
        throw std::invalid_argument("expert chunk names an absent artifact object");
    }
    const auto& object     = directory.objects[object_index];
    const auto object_size = object_bytes(object);
    if (offset > object_size || bytes > object_size - offset) {
        throw std::invalid_argument("expert chunk lies outside its object");
    }
    return reader_.segments(checked_add(object_offset(object), offset, "expert chunk"), bytes);
}

void ArtifactExpertReader::read_entry(const ExpertFileEntry& entry,
                                      std::span<std::byte> destination) const {
    struct Piece {
        InputFile* file = nullptr;
        ReadSegment segment;
        std::span<std::byte> target;
        bool direct = false;
    };
    std::vector<Piece> pieces;
    for (const auto& chunk : entry.chunks) {
        if (chunk.image_offset > entry.image_bytes ||
            chunk.bytes > entry.image_bytes - chunk.image_offset) {
            throw std::invalid_argument("expert chunk lies outside its entry image");
        }
        // Each chunk names its own object, and the object names the files it spans: a bank whose
        // experts were written into different parts resolves per chunk, never per bank.
        for (const auto& segment : resolve(chunk.file_index, chunk.file_offset, chunk.bytes)) {
            auto& input = file(segment.file_index);
            auto target = destination.subspan(
                static_cast<std::size_t>(chunk.image_offset) +
                    static_cast<std::size_t>(segment.destination_offset),
                static_cast<std::size_t>(segment.bytes));
            pieces.push_back({&input, segment, target,
                              direct_aligned(mode_, segment.file_offset, target.size(),
                                             target.data())});
        }
    }
    // port (sm_89): the entry's aligned segments go out together. Each used to be one synchronous
    // read, and an expert entry is several segments over about 1.9 MB, so the tier ran at a queue
    // depth of one - measured 3.5 GB/s against a 7 GB/s device. begin_direct_read is non-blocking on
    // Windows, so every aligned piece is issued before any is joined; the buffered pieces are taken
    // first and one at a time, because a buffered positional read still moves the file pointer.
    for (const auto& piece : pieces) {
        if (!piece.direct) { read_segment(*piece.file, mode_, piece.segment, piece.target); }
    }
    std::vector<std::unique_ptr<DirectReadState>> states;
    for (const auto& piece : pieces) {
        if (!piece.direct) { continue; }
        states.push_back(std::make_unique<DirectReadState>());
        piece.file->begin_direct_read(piece.segment.file_offset, piece.target, *states.back());
    }
    std::size_t index = 0;
    for (const auto& piece : pieces) {
        if (!piece.direct) { continue; }
        (void)piece.file->complete_direct_read(*states[index++]);
    }
}


bool ArtifactExpertReader::read_range(std::uint32_t object_index, std::uint64_t offset,
                                      std::span<std::byte> destination) const {
    if (destination.empty()) { return false; }
    try {
        // A coalesced range is a whole run of chunks, so it may cross a part boundary even when no
        // single chunk does. Resolving it through the object's logical payload reads each piece
        // from the file that holds it.
        for (const auto& segment :
             resolve(object_index, offset, static_cast<std::uint64_t>(destination.size()))) {
            auto& input = file(segment.file_index);
            read_segment(input, mode_, segment,
                         destination.subspan(static_cast<std::size_t>(segment.destination_offset),
                                             static_cast<std::size_t>(segment.bytes)));
        }
    } catch (...) {
        // A source that cannot answer this range leaves the caller on read_entry; saying so is the
        // whole contract, and throwing would turn a fallback into a failure.
        return false;
    }
    return true;
}

void ArtifactExpertReader::read_entry_cached(const ExpertFileEntry& entry,
                                             std::span<std::byte> destination) const {
    if (destination.size() < entry.image_bytes) {
        throw std::invalid_argument("expert entry image exceeds its destination");
    }
    for (const auto& chunk : entry.chunks) {
        if (chunk.image_offset > entry.image_bytes ||
            chunk.bytes > entry.image_bytes - chunk.image_offset) {
            throw std::invalid_argument("expert chunk lies outside its entry image");
        }
        // read_exact always goes through the buffered handle, whatever NINFER_EXPERT_IO selected
        // for the streaming tier. A hit is a memcpy out of the standby list.
        for (const auto& segment : resolve(chunk.file_index, chunk.file_offset, chunk.bytes)) {
            file(segment.file_index)
                .read_exact(
                    segment.file_offset,
                    destination.subspan(static_cast<std::size_t>(chunk.image_offset) +
                                            static_cast<std::size_t>(segment.destination_offset),
                                        static_cast<std::size_t>(segment.bytes)));
        }
    }
}

std::optional<ObjectMapping>
ArtifactExpertReader::object_mapping(std::uint32_t object_index) const {
    try {
        const auto& directory = reader_.directory();
        if (object_index >= directory.objects.size()) { return std::nullopt; }
        const auto bytes = object_bytes(directory.objects[object_index]);
        if (!bytes) { return std::nullopt; }
        const auto segments = resolve(object_index, 0, bytes);
        // One segment means one file holds the whole object, which is the only case in which one
        // base can name it.
        if (segments.size() != 1) { return std::nullopt; }
        auto& input      = file(segments.front().file_index);
        const auto* base = input.map_view();
        if (base == nullptr) { return std::nullopt; }
        if (segments.front().file_offset > input.bytes() ||
            bytes > input.bytes() - segments.front().file_offset) {
            return std::nullopt;
        }
        return ObjectMapping{base, segments.front().file_offset, bytes};
    } catch (const std::exception&) { return std::nullopt; }
}

const std::byte* ArtifactExpertReader::object_base(std::uint32_t object_index) const {
    const auto mapping = object_mapping(object_index);
    if (!mapping) { return nullptr; }
    return mapping->base + mapping->offset;
}

std::optional<ObjectMapping> object_mapping_of(const ExpertBlobReader& reader,
                                               std::uint32_t object_index) {
    const auto* artifact_reader = dynamic_cast<const ArtifactExpertReader*>(&reader);
    if (artifact_reader == nullptr) { return std::nullopt; }
    return artifact_reader->object_mapping(object_index);
}

bool ArtifactExpertReader::spans(const ExpertFileEntry& entry,
                                 std::vector<ExpertBlobSpan>& out) const {
    out.clear();
    // port (sm_89): Q60's measurement switch. On this machine every artifact object maps, so
    // spans() always succeeds and the uploader never takes the staged path - which is why the
    // coalesced read measured zero: it had no consumer, not a defect. This makes the reader answer
    // "I cannot name them" so that path runs, and the coalesced form can be compared against the
    // per-expert one.
    static const bool no_spans = std::getenv("NINFER_NO_SPANS") != nullptr;
    if (no_spans) { return false; }
    out.reserve(entry.chunks.size());
    // Only name slices that are already mapped and lie inside one file. Anything else falls back to
    // read_entry, which is the path this replaces rather than the one it depends on.
    static const bool enabled = [] {
        const char* value = std::getenv("NINFER_EXPERT_SPANS");
        return value == nullptr || *value == '\0' || std::strtol(value, nullptr, 10) != 0;
    }();
    if (!enabled) { return false; }
    for (const auto& chunk : entry.chunks) {
        std::vector<ReadSegment> segments;
        try {
            segments = resolve(chunk.file_index, chunk.file_offset, chunk.bytes);
        } catch (const std::exception&) { return false; }
        if (segments.size() != 1) { return false; }
        auto& input      = file(segments.front().file_index);
        const auto* base = input.map_view();
        if (base == nullptr) { return false; }
        const auto& segment = segments.front();
        if (segment.file_offset > input.bytes() ||
            segment.bytes > input.bytes() - segment.file_offset) {
            return false;
        }
        const auto* source      = base + segment.file_offset;
        const auto image_offset = chunk.image_offset + segment.destination_offset;
        if (!out.empty()) {
            auto& last = out.back();
            if (static_cast<const std::byte*>(last.source) + last.bytes == source &&
                last.image_offset + last.bytes == image_offset) {
                last.bytes += segment.bytes;
                continue;
            }
        }
        out.push_back({source, segment.bytes, image_offset});
    }
    return !out.empty();
}

} // namespace ninfer::artifact
