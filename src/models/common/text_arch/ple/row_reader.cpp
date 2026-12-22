#include "models/common/text_arch/ple/row_reader.h"

#include "models/common/text_arch/ple/read_queue.h"
#include "models/common/text_arch/ple/page_prefetch.h"

#include "artifact/file_io.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <numeric>
#include <stdexcept>

namespace ninfer::models::text_arch::ple_detail {
namespace {

constexpr std::uint32_t none = std::numeric_limits<std::uint32_t>::max();

// Ledger 122: below this many rows a window is cheaper on the read queue than in the prefetcher -
// one page read plus its decode is already less than the cost of scheduling a job for it.
constexpr std::size_t kPrefetchMinRows = 2048;
// Pages the consumer times before it trusts the mapping (and again every `kMapProbePages` after).
constexpr std::uint32_t kMapProbePages = 1024;

using Clock = std::chrono::steady_clock;

std::uint64_t since(Clock::time_point begin) {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - begin).count());
}

// Steady-clock microseconds: the keep-alive bookkeeping is Strata's, which is in microseconds.
double now_us() {
    return std::chrono::duration<double, std::micro>(Clock::now().time_since_epoch()).count();
}

std::uint64_t mix(std::uint64_t word) {
    word ^= word >> 30;
    word *= 0xbf58476d1ce4e5b9ULL;
    word ^= word >> 27;
    word *= 0x94d049bb133111ebULL;
    return word ^ (word >> 31);
}

std::uint32_t capacity(std::uint64_t value) {
    if (!value || value >= none / 2) throw std::invalid_argument("PLE read capacity is too large");
    return static_cast<std::uint32_t>(value);
}

// Fixed index into separately owned records. Backshift deletion avoids accumulating tombstones.
class Index {
public:
    explicit Index(std::size_t size) : slots_(std::bit_ceil(size * 2), none) {}

    template <class Match>
    std::uint32_t find(std::uint64_t hash, Match match) const {
        for (auto p = hash & mask(); slots_[p] != none; p = (p + 1) & mask())
            if (match(slots_[p])) return slots_[p];
        return none;
    }

    void insert(std::uint64_t hash, std::uint32_t value) {
        auto p = hash & mask();
        while (slots_[p] != none) p = (p + 1) & mask();
        slots_[p] = value;
    }

    template <class Hash>
    void erase(std::uint64_t hash, std::uint32_t value, Hash hash_of) {
        auto gap = hash & mask();
        while (slots_[gap] != value) {
            if (slots_[gap] == none) throw std::logic_error("missing PLE index entry");
            gap = (gap + 1) & mask();
        }
        for (auto p = (gap + 1) & mask(); slots_[p] != none; p = (p + 1) & mask()) {
            const auto home = hash_of(slots_[p]) & mask();
            if (((p - home) & mask()) >= ((p - gap) & mask())) {
                slots_[gap] = slots_[p];
                gap         = p;
            }
        }
        slots_[gap] = none;
    }

    std::size_t bytes() const { return slots_.size() * sizeof(slots_[0]); }

private:
    std::size_t mask() const { return slots_.size() - 1; }

    std::vector<std::uint32_t> slots_;
};

struct CacheEntry {
    std::uint32_t row = none;
    std::array<std::byte, kPleMaxRowBytes> bytes;
};

struct alignas(128) CacheSet {
    std::array<CacheEntry, 4> ways;
    std::uint32_t next = 0;
};

// Eight ways per set, true LRU replacement inside a set (Strata's RowCache): the recency order is
// packed in eight 4-bit nibbles, nibble 0 = MRU and nibble 7 = LRU, initialised to 0x76543210 so
// empty ways are filled from the LRU end of the order first.
struct alignas(128) CacheSet8 {
    std::array<CacheEntry, 8> ways;
    std::uint32_t order = 0x76543210u;
};

static_assert(sizeof(CacheEntry) == 140, "CacheEntry is the row id plus one encoded row");
static_assert(sizeof(CacheSet) == 640, "4-way set with 128-byte alignment");
static_assert(sizeof(CacheSet8) == 1152, "8-way set with 128-byte alignment");

void cache_touch(CacheSet8& set, std::uint32_t way) noexcept {
    const std::uint32_t order = set.order;
    if ((order & 0xFu) == way) return;
    for (std::uint32_t pos = 1; pos < static_cast<std::uint32_t>(set.ways.size()); ++pos) {
        if (((order >> (pos * 4)) & 0xFu) != way) continue;
        const std::uint32_t low  = (1u << (pos * 4)) - 1u;
        const std::uint32_t high = pos == 7 ? 0u : (~0u << ((pos + 1) * 4));
        set.order                = (order & high) | ((order & low) << 4) | way;
        return;
    }
}

std::mutex row_cache_decision_mutex;
RowCacheDecision last_row_cache_decision{};

} // namespace

// Controller auto selection for the persistent row cache: the 8-way set-associative true-LRU set
// is the default (Strata's PleReader RowCache shape, engine/src/ngram/ple_reader.cpp). The cache
// stores the same raw encoded row bytes under the same global row ids; only which entry a set
// evicts and the number of sets changes, so every decoded row and every downstream value stays
// byte-identical. At the same budget an 8-way set is 8 * 140 + 4 = 1124 payload bytes aligned to
// 128 -> 1152 (the 4-way set is 564 -> 640), so the same 64 MiB holds ~11.1% more rows. A budget
// too small for even one 8-way set (cache_bytes in [640, 1152)) falls back to the 4-way cache
// instead of failing the reader. NINFER_PLE_ROW_LRU is an explicit override only: "0" opts out to
// the historical 4-way round-robin, "1" forces the 8-way LRU; unset is auto.
RowCacheDecision ple_row_cache_decision(std::size_t cache_bytes) noexcept {
    RowCacheDecision decision;
    decision.cache_bytes = cache_bytes;
    const char* value    = std::getenv("NINFER_PLE_ROW_LRU");
    const bool opt_out   = value != nullptr && std::strcmp(value, "0") == 0;
    const bool force     = value != nullptr && std::strcmp(value, "1") == 0;
    if (cache_bytes == 0) {
        decision.layout       = RowCacheLayout::RoundRobin4;
        decision.selection    = RowCacheSelection::Disabled;
        decision.ways         = 0;
        decision.sets         = 0;
        decision.rows_capacity = 0;
        return decision;
    }
    const auto sets8 = cache_bytes / sizeof(CacheSet8);
    if (!opt_out && sets8 != 0) {
        decision.layout        = RowCacheLayout::Lru8;
        decision.selection     = force ? RowCacheSelection::EnvLru8
                                       : RowCacheSelection::AutoLru8;
        decision.ways          = 8;
        decision.sets          = static_cast<std::uint32_t>(sets8);
        decision.rows_capacity = std::uint64_t(decision.sets) * 8;
        return decision;
    }
    decision.layout        = RowCacheLayout::RoundRobin4;
    decision.ways          = 4;
    decision.sets          = static_cast<std::uint32_t>(cache_bytes / sizeof(CacheSet));
    decision.rows_capacity = std::uint64_t(decision.sets) * 4;
    decision.selection     = opt_out ? RowCacheSelection::EnvOptOut4
                                     : (force ? RowCacheSelection::EnvFallback4
                                              : RowCacheSelection::AutoFallback4);
    return decision;
}

RowCacheDecision ple_row_cache_last_decision() noexcept {
    std::lock_guard<std::mutex> lock(row_cache_decision_mutex);
    return last_row_cache_decision;
}

const char* ple_row_cache_layout_name(RowCacheLayout layout) noexcept {
    return layout == RowCacheLayout::Lru8 ? "lru8" : "round-robin4";
}

const char* ple_row_cache_selection_name(RowCacheSelection selection) noexcept {
    switch (selection) {
    case RowCacheSelection::AutoLru8: return "auto";
    case RowCacheSelection::AutoFallback4: return "auto-fallback";
    case RowCacheSelection::EnvLru8: return "env-override";
    case RowCacheSelection::EnvFallback4: return "env-override-fallback";
    case RowCacheSelection::EnvOptOut4: return "env-opt-out";
    case RowCacheSelection::Disabled: return "disabled";
    }
    return "unknown";
}

const char* ple_row_cache_reason(RowCacheSelection selection) noexcept {
    switch (selection) {
    case RowCacheSelection::AutoLru8:
        return "auto: 8-way set-associative LRU (bit-exact with round-robin; the same budget holds "
               "+11.1% rows)";
    case RowCacheSelection::AutoFallback4:
        return "auto: budget holds no 8-way set; using the 4-way round-robin cache";
    case RowCacheSelection::EnvLru8:
        return "NINFER_PLE_ROW_LRU=1 explicit override: 8-way LRU";
    case RowCacheSelection::EnvFallback4:
        return "NINFER_PLE_ROW_LRU=1 but budget holds no 8-way set; using the 4-way round-robin "
               "cache";
    case RowCacheSelection::EnvOptOut4:
        return "NINFER_PLE_ROW_LRU=0 explicit opt-out: historical 4-way round-robin";
    case RowCacheSelection::Disabled:
        return "row cache disabled: cache_bytes=0";
    }
    return "unknown";
}

struct RowReader::Impl {
    struct Target {
        std::uint32_t row = none, previous = none, next = none;
        bool active = false;
    };

    struct Row {
        std::uint32_t id = 0, head = none, parts = 0, active = 0;
        // The row's own source (object, encoding, per-part spans) so its decode never re-derives
        // the geometry, and `encoded` bytes of it were actually copied in.
        PleRowSource source;
        std::size_t encoded = 0;
        std::array<std::byte, kPleMaxRowBytes> bytes;
        std::exception_ptr error;
        bool ready = false, abandoned = false, indexed = false;
    };

    struct Fragment {
        std::uint32_t page = none, next = none, row = none, page_offset = 0;
        std::uint16_t row_offset = 0, bytes = 0;
    };

    struct Page {
        std::uint64_t offset = 0;
        std::uint32_t file = 0, head = none, previous = none, next = none;
        bool queued = false, required = false;
    };

    struct Owner {
        std::span<std::uint16_t> output;
        std::vector<std::uint32_t> targets;
        std::size_t pending = 0, unready = 0;
        std::exception_ptr error;
        bool required = false, bound = false;
    };

    const ple::TableSource& table;
    std::uint32_t owner_rows, part_capacity, read_bytes = 4096;
    std::vector<Owner> owners;
    std::vector<Target> targets;
    std::vector<Row> rows;
    std::vector<Fragment> fragments;
    std::vector<Page> pages;
    std::vector<std::uint32_t> free_rows, free_pages, inflight, ready_rows;
    std::size_t ready_begin = 0, ready_end = 0;
    std::array<std::uint32_t, 2> queue_head{none, none}, queue_tail{none, none};
    Index row_index, page_index;
    std::vector<CacheSet> cache;
    std::vector<CacheSet8> cache8;
    std::vector<artifact::ReadSegment> segments;
    AlignedSlab slab;
    std::vector<std::span<std::byte>> buffers;
    std::vector<ReadCompletion> completions;
    // Ledger 121: the whole encoded table in Host memory, when the operator asks for it. A row then
    // costs one copy per part; nothing is planned, submitted or waited for.
    std::unique_ptr<std::byte[]> image;
    std::uint64_t resident_bytes = 0;
    PleReadStats stats;
    std::unique_ptr<ReadQueue> queue;
    // Ledger 122: the window's page set, established in the artifact's mapping ahead of this reader.
    // A window that would otherwise cost one 4 KiB submission per page (a prefill chunk is ~40k
    // pages) takes its bytes from the view; a decode window (16-32 rows) keeps the queue, where its
    // 33 pages already are the cheap path.
    std::unique_ptr<PagePrefetch> prefetch;
    bool prefetch_enabled        = true;
    std::uint32_t prefetch_job   = 256;         // pages per scheduled job (1 MiB)
    std::uint32_t prefetch_lanes = 1;           // helper threads inside one job (item-113 lanes)
    std::size_t prefetch_ahead   = 10ULL << 20; // bytes the filler may run ahead of this reader
    // The consumer's own reading of the mapping: a block of pages whose average cost is a disk
    // fault's hands the rest of the window to the queue (see PagePrefetch::note_page_cost).
    std::uint64_t map_probe_ns   = 0;
    std::uint32_t map_probe_pages = 0;
    // Keep-alive (Strata's PleReader::set_keepalive): one small read per period while rows are still
    // being asked for, so the SSD does not go to sleep between windows. `keep_us` 0 = off.
    double keep_us        = 0;
    double keep_window_us = 0;
    double last_issue_us  = 0; // the last request() that asked the table for rows
    double last_read_us   = 0; // the last read that went out, rows or keep-alive
    std::uint64_t keep_rng = 0x9e3779b97f4a7c15ULL;

    Impl(const ple::TableSource& table, std::uint32_t count, std::uint32_t per_owner,
         std::uint32_t depth, std::size_t cache_bytes, bool io_cached)
        : table(table), owner_rows(per_owner),
          // Further segments start at a V3 file's 4 KiB-aligned payload prefix, so only the
          // first segment of one row can straddle a read page. A row is one span per encoding
          // part (a row_split q4 row is a code plane plus a scale plane), and each part can span
          // at most one page boundary in each of its segments.
          part_capacity(std::min<std::size_t>(
              kPleMaxRowBytes,
              std::size_t(table.row_parts()) * (table.max_row_segments() + 1))),
          owners(count), targets(capacity(std::uint64_t(count) * per_owner)), rows(targets.size()),
          fragments(capacity(rows.size() * part_capacity)), pages(fragments.size()),
          inflight(depth, none), ready_rows(rows.size()), row_index(rows.size()),
          page_index(pages.size()), segments(table.max_row_segments()),
          // One extra read of staging: the queue reserves its last slot for keep-alive reads.
          slab(std::size_t(depth) * read_bytes + read_bytes, read_bytes),
          completions(std::size_t(depth) + 1) {
        const RowCacheDecision row_cache = ple_row_cache_decision(cache_bytes);
        if (cache_bytes) {
            if (row_cache.layout == RowCacheLayout::Lru8) {
                cache8.assign(row_cache.sets, CacheSet8{});
            } else {
                // The historical 4-way cache: also the fallback for a budget smaller than one
                // 8-way set, which used to allocate a set and must keep doing so.
                cache.assign(cache_bytes / sizeof(CacheSet), CacheSet{});
            }
        }
        if (!depth || depth > 65535 || !table.file_count() ||
            (cache_bytes && cache.empty() && cache8.empty()))
            throw std::invalid_argument("invalid PLE row reader resources");
        {
            std::lock_guard<std::mutex> lock(row_cache_decision_mutex);
            last_row_cache_decision             = row_cache;
            last_row_cache_decision.constructed = true;
        }
        // Ledger 122: the mapping prefetcher. On by default; NINFER_PLE_PREFETCH=0 keeps every page
        // on the read queue (the ledger-121 behaviour), so the two can be A/B'd on one binary.
        if (const char* off = std::getenv("NINFER_PLE_PREFETCH"); off != nullptr && *off == '0')
            prefetch_enabled = false;
        if (const char* job = std::getenv("NINFER_PLE_PREFETCH_JOB")) {
            const auto value = std::strtoul(job, nullptr, 10);
            if (value) prefetch_job = static_cast<std::uint32_t>(value);
        }
        if (const char* kb = std::getenv("NINFER_PLE_PREFETCH_KB")) {
            const auto value = std::strtoull(kb, nullptr, 10);
            if (value) prefetch_ahead = std::size_t(value) << 10;
        }
        if (const char* lanes = std::getenv("NINFER_PLE_PREFETCH_LANES")) {
            const auto value = std::strtoul(lanes, nullptr, 10);
            if (value) prefetch_lanes = static_cast<std::uint32_t>(value);
        }
        for (auto& owner : owners) owner.targets.reserve(per_owner);
        free_rows.resize(rows.size());
        free_pages.resize(pages.size());
        std::iota(free_rows.rbegin(), free_rows.rend(), 0);
        std::iota(free_pages.rbegin(), free_pages.rend(), 0);
        buffers.reserve(depth);
        for (std::uint32_t i = 0; i < depth; ++i)
            buffers.push_back(std::span<std::byte>(slab.data() + std::size_t(i) * read_bytes,
                                                   read_bytes));
        queue = std::make_unique<ReadQueue>(table.backing(),
                                            std::span<std::byte>(slab.data(), slab.size()), depth,
                                            read_bytes, io_cached);
        // Ledger 121: the table is 26.8 GiB and the window is 40.5k random 4 KiB reads, which cost
        // ~4.2 us each no matter how they are submitted (measured); one resident copy turns the
        // window into 40k short memcpys. Opt-in and sized: the load is a prefix of the table in row
        // order, and a row outside it keeps the planned page read.
        if (const char* mb = std::getenv("NINFER_PLE_RESIDENT_MB")) {
            const auto want = std::uint64_t(std::strtoull(mb, nullptr, 10)) << 20;
            const auto have = table.payload_bytes();
            resident_bytes  = std::min(want, have);
            if (!resident_bytes) throw std::invalid_argument("PLE resident bytes are zero");
            image = std::make_unique<std::byte[]>(std::size_t(resident_bytes));
            table.read_payload(image.get(), resident_bytes);
        }
    }

    Owner& owner(std::uint32_t id) {
        if (id >= owners.size() || !owners[id].bound)
            throw std::invalid_argument("unbound PLE row owner");
        return owners[id];
    }

    std::uint64_t page_hash(std::uint32_t id) const {
        return mix(pages[id].offset ^ (std::uint64_t(pages[id].file) << 32));
    }

    void unlink_page(std::uint32_t id) {
        auto& p      = pages[id];
        const auto q = unsigned(p.required);
        if (p.previous == none)
            queue_head[q] = p.next;
        else
            pages[p.previous].next = p.next;
        if (p.next == none)
            queue_tail[q] = p.previous;
        else
            pages[p.next].previous = p.previous;
        p.previous = p.next = none;
        p.queued            = false;
    }

    void queue_page(std::uint32_t id) {
        auto& p      = pages[id];
        const auto q = unsigned(p.required);
        p.previous   = queue_tail[q];
        p.next       = none;
        if (p.previous == none)
            queue_head[q] = id;
        else
            pages[p.previous].next = id;
        queue_tail[q] = id;
        p.queued      = true;
    }

    void promote(std::uint32_t id) {
        auto& p = pages[id];
        if (p.required) return;
        const bool queued = p.queued;
        if (queued) unlink_page(id);
        p.required = true;
        if (queued) queue_page(id);
    }

    // Strata's PleReader::issue sorts a batch's missed pages by offset before it queues them, so one
    // batch leaves the SSD near-sequential. Windows here are planned one page at a time, so the
    // ordering has to happen when the queue is drained instead: of at most kQueueLookahead queued
    // pages, take the smallest (file, offset). The required list is searched first - that is the
    // caller's priority, untouched - and only list membership decides the candidate set; nothing is
    // promoted or reordered here. The bound keeps the scan cheap: a decode window's whole miss set
    // fits, and a prefill-sized queue is sorted in windows of that many pages.
    static constexpr std::uint32_t kQueueLookahead = 256;

    std::uint32_t next_page() const {
        std::uint32_t best = none;
        for (unsigned list = 2; list-- > 0;) {
            for (auto id = queue_head[list], n = 0U; id != none && n < kQueueLookahead;
                 id = pages[id].next, ++n) {
                if (best == none || pages[id].file < pages[best].file ||
                    (pages[id].file == pages[best].file && pages[id].offset < pages[best].offset))
                    best = id;
            }
            if (best != none) break;
        }
        return best;
    }

    bool wanted(std::uint32_t page) const {
        for (auto f = pages[page].head; f != none; f = fragments[f].next)
            if (rows[fragments[f].row].active) return true;
        return false;
    }

    const CacheEntry* cached(std::uint32_t row) {
        if (!cache8.empty()) {
            auto& set = cache8[mix(row) % cache8.size()];
            for (std::uint32_t way = 0; way < set.ways.size(); ++way)
                if (set.ways[way].row == row) {
                    cache_touch(set, way);
                    return &set.ways[way];
                }
            return nullptr;
        }
        if (cache.empty()) return nullptr;
        for (const auto& entry : cache[mix(row) % cache.size()].ways)
            if (entry.row == row) return &entry;
        return nullptr;
    }

    void cache_row(const Row& row) {
        if (!cache8.empty()) {
            auto& set = cache8[mix(row.id) % cache8.size()];
            for (std::uint32_t way = 0; way < set.ways.size(); ++way)
                if (set.ways[way].row == row.id) {
                    cache_touch(set, way);
                    return;
                }
            const std::uint32_t victim = (set.order >> 28) & 0xFu;
            set.order                  = (set.order << 4) | victim;
            auto& entry                = set.ways[victim];
            entry.row                  = row.id;
            entry.bytes                = row.bytes;
            return;
        }
        if (cache.empty()) return;
        auto& set = cache[mix(row.id) % cache.size()];
        for (auto& entry : set.ways)
            if (entry.row == row.id) return;
        auto& entry = set.ways[set.next++ % set.ways.size()];
        entry.row   = row.id;
        entry.bytes = row.bytes;
    }

    void unindex(std::uint32_t id) {
        auto& row = rows[id];
        if (!row.indexed) return;
        row_index.erase(mix(row.id), id, [&](auto i) { return mix(rows[i].id); });
        row.indexed = false;
    }

    void finish_page(std::uint32_t id, const std::byte* data, std::size_t bytes,
                     std::exception_ptr error = {}) {
        auto part = pages[id].head;
        while (part != none) {
            auto& f   = fragments[part];
            auto& row = rows[f.row];
            if (!data && !error) {
                row.abandoned = true;
                unindex(f.row);
            } else if (error || std::size_t(f.page_offset) + f.bytes > bytes) {
                if (!row.error)
                    row.error = error ? error
                                      : std::make_exception_ptr(std::runtime_error(
                                            "PLE read ended before required row bytes"));
            } else {
                std::memcpy(row.bytes.data() + f.row_offset, data + f.page_offset, f.bytes);
            }
            if (--row.parts == 0) ready_rows[ready_end++ % ready_rows.size()] = f.row;
            f.page = none;
            part   = f.next;
        }
        page_index.erase(page_hash(id), id, [&](auto i) { return page_hash(i); });
        pages[id] = {};
        free_pages.push_back(id);
    }

    void decode(std::uint32_t id) {
        auto& row = rows[id];
        std::array<std::uint16_t, kPleMaxRowElements> decoded;
        // A row is one head of the residual, so its width is the per-model shape, not the widest
        // supported encoding: a 2560-wide model reads 160-word rows and a 2048-wide one 128-word
        // rows. Sizing the decode by the staging array would make the IQ4_NL block count come from
        // 160 lanes while a 128-lane row carries four blocks, and the copy below would spill the
        // row into its neighbour.
        const std::size_t row_elements = ple_shape().row_elements;
        if (!row.abandoned && !row.error) {
            try {
                decode_ple_row(row.source, std::span(row.bytes.data(), row.encoded),
                               std::span(decoded.data(), row_elements));
                cache_row(row);
            } catch (...) { row.error = std::current_exception(); }
        }
        if (row.error || row.abandoned) unindex(id);
        for (auto t = row.head; t != none; t = targets[t].next) {
            auto& target = targets[t];
            auto& owner  = owners[t / owner_rows];
            --owner.unready;
            if (!target.active) continue;
            if (row.error)
                owner.error = row.error;
            else if (row.abandoned)
                throw std::logic_error("active PLE row was abandoned");
            else
                std::copy_n(decoded.begin(), row_elements,
                            owner.output.begin() + std::size_t(t % owner_rows) * row_elements);
            --owner.pending;
            target.active = false;
        }
        row.active = 0;
        row.ready  = true;
    }

    // Keep-alive contract, mirroring Strata's PleReader: while rows are still being asked for, the
    // reader issues one small read every keep_us, but only with no page queued and no read in
    // flight - it exists to keep the SSD awake between windows, not to compete with window work.
    // When the last issue lapses past the window the device may sleep, and the next request re-arms.
    double keepalive_due(double now) const {
        if (keep_us <= 0 || last_issue_us <= 0 || now - last_issue_us > keep_window_us) return -1;
        return last_read_us + keep_us;
    }

    void set_keepalive(double period_ms, double window_s) {
        keep_us        = period_ms > 0 ? period_ms * 1000.0 : 0.0;
        keep_window_us = window_s > 0 ? window_s * 1e6 : 0.0;
    }

    // One aligned page of the table, a different one each time, so the SSD really reads it instead
    // of its controller's buffer. The reserved queue slot is the staging buffer.
    void queue_keepalive() {
        keep_rng ^= keep_rng << 13;
        keep_rng ^= keep_rng >> 7;
        keep_rng ^= keep_rng << 17;
        const auto files = table.file_count();
        if (!files) return;
        const auto file   = std::size_t(keep_rng % files);
        const auto& input = table.file(file);
        const auto bytes  = input.bytes();
        if (bytes < read_bytes) return;
        const auto pages  = (bytes - read_bytes) / read_bytes + 1;
        const auto offset = std::uint64_t(keep_rng % pages) * read_bytes;
        if (queue->try_enqueue_keepalive(file, offset) == ReadAdmission::Accepted)
            last_read_us = now_us();
    }

    void pump() {
        if (queue->take_keepalive_failure()) keep_us = 0;
        // Ledger 122: the pages the plan created since the last pump become one job, so the filler's
        // work is always ahead of the queue this pump is about to drain.
        if (prefetch && prefetch->usable()) prefetch->flush();
        const auto n = queue->poll(completions);
        for (std::size_t i = 0; i < n; ++i) {
            const auto& c = completions[i];
            // A keep-alive read carries nothing to decode; a failed one turns keep-alive off, not
            // the reader (the window must not notice the device took a nap).
            if (c.keepalive) {
                if (c.error) keep_us = 0;
                continue;
            }
            const auto id = inflight[c.buffer];
            if (id == none || c.tag != id) throw std::logic_error("unmatched PLE page completion");
            stats.read_bytes += c.bytes;
            finish_page(id, buffers[c.buffer].data(), c.bytes, c.error);
            inflight[c.buffer] = none;
        }
        std::size_t skipped = 0;
        for (std::uint32_t buffer = 0; buffer < buffers.size(); ++buffer) {
            if (inflight[buffer] != none) continue;
            while (queue_head[0] != none || queue_head[1] != none) {
                const auto id     = next_page();
                if (id == none) break;
                const auto p      = pages[id];
                const bool needed = wanted(id);
                unlink_page(id);
                if (!needed) {
                    finish_page(id, nullptr, 0);
                    if (++skipped == 256) break;
                    continue;
                }
                // Ledger 122: a page whose mapping the filler already established is served from the
                // view - one fragment copy instead of one 4 KiB submission. A page the filler has not
                // reached yet costs this thread the same fault and is served the same way, so the
                // consumer never waits for the filler; it only stops using the view when the filler
                // measured the mapping cold.
                if (prefetch && prefetch->usable() && !prefetch->cold()) {
                    std::size_t available = 0;
                    const auto* bytes     = prefetch->page(p.file, p.offset, available);
                    if (bytes != nullptr && available >= std::size_t(read_bytes)) {
                        const auto probe = Clock::now();
                        finish_page(id, bytes, available);
                        ++stats.prefetched_pages;
                        stats.prefetched_bytes += read_bytes;
                        map_probe_ns += since(probe);
                        if (++map_probe_pages == kMapProbePages) {
                            prefetch->note_page_cost(map_probe_ns, map_probe_pages);
                            map_probe_ns    = 0;
                            map_probe_pages = 0;
                        }
                        break; // this buffer stays free for a page that really needs a read
                    }
                }
                if (queue->try_enqueue({p.file, buffer, p.offset, id}) != ReadAdmission::Accepted)
                    throw std::logic_error("PLE read slot admission failed");
                inflight[buffer] = id;
                ++stats.reads;
                ++stats.pages;
                break;
            }
            if (skipped == 256) break;
        }
        // Keep-alive, at the end of a pump like Strata's PleReader: only with no page queued and no
        // read in flight, one page every keep_us while rows are still being asked for.
        const auto now = now_us();
        const auto due = keepalive_due(now);
        if (due >= 0 && now >= due && queue_head[0] == none && queue_head[1] == none &&
            ready_begin == ready_end && queue->outstanding() == 0) {
            bool reading = false;
            for (const auto page : inflight) reading = reading || page != none;
            if (!reading) queue_keepalive();
        }
        queue->submit();
        const auto decode_begin = Clock::now();
        for (std::size_t budget = 0; ready_begin != ready_end && budget < 128; ++budget)
            decode(ready_rows[ready_begin++ % ready_rows.size()]);
        stats.decode_ns += since(decode_begin);
    }
};

RowReader::RowReader(const ple::TableSource& table, std::uint32_t owners,
                     std::uint32_t rows_per_owner, std::uint32_t io_depth, std::size_t cache_bytes,
                     bool io_cached)
    : impl_(std::make_unique<Impl>(table, owners, rows_per_owner, io_depth, cache_bytes,
                                  io_cached)) {}

RowReader::~RowReader() = default;

void RowReader::begin(std::uint32_t id, std::span<std::uint16_t> output, bool required) {
    auto& p = *impl_;
    if (id >= p.owners.size() || p.owners[id].bound || output.empty() ||
        output.size() % ple_shape().row_elements || output.size() / ple_shape().row_elements > p.owner_rows)
        throw std::invalid_argument("invalid PLE row output");
    auto& o    = p.owners[id];
    o.output   = output;
    o.required = required;
    o.bound    = true;
    o.error    = {};
    // Ledger 122: one window's page set at a time. A window wide enough to be a page storm gets the
    // mapping prefetcher; anything narrower (< ~128 pages) keeps the queue, where the read of a page
    // is already cheaper than scheduling a job for it.
    const auto rows = output.size() / ple_shape().row_elements;
    if (p.prefetch_enabled && rows >= kPrefetchMinRows) {
        if (!p.prefetch)
            p.prefetch = std::make_unique<PagePrefetch>(p.table, p.prefetch_job, p.prefetch_ahead,
                                                        p.prefetch_lanes);
        if (p.prefetch->usable()) p.prefetch->reset();
        p.map_probe_ns    = 0;
        p.map_probe_pages = 0;
    }
}

void RowReader::request(std::uint32_t owner_id, std::uint32_t destination, std::uint32_t row_id) {
    auto& p     = *impl_;
    auto& owner = p.owner(owner_id);
    if (destination >= owner.output.size() / ple_shape().row_elements || row_id >= p.table.rows())
        throw std::invalid_argument("invalid PLE row request");
    const auto target_id = owner_id * p.owner_rows + destination;
    auto& target         = p.targets[target_id];
    if (target.row != none) throw std::invalid_argument("PLE destination already requested");
    // An issue is what keep-alive's window is measured from (Strata's PleReader::issue re-arms it).
    p.last_issue_us = now_us();
    ++p.stats.rows;
    auto id = p.row_index.find(mix(row_id), [&](auto i) { return p.rows[i].id == row_id; });
    // A row this request creates still needs its pages planned; a row it joins only needs the pages
    // of the work already in flight promoted.
    const bool fresh = id == none;
    if (fresh) {
        if (p.free_rows.empty()) throw std::logic_error("PLE row capacity exhausted");
        id = p.free_rows.back();
        p.free_rows.pop_back();
        auto& row         = p.rows[id];
        const auto source = p.table.row(row_id);
        row.id            = row_id;
        row.source        = source;
        row.encoded       = source.encoded_bytes();
        row.indexed       = true;
        p.row_index.insert(mix(row_id), id);
        if (p.image) {
            std::uint64_t end = source.image_base;
            for (std::uint32_t i = 0; i < source.parts; ++i)
                end = std::max(end, source.image_base + source.part_offsets[i] +
                                        source.part_bytes[i]);
            if (end <= p.resident_bytes) {
                std::size_t at = 0;
                for (std::uint32_t i = 0; i < source.parts; ++i) {
                    std::memcpy(row.bytes.data() + at,
                                p.image.get() + source.image_base + source.part_offsets[i],
                                source.part_bytes[i]);
                    at += source.part_bytes[i];
                }
                row.ready = true;
            }
        }
        if (!row.ready) {
            if (const auto* hit = p.cached(row_id)) {
                row.bytes = hit->bytes;
                row.ready = true;
                ++p.stats.cache_hits;
            }
        }
    } else {
        ++p.stats.shared_rows;
    }
    auto& row = p.rows[id];
    target    = {id, none, row.head, !row.ready};
    if (row.head != none) p.targets[row.head].previous = target_id;
    row.head = target_id;
    owner.targets.push_back(target_id);
    if (row.ready) {
        decode_ple_row(row.source, std::span(row.bytes.data(), row.encoded),
                       owner.output.subspan(std::size_t(destination) * ple_shape().row_elements,
                                            ple_shape().row_elements));
        return;
    }
    // This target waits for the row. The row must be visible as active BEFORE its pages are queued:
    // the pump runs on the worker thread and retires a page whose rows are all inactive, which
    // would leave this row to be decoded from bytes that never arrived. A row_split row queues two
    // spans, so the window that one part left open is now wide enough to hit.
    ++row.active;
    ++owner.pending;
    ++owner.unready;
    if (!fresh) {
        if (owner.required)
            for (std::uint32_t f = 0; f < p.part_capacity; ++f) {
                const auto page = p.fragments[id * p.part_capacity + f].page;
                if (page != none) p.promote(page);
            }
        return;
    }
    // One row is one span per encoding part, and each span is planned for its own page boundary.
    // The fragment's destination offset runs across the parts, so the row's bytes land in the order
    // the decoder reads them: a row_split q4 row is its code plane followed by its scale plane.
    std::uint32_t part       = 0;
    std::uint32_t row_offset = 0;
    for (std::uint32_t source_part = 0; source_part < row.source.parts; ++source_part) {
        const auto count =
            artifact::map_file_range(row.source.object, row.source.part_offsets[source_part],
                                     row.source.part_bytes[source_part], p.segments);
        for (std::size_t s = 0; s < count; ++s) {
            const auto& segment  = p.segments[s];
            std::uint64_t copied = 0;
            while (copied < segment.bytes) {
                const auto position = segment.file_offset + copied;
                const auto offset   = position / p.read_bytes * p.read_bytes;
                const auto prefix   = std::uint32_t(position - offset);
                const auto bytes =
                    std::min<std::uint64_t>(p.read_bytes - prefix, segment.bytes - copied);
                const auto hash = mix(offset ^ (std::uint64_t(segment.file_index) << 32));
                auto page       = p.page_index.find(hash, [&](auto i) {
                    return p.pages[i].offset == offset && p.pages[i].file == segment.file_index;
                });
                if (page == none) {
                    if (p.free_pages.empty())
                        throw std::logic_error("PLE page capacity exhausted");
                    page = p.free_pages.back();
                    p.free_pages.pop_back();
                    p.pages[page].offset   = offset;
                    p.pages[page].file     = segment.file_index;
                    p.pages[page].required = owner.required;
                    p.page_index.insert(hash, page);
                    p.queue_page(page);
                    // Ledger 122: this page is created here for the first time, so this is the only
                    // place the filler may be told about it - plans are appended in plan order.
                    if (p.prefetch && p.prefetch->usable() && !p.prefetch->cold())
                        p.prefetch->add(segment.file_index, offset);
                } else {
                    ++p.stats.shared_pages;
                    if (owner.required) p.promote(page);
                }
                if (part == p.part_capacity)
                    throw std::logic_error("PLE row fragment capacity exceeded");
                const auto f   = id * p.part_capacity + part++;
                p.fragments[f] = {page,
                                  p.pages[page].head,
                                  id,
                                  prefix,
                                  std::uint16_t(row_offset + segment.destination_offset + copied),
                                  std::uint16_t(bytes)};
                p.pages[page].head = f;
                ++row.parts;
                copied += bytes;
            }
        }
        row_offset += row.source.part_bytes[source_part];
    }
}

void RowReader::cancel(std::uint32_t id, std::uint32_t begin, std::uint32_t end) {
    auto& p     = *impl_;
    auto& owner = p.owner(id);
    if (begin > end || end > owner.output.size() / ple_shape().row_elements)
        throw std::invalid_argument("invalid PLE cancellation range");
    if (begin == end) return;
    for (auto t : owner.targets) {
        auto& target     = p.targets[t];
        const auto index = t % p.owner_rows;
        if (index >= begin && index < end && target.active) {
            target.active = false;
            --p.rows[target.row].active;
            --owner.pending;
            if (p.rows[target.row].active) continue;
            for (std::uint32_t f = 0; f < p.part_capacity; ++f) {
                const auto page = p.fragments[target.row * p.part_capacity + f].page;
                if (page == none || !p.pages[page].queued || p.wanted(page)) continue;
                p.unlink_page(page);
                p.finish_page(page, nullptr, 0);
            }
        }
    }
}

void RowReader::prioritize(std::uint32_t id) {
    auto& p        = *impl_;
    auto& owner    = p.owner(id);
    owner.required = true;
    for (auto t : owner.targets) {
        if (!p.targets[t].active) continue;
        for (std::uint32_t f = 0; f < p.part_capacity; ++f) {
            const auto page = p.fragments[p.targets[t].row * p.part_capacity + f].page;
            if (page != none) p.promote(page);
        }
    }
}

void RowReader::release(std::uint32_t id) {
    auto& p     = *impl_;
    auto& owner = p.owner(id);
    if (owner.pending || owner.unready) throw std::logic_error("PLE row owner still has writers");
    for (auto t : owner.targets) {
        const auto target = p.targets[t];
        auto& row         = p.rows[target.row];
        if (target.previous == none)
            row.head = target.next;
        else
            p.targets[target.previous].next = target.next;
        if (target.next != none) p.targets[target.next].previous = target.previous;
        if (row.head == none) {
            p.unindex(target.row);
            row = {};
            p.free_rows.push_back(target.row);
        }
        p.targets[t] = {};
    }
    owner.targets.clear();
    owner.output = {};
    owner.error  = {};
    owner.bound  = false;
    // Ledger 122: the window is done, so the filler has nothing left to establish for it.
    if (p.prefetch) p.prefetch->stop();
}

void RowReader::pump() { impl_->pump(); }

void RowReader::set_keepalive(double period_ms, double window_s) {
    impl_->set_keepalive(period_ms, window_s);
}

bool RowReader::runnable() const noexcept {
    const auto& p = *impl_;
    // A due keep-alive read is work: it is how the loop comes back to issue it between windows.
    const auto now = now_us();
    const auto due = p.keepalive_due(now);
    return p.ready_begin != p.ready_end || ((p.queue_head[0] != none || p.queue_head[1] != none) &&
                                            p.queue->outstanding() < p.buffers.size()) ||
           (due >= 0 && now >= due);
}

void RowReader::wait() {
    // Only a wait that is actually waiting for this reader's work is preparation time; the worker
    // blocks here before its first window too, and that idle time belongs to nobody.
    bool busy = false;
    for (const auto page : impl_->inflight) busy = busy || page != none;
    busy = busy || impl_->queue_head[0] != none || impl_->queue_head[1] != none;
    const auto begin = Clock::now();
    // With keep-alive armed the wait is bounded by its due time, so the loop wakes up in time to
    // issue the next read; an in-flight page read still returns through its own event first.
    const auto now = now_us();
    const auto due = impl_->keepalive_due(now);
    if (due >= 0) {
        const auto remaining = due > now ? static_cast<std::uint64_t>(due - now) : 0;
        impl_->queue->wait_for(std::max<std::uint64_t>(1000, remaining));
    } else {
        impl_->queue->wait();
    }
    if (busy) { impl_->stats.wait_ns += since(begin); }
}

void RowReader::record_hash(std::uint64_t nanoseconds) { impl_->stats.hash_ns += nanoseconds; }

void RowReader::wake() { impl_->queue->wake(); }

std::size_t RowReader::pending(std::uint32_t owner) const { return impl_->owner(owner).pending; }

bool RowReader::drained(std::uint32_t owner) const { return impl_->owner(owner).unready == 0; }

std::exception_ptr RowReader::error(std::uint32_t owner) const { return impl_->owner(owner).error; }

PleReadStats RowReader::stats() const noexcept {
    auto stats          = impl_->stats;
    stats.peak_inflight = impl_->queue->peak_outstanding();
    if (impl_->prefetch) {
        const auto pf          = impl_->prefetch->stats();
        stats.prefetch_planned = pf.pages;
        stats.prefetch_jobs    = pf.jobs;
        stats.prefetch_fault_ns += pf.fault_ns;
        stats.prefetch_cold    = pf.cold;
    }
    return stats;
}

std::size_t RowReader::memory_bytes() const noexcept {
    const auto& p = *impl_;
    return sizeof(Impl) + p.owners.size() * sizeof(Impl::Owner) +
           p.targets.size() * (sizeof(Impl::Target) + sizeof(std::uint32_t)) +
           p.rows.size() * (sizeof(Impl::Row) + 2 * sizeof(std::uint32_t)) +
           p.fragments.size() * sizeof(Impl::Fragment) +
           p.pages.size() * (sizeof(Impl::Page) + sizeof(std::uint32_t)) + p.row_index.bytes() +
           p.page_index.bytes() + p.cache.size() * sizeof(CacheSet) +
           p.cache8.size() * sizeof(CacheSet8) +
           p.segments.size() * sizeof(artifact::ReadSegment) + p.slab.size() +
           p.buffers.size() * (sizeof(std::span<std::byte>) + sizeof(ReadCompletion));
}

} // namespace ninfer::models::text_arch::ple_detail
