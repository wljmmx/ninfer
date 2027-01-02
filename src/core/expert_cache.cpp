#include "core/expert_cache.h"

#include <cuda.h>
#include <cuda_runtime.h>

#if defined(_WIN32)
#include <windows.h>
#endif

#include "core/expert_stage_stats.h"
#include "core/vmm_pool.h"
#include "core/device_scope.h"
#include "core/transfer.h"
#include "core/prediction_policy.h"
#include "core/weight_bank.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iterator>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

struct NinferMappedCopyOp {
    unsigned long long destination = 0;
    unsigned long long source      = 0;
    unsigned long long bytes       = 0;
};
bool ninfer_upload_server_active() noexcept;
cudaError_t ninfer_upload_server_request(const void* ops_device, int count);

namespace ninfer {
namespace {

// port (sm_89): the upload turn's collect leg is a plain host memcpy of page-cache spans into the
// pinned staging ring, and it measured 2.1-2.6 ms for 7-8 MB a turn against 0.08 ms of submission -
// 2.8-3.2 GB/s, which is one core's memcpy, not the link. A prefill layer needs 24 such turns, so
// that memcpy was 60 of the layer's 67 ms of upload. Four workers move the same bytes at memory
// bandwidth instead of one core's.
//
// The pool is fixed, persistent and index-based: a turn publishes a flat job list and a cursor, the
// workers take indices until the list is exhausted, and the caller spins on a completion counter. No
// queue, no condition variable, no allocation per turn - the jobs live in the caller's vector, which
// is stable for the duration of the call.
struct CopyJob {
    std::byte* destination = nullptr;
    const void* source = nullptr;
    std::size_t bytes = 0;
};

class CopyPool {
public:
    static CopyPool& instance() {
        static CopyPool pool;
        return pool;
    }

    // Copies every job, then returns. Serial when the pool is disabled or the work is too small to be
    // worth waking it.
    //
    // port (sm_89): "too small" is measured in BYTES, not in the number of jobs. A turn's host copies
    // are one to three jobs - an expert's image is contiguous in the artifact, so it arrives as one
    // job - and the old test (`jobs.size() < 4`) therefore sent every turn down the serial path while
    // the pool's other workers sat idle. Measured on the split layer: `[upload] collect=0.36-0.46ms
    // ... mb=2.32-3.36` per turn, which is exactly one core's memcpy rate for those bytes, against
    // `submit=0.025-0.029ms` for the DMA. Splitting the bytes is exact for memcpy, so the pool is
    // handed roughly one chunk per worker instead.
    void run(const std::vector<CopyJob>& jobs) {
        if (jobs.empty()) { return; }
        std::size_t total_bytes = 0;
        for (const auto& job : jobs) { total_bytes += job.bytes; }
        // Below this the wake costs more than the copy: 256 KiB is ~26 us of one-core memcpy, which is
        // the order of a condition-variable notify plus the workers' first load.
        constexpr std::size_t kSerialBytes = 256 * 1024;
        if (workers_.size() < 2 || total_bytes < kSerialBytes) {
            for (const auto& job : jobs) {
                std::memcpy(job.destination, job.source, job.bytes);
            }
            return;
        }
        {
            std::lock_guard<std::mutex> guard(mutex_);
            jobs_        = &jobs;
            total_bytes_ = total_bytes;
            done_.store(0, std::memory_order_relaxed);
        }
        { std::lock_guard<std::mutex> guard(start_mutex_); start_epoch_.fetch_add(1); }
        start_cv_.notify_all();
        // One increment per WORKER, not per job: the counter is the barrier, the slice is the work
        // split, and mixing the two was a hang (the first version waited for `jobs.size()` arrivals).
        while (done_.load(std::memory_order_acquire) < workers_.size() &&
               !stopping_.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        jobs_ = nullptr;
    }

private:
    // Ledger 116: one contiguous byte range per worker, not 64 KiB at a time off a shared atomic
    // cursor. A turn's copies are one concatenated stream, so "where does my range start" is all a
    // worker needs - and the cursor was the difference between 29 GB/s (eight threads over plain
    // slices, measured on this box) and the 9.2 GB/s this pool was getting: one contended fetch_add
    // per chunk on a cache line every worker writes. Slices are 64 KiB aligned so each one is a
    // straight memcpy; the last worker takes the tail.
    void copy_slice(const std::vector<CopyJob>& jobs, std::size_t total, std::size_t index) const {
        constexpr std::size_t kSliceAlign = 64 * 1024;
        const std::size_t workers   = workers_.size();
        const std::size_t per       = (total + workers - 1) / workers;
        const std::size_t begin     = std::min(total, index * per) / kSliceAlign * kSliceAlign;
        const std::size_t end       = index + 1 == workers
                                          ? total
                                          : std::min(total, (index + 1) * per) / kSliceAlign * kSliceAlign;
        std::size_t offset = 0;
        for (const auto& job : jobs) {
            const std::size_t job_end = offset + job.bytes;
            if (job_end <= begin) {
                offset = job_end;
                continue;
            }
            if (offset >= end) { break; }
            const std::size_t lo = begin > offset ? begin - offset : 0;
            const std::size_t hi = std::min(job.bytes, end - offset);
            if (hi > lo) {
                std::memcpy(job.destination + lo, static_cast<const std::byte*>(job.source) + lo,
                            hi - lo);
            }
            offset = job_end;
        }
    }

    CopyPool() {
        unsigned count = std::thread::hardware_concurrency();
        if (count == 0) { count = 4; }
        // V13 P3h: the cap stays 8 (the sweep says 16 is neutral: the ring's 774 MB/layer stages in
        // 33 ms at ~23 GB/s either way, i.e. the artifact read is the ceiling, not the worker
        // count). The env knob stays so a future stager sweep needs no rebuild.
        unsigned cap = 8U;
        if (const char* wanted = std::getenv("NINFER_COPY_THREADS")) {
            const int parsed = std::atoi(wanted);
            if (parsed > 0) { cap = static_cast<unsigned>(parsed); }
        }
        count = std::min(count, cap);
        for (unsigned i = 0; i < count; ++i) {
            workers_.emplace_back([this, i] { worker(i); });
        }
    }

    // port (sm_89): the pool is a function-local static, so this destructor is where its threads are
    // finally joined - and until it existed the workers were still joinable at exit, which makes
    // `std::vector<std::thread>` call `std::terminate()` and the process die with 0xC0000409 and no
    // active exception. That was the exit crash every run printed after its summary, and it is also
    // what turned a failed engine start into an access violation instead of the error that caused it.
    ~CopyPool() {
        {
            std::lock_guard<std::mutex> guard(start_mutex_);
            stopping_.store(true, std::memory_order_release);
        }
        start_cv_.notify_all();
        for (std::thread& worker : workers_) {
            if (worker.joinable()) { worker.join(); }
        }
    }

    CopyPool(const CopyPool&)            = delete;
    CopyPool& operator=(const CopyPool&) = delete;

    void worker(std::size_t index) {
        std::uint64_t seen = 0;
        while (true) {
            {
                std::unique_lock<std::mutex> lock(start_mutex_);
                start_cv_.wait(lock, [&] {
                    return stopping_.load(std::memory_order_acquire) ||
                           start_epoch_.load() != seen;
                });
                if (stopping_.load(std::memory_order_acquire)) { return; }
                seen = start_epoch_.load();
            }
            const auto* jobs = jobs_;
            if (jobs != nullptr) { copy_slice(*jobs, total_bytes_, index); }
            done_.fetch_add(1, std::memory_order_release);
        }
    }

    std::vector<std::thread> workers_;
    // The job list of the last run(). It has to outlive the workers' reads, which it does: run() does
    // not return until every worker has arrived at the barrier.
    std::mutex mutex_;
    std::mutex start_mutex_;
    std::condition_variable start_cv_;
    std::atomic<bool> stopping_{false};
    std::atomic<std::uint64_t> start_epoch_{0};
    std::atomic<std::size_t> done_{0};
    std::size_t total_bytes_ = 0;
    const std::vector<CopyJob>* jobs_ = nullptr;
};

constexpr std::uint64_t kAbsent = std::numeric_limits<std::uint64_t>::max();
// Q30/P6, C4: slots per bank in the prediction region. The controller decides the number and hands it
// in through ExpertCacheConfig; NINFER_PREFETCH_SLOTS stays as the experiment override, because an A/B
// that has to rebuild the decision in the environment would measure the environment instead.
//
// `ask` is an out-param so the caller can print which of the two sources was in force: a run that says
// "region: 8 slot(s)" without saying who asked for eight cannot be told from a default that grew.
std::uint32_t prefetch_slots_from_env(const ExpertCacheConfig& config, const char** ask) {
    const char* value = std::getenv("NINFER_PREFETCH_SLOTS");
    if (value != nullptr && *value != '\0') {
        if (ask != nullptr) { *ask = "NINFER_PREFETCH_SLOTS"; }
        return static_cast<std::uint32_t>(std::strtoul(value, nullptr, 10));
    }
    if (ask != nullptr) { *ask = "controller"; }
    return config.prefetch_slots_per_bank;
}

std::uint64_t align_up(std::uint64_t value, std::uint64_t alignment) {
    return (value + alignment - 1) / alignment * alignment;
}

// port (sm_89), ledger 103: how many upload turns may be in flight at once.
//
// Every turn owns one packed staging slab, and a turn may only write into its slab once the copy
// that used that slab has landed. Two slabs (the shipped depth) put that wait two turns back, which
// is stale long before it is taken; deeper only buys slack when the link falls behind the host, and
// costs one slab of pinned RAM a turn. NINFER_UPLOAD_TURNS is the knob, clamped to [1, 8]: one turn
// is the old strictly serial shape, and eight is already 96 MiB of staging at the shipped batch.
std::size_t upload_turns_from_env() {
    const char* value = std::getenv("NINFER_UPLOAD_TURNS");
    if (value == nullptr || *value == '\0') { return 2; }
    const long parsed = std::strtol(value, nullptr, 10);
    if (parsed < 1) { return 1; }
    if (parsed > 8) { return 8; }
    return static_cast<std::size_t>(parsed);
}

// Ledger 124: NINFER_UPLOAD_AHEAD, how many turns the fill is allowed to run AHEAD of the turn being
// DMA'd. Ledger 119 made the bytes leg a thread, but that thread still only ever held one turn beyond
// the submit (`stage_depth = upload_turns`, i.e. two turns deep by default), so the memcpy of turn k+1
// started only after the DMA of turn k had been issued and the submit half still blocked on the block
// promises of the turn it was about to submit: 40.6-42.0 ms a layer at 3039 columns, of which the
// pinned-slab copy is 460 MB / 23 GB/s = 20 ms and the DMA another 460 MB / 22 GB/s = 21 ms, so the
// sum - not the max - was being paid. `ahead` slabs are added to the ring so the pick may name turns
// past the head; the preparer fills them (bytes only: the pick, which names slots, stays on the step
// thread - that is the invariant item 118 broke), and the submit half then finds the blocks it
// consumes already attested. 0 keeps ledger 119's shape exactly, so the A/B is one binary.
//
// Clamped to [0, 24]: one slab per turn of pinned RAM (40 MiB at the shipped batch of 64), and the
// pending-turn mask below is 32 bits wide, so 24 + 8 is still one word.
std::size_t upload_ahead_from_env() {
    const char* value = std::getenv("NINFER_UPLOAD_AHEAD");
    if (value == nullptr || *value == '\0') { return 0; }
    const long parsed = std::strtol(value, nullptr, 10);
    if (parsed < 0) { return 0; }
    if (parsed > 24) { return 24; }
    return static_cast<std::size_t>(parsed);
}

// ledger 104: how many experts one upload turn carries. It used to be a compile-time 16, which cut a
// prefill layer's 521 experts into 34 host round trips (`[wait] rounds=34.0`): each round pays a pick,
// a CopyPool dispatch, a submission and an event record for ~8 MiB, so a turn is mostly fixed cost.
// NINFER_UPLOAD_BATCH is the knob, clamped to [1, 256]; the staging slab grows with it
// (turns x batch x one rounded entry), which the `[copy] upload stream on` line prices at start-up.
//
// 64 is the measured default (ledger 104): 596-token prefill 21.2/21.3 tok/s at 9.6 rounds a layer,
// against 20.5 at 16 (34.0 rounds), 21.1/21.2 at 128 (5.5) and 20.9 at 256 (3.6). Past 64 the round
// count is no longer what the leg pays - the host's collect rate is - and the slab only grows.
std::size_t upload_batch_from_env() {
    const char* value = std::getenv("NINFER_UPLOAD_BATCH");
    if (value == nullptr || *value == '\0') { return 64; }
    const long parsed = std::strtol(value, nullptr, 10);
    if (parsed < 1) { return 1; }
    if (parsed > 256) { return 256; }
    return static_cast<std::size_t>(parsed);
}

// ledger 104: NINFER_UPLOAD_WATCHDOG_MS. A wait that outlives this prints the upload ring and aborts,
// instead of parking the process on an event nobody records. 0 restores a plain blocking wait.
long upload_watchdog_ms_from_env() {
    const char* value = std::getenv("NINFER_UPLOAD_WATCHDOG_MS");
    if (value == nullptr || *value == '\0') { return 60000; }
    return std::strtol(value, nullptr, 10);
}

// How many layers the arena's in-flight marks may stay set without being released (the deferral is
// bounded so a churning tier cannot pile them up; see wait_for_progress).
constexpr std::uint64_t kSettleDeferLayers = 8;


LayoutRegion add_plane(LayoutBuilder& builder, const WeightGeometry& geometry, bool codes,
                       bool high, bool scales) {
    const auto bytes = codes    ? geometry.code_bytes
                       : high   ? geometry.high_bytes
                                : geometry.scale_bytes;
    if (!bytes) { return {}; }
    return builder.add(static_cast<std::size_t>(bytes), 256, "expert plane");
}

} // namespace

ExpertCacheRequirements describe_expert_cache(std::span<const ExpertBankSpec> banks,
                                              const ExpertCacheConfig& config) {
    if (!config.capacity_bytes || config.capacity_bytes % 256 || !config.upload_slots) {
        throw std::invalid_argument("expert cache requires aligned capacity and upload slots");
    }
    ExpertCacheRequirements out;
    out.config = config;
    LayoutBuilder offsets;
    for (const auto& bank : banks) {
        if (bank.gate_up.geometry.shape.size() != 2 || bank.down.geometry.shape.size() != 2) {
            throw std::invalid_argument("expert bank requires one 2D parent per expert");
        }
        ExpertBankLayout layout;
        layout.count    = bank.count;
        layout.resident = bank.resident;
        if (!layout.count) { throw std::invalid_argument("expert bank has no experts"); }
        LayoutBuilder entry;
        layout.codes  = add_plane(entry, bank.gate_up.geometry, true, false, false);
        layout.high   = add_plane(entry, bank.gate_up.geometry, false, true, false);
        layout.scales = add_plane(entry, bank.gate_up.geometry, false, false, true);
        // The down matrix follows the same plane order inside the same entry image. Its offsets
        // must be kept: an uploader and an indexed bank both address down through them.
        layout.down_codes  = add_plane(entry, bank.down.geometry, true, false, false);
        layout.down_high   = add_plane(entry, bank.down.geometry, false, true, false);
        layout.down_scales = add_plane(entry, bank.down.geometry, false, false, true);
        layout.payload_bytes = bank.gate_up.geometry.code_bytes + bank.gate_up.geometry.high_bytes +
                               bank.gate_up.geometry.scale_bytes + bank.down.geometry.code_bytes +
                               bank.down.geometry.high_bytes + bank.down.geometry.scale_bytes;
        layout.entry_bytes = entry.finish(256, "expert entry");
        out.max_entry_bytes = std::max(out.max_entry_bytes,
                                       static_cast<std::size_t>(layout.entry_bytes));
        out.banks.push_back(layout);
        if (!layout.resident) { out.entry_count += layout.count; }
    }
    out.offset_bytes = offsets.finish();
    return out;
}

// Ledger 294 (NINFER_RING2): a layer is 512 experts a bank and, on the artifact the ring was first
// measured on, a 171-expert resident prefix. Ledger 301: 171 is only the DEFAULT. The pool prices
// seats per bank, so each bank's resident prefix is its own seat count - 241/171/171 on that first
// artifact, 206/206/103 on the qwen4exp one this was fixed against - and the ring's start row must be
// that number. A constant start makes the ring ask the host tier for rows the pool already holds,
// which the tier does not carry: they fall through to the artifact, 70-105 rows a layer at ~1.5 ms
// each. kRingResident survives only as the fallback for a bank that reports no capacity.
constexpr std::uint32_t kRingResident = 171;
constexpr std::uint32_t kRingCompl    = 512 - kRingResident;

// One run a (layer, bank), exactly as measured: expert images are contiguous and their file stride
// is what the first chunk's own bytes say. Promoted from expert_pin_probe's local `Run` so the ring
// geometry on Impl can address the run the buffer was filled from.
struct RingRun {
    std::uint32_t file_index = 0;
    std::uint64_t file_offset = 0;
    std::uint64_t bytes = 0;      // whole run (tight, artifact stride)
    std::uint64_t stride = 0;     // bytes per expert in the artifact
    std::uint32_t experts = 0;
    std::uint64_t arena_offset = 0;
    bool contiguous = true;
};

struct ExpertCache::Impl {
    struct Entry {
        std::uint64_t offset  = kAbsent;
        std::uint64_t last_use = 0;
        bool ready             = false;
        // Ledger 119: picked by the uploader, bytes not yet attested by a submitted DMA. The picker
        // skips it (`ready || queued`), and the submit half turns it into `ready` once the copies are
        // on the copy stream. Without it a pick that runs ahead would pick the same key twice.
        bool queued            = false;
    };

    ExpertCacheConfig config;
    std::vector<ExpertBankLayout> banks;
    std::vector<ExpertBankPair> views;
    std::vector<ExpertFileBank> files;
    const ExpertBlobReader* file_reader = nullptr;
    // Pinned RAM tier to prefer over the artifact mapping, when one is attached and holds the expert.
    const ExpertArenaSource* arena_source = nullptr;
    // task93: per-slab owner tokens for direct-DMA leases of the pinned host arena. A token is stored
    // only while that turn's copies may still be reading the arena; release_slab_lease() drops it
    // once the turn event has landed. The high bit namespaces pool tokens apart from ring leases.
    static constexpr std::uint64_t kUploadLeaseTokenBit = std::uint64_t{1} << 63;
    std::vector<std::uint64_t> turn_lease_token;
    // One upload turn carries several experts: the file read is serialised per image anyway, but
    // each image would otherwise pay its own cudaStreamSynchronize (~2.5 ms of WDDM submission on
    // sm_89). The staging buffer therefore holds one slot image per batch position.
    //
    // port (sm_89): sixteen, not four. A prefill layer of a 242-token chunk needs 487 entries
    // (measured staged=486.9), which at four a turn is 123 turns a layer - 5,904 turns a chunk, each
    // one a 4-image submission whose fixed cost the layer pays. Sixteen turns it into thirty and
    // still leaves the staging ring (32 slots) two turns of slack, so a slot is never reused by a
    // copy that has not landed. Decode stages ~1.2 entries a layer and is unaffected.
    //
    // ledger 104: 16 is now only the DEFAULT of NINFER_UPLOAD_BATCH (see upload_batch_from_env).
    // `kMaxUploadBatch` is the compile-time bound the picker's stack arrays are sized by.
    static constexpr std::size_t kUploadBatch = 16;
    static constexpr std::size_t kMaxUploadBatch = 256;
    // port (sm_89): the staging slots are a ring, not a per-turn scratch pad. A staged image may not
    // be overwritten until its copy has landed, and the old shape enforced that with one
    // cudaStreamSynchronize per turn - forty of them a decode token, ~0.2-0.3 ms each on this driver.
    // With a ring each slot only waits for the copy that used it kStagingRing slots ago, which is a
    // dozen layers back and therefore certainly finished, so the wait costs nothing and the copies
    // stay asynchronous.
    static constexpr std::size_t kStagingRing = 32;
    // Ledger 119: the SSD quarter of the preparer. Item 113 measured the tier fill at 10.8-11.8 GB/s
    // with four lanes of depth-32 overlapped reads; the preparer reads through the same two numbers,
    // into the slab the DMA leaves from.
    static constexpr unsigned kStageLanes     = 4;
    static constexpr unsigned kStageReadDepth = 32;
    // Ledger 297: the lane count resolved once, so the parallel-read experiment is a switch instead
    // of a rebuild. `kStageLanes` stays the measured default (item 113's 10.8-11.8 GB/s fill); c=8
    // decode was re-measured because the SSD quarter's question there is LATENCY, not bandwidth - a
    // layer waits for its whole turn before its GEMM. NINFER_STAGE_LANES=8 won the cold windows
    // (77.6/79.2 -> 80.1/80.8/80.3 tok/s) but not the warmed ones (85.2 vs 84.5) and not the steady
    // round (77.8 vs 77.7 ms), so the default stays 4 and the switch is kept for the next look.
    static unsigned stage_lanes_setting() {
        static const unsigned lanes = [] {
            const char* text = std::getenv("NINFER_STAGE_LANES");
            if (text == nullptr || *text == '\0') { return kStageLanes; }
            const unsigned long asked = std::strtoul(text, nullptr, 10);
            if (asked == 0) { return kStageLanes; }
            return static_cast<unsigned>(asked > 16 ? 16 : asked);
        }();
        return lanes;
    }
    // port (sm_89): one layer's uploads are independent copies - distinct slots, distinct sources,
    // one direction - so the batch API can submit them as one. A submission costs ~10 us on this
    // driver whatever its size, and a split layer makes up to a dozen of them; the batch form also
    // lets the driver order them against each other instead of the host ordering them in turn.
    struct UploadOp {
        void* destination  = nullptr;
        const void* source = nullptr;
        std::size_t bytes  = 0;
        // Byte offset in the staging buffer reserved for this expert. Copy-kernel launches read every
        // op from mapped staging; an op whose original source is not mapped is first copied here.
        std::size_t staging_offset = 0;
    };
    // port (sm_89): smallest hot set a bank keeps when the pool cannot hold whole layers. One
    // decode step routes top_k=8 experts, so 8 lets every layer coexist even in a tiny pool; a
    // narrower window than that cannot hold one step's route and would thrash.
    static constexpr std::uint64_t kMinimumHotSet = 8;
    std::size_t max_entry_bytes               = 0;
    // port (sm_89): Q60. A coalesced turn reads the range that covers its keys once, into pinned
    // memory, and then hands each expert's slices to the batch straight from there - no staging ring
    // position, no second copy, one open/seek instead of one per expert. Sized on first use and kept:
    // a layer pays for this forty times a token, so reallocating per turn is the one thing that would
    // make the coalesced form slower than the per-expert one.
    std::unique_ptr<PinnedHostBuffer> cover;
    std::uint64_t cover_bytes    = 0;
    std::uint64_t stat_coalesced = 0;
    std::uint64_t stat_cover_reads = 0;
    std::unique_ptr<PinnedHostBuffer> staging;
    // The merged Round graph is fed by the resident upload-server kernel. Its descriptor slices
    // and the staging source are mapped host memory so the upload thread can fill them without
    // any CUDA call while the graph is parked on its seat doorbells.
    // A captured-graph seat upload whose completion is raised on the copy stream itself
    // (cuStreamWriteValue32 into the mapped doorbell word). The doorbell protocol already orders
    // consecutive layers: the graph cannot publish layer L+1 before it has consumed layer L's
    // written done word, which the stream raises only after every copy of L. Therefore this path
    // must not add host-side event waits/records or a stream synchronise on the upload thread;
    // those calls can block under WDDM while the captured graph waits on this same upload.
    bool device_gated_copies                = false;
    NinferMappedCopyOp* upload_copy_ops_host   = nullptr;
    NinferMappedCopyOp* upload_copy_ops_device = nullptr;
    void* staging_device                    = nullptr;
    std::size_t upload_copy_ops_capacity    = 0;
    // Ring cursor for the slots above, and one event per slot recording when that slot's copy was
    // queued. Before a slot is reused its event is waited on, which is the only ordering the ring
    // needs: the data path itself is already ordered by the consumer stream.
    // port (sm_89): one turn now owns one PACKED slab instead of kStagingRing fixed slots. Packing is
    // what makes the turn's staging addresses contiguous, and contiguity on both sides is the
    // precondition for merging the turn's copies into one. `staging_offset` is the byte cursor inside
    // the slab for the turn being built; the copy that used the slab last turn is joined once, at the
    // top of the next turn, so there is one event per turn rather than one per slot.
    std::size_t staging_cursor = 0;
    std::size_t staging_offset = 0;
    static constexpr std::size_t kStagingAlign = 64 * 1024;
    // port (sm_89): TWO packed slabs, used alternately, instead of one slab joined once per turn.
    //
    // One slab made consecutive layers strictly serial on the host: the event that says "the previous
    // turn's copy has landed" was waited on at the top of every turn, and `progress()` paid it before
    // its own `staged == 0` early-out - so a layer that moved nothing still waited for the layer
    // before it. Measured on this artifact: `[split] upload ... wait=0.21-0.54 ms/layer uploaded=0`,
    // `[wait] rounds=1.5-1.8`. That is the same "the host follows the GPU" shape recorded as
    // `host_submit == gpu_span` on the split form.
    //
    // With two slabs a turn waits only on ITS OWN slab's previous use, which is two turns back and
    // therefore already landed: the round trip stops being on the critical path without any change to
    // the data path. A slab is exactly kUploadBatch entries rounded to kStagingAlign, which is the
    // most one turn can reserve, so the split cannot overflow.
    //
    // ledger 103: the depth is `upload_turns` slabs (NINFER_UPLOAD_TURNS, default 2) rather than a
    // fixed two, because the copies no longer share the compute stream: a slab is recycled by the
    // event of its own previous use recorded on the COPY stream, which is a different (and much
    // shorter) prefix of work than the compute stream's queue.
    std::size_t staging_slab_bytes = 0;
    std::size_t staging_turn       = 0;
    std::size_t upload_turns       = 2;
    // Ledger 124: turns of fill-ahead the ring was widened by (NINFER_UPLOAD_AHEAD), recorded so the
    // start-up line and the watchdog can say which shape a measurement ran in.
    std::size_t upload_ahead       = 0;
    // ledger 104: experts per turn, from NINFER_UPLOAD_BATCH. Set before the staging slab is sized.
    std::size_t upload_batch = kUploadBatch;
    // ledger 104: what each slab is doing, for the watchdog's ring print. `stage` is the slab's life
    // (idle -> collecting -> submitted -> landed), `waiter` names the site that is blocked on it.
    struct SlabTrace {
        const char* stage  = "idle";
        const char* waiter = "-";
        std::uint64_t turn = 0;
        std::size_t bytes  = 0;
    };
    std::vector<SlabTrace> slab_trace;
    // One bit per turn whose copies may still be reading pinned staging or arena slots. Cleared only
    // when that turn's event queries complete, which is what keeps the arena's in-flight marks honest
    // now that the host no longer waits for the copies at the end of a layer (ledger 104). Ledger 124
    // widened this from 8 bits to 32 so the fill-ahead ring can hold more turns than the mask did.
    std::uint32_t turn_pending_bits = 0;
    long watchdog_ms               = 60000;
    // Layers the arena's marks have stayed set because a turn had not landed yet. Printed instead of
    // the old `tail=` so the panel says whether the deferral is steady state or a stall.
    std::uint64_t settle_deferred_layers = 0;
    // The watchdog's state (ledger 104): the wait that is in progress, and the supervisor that watches
    // its deadline. `wd_wait_deadline` at 0 means nothing is waiting.
    std::thread wd_thread;
    std::mutex wd_mutex;
    std::atomic<bool> wd_stop{false};
    std::atomic<long long> wd_wait_start{0};
    std::atomic<long long> wd_wait_deadline{0};
    std::atomic<const char*> wd_wait_what{nullptr};
    std::size_t watchdog_slab = 0;
    std::vector<cudaEvent_t> staging_slab_event;
    std::vector<std::uint8_t> staging_slab_armed;
    // port (sm_89), ledger 103: expert copies have their own stream.
    //
    // Before this, `progress()` submitted a turn's copies on the stream `prepare()` was handed, i.e.
    // the caller's compute stream (`expert_stream.cpp` passes `execution.stream`). Everything on one
    // stream is one FIFO: the copies queued behind the previous layer's routed GEMM and the next
    // layer's GEMM queued behind the copies, so the copy engine and the SMs were strictly exclusive
    // and the link was busy ~15% of a prefill layer (ledger 102). The shape here is Strata's
    // (prefill.cpp:2512 creates a non-blocking copy stream, :4739 issues the copies on it, :4930 the
    // consumer only waits on an event, :4737 recycles a slot with a wait on the copy stream).
    //
    // Two dependencies replace the FIFO, both expressed as events and neither as a host wait:
    //  - consumer -> copy: a copy may overwrite a pool slot the compute stream is still reading (the
    //    previous layer's routed GEMM reads the very slots this layer refills). `consumer_event` is
    //    recorded on the caller's stream just before a turn's copies are submitted, and the copy
    //    stream waits on it. Without this the two streams would race on the pool.
    //  - copy -> consumer: `turn_event` is recorded on the copy stream after the turn's copies and
    //    the caller's stream waits on it, so the GEMM that reads them is ordered after them without
    //    the host ever blocking.
    cudaStream_t copy_stream    = nullptr;
    std::vector<cudaEvent_t> turn_event;      // copy stream: this turn's copies have landed
    std::vector<std::uint8_t> turn_event_armed;
    std::size_t last_turn_event = 0;
    bool last_turn_event_armed  = false;
    cudaEvent_t consumer_event  = nullptr;
    // True while the caller's stream is being captured (expert addresses frozen into a graph). A copy
    // on a foreign stream, or a wait on an event recorded outside the capture, is not capturable, so
    // the old single-stream shape is kept there and nothing about a frozen run changes.
    bool capture_active = false;
    // Per-prepare opt-in for a caller whose stream is already a dedicated transfer stream. Copies
    // then stay in that stream's FIFO and no cross-stream consumer/turn events are recorded. This
    // is deliberately narrower than NINFER_UPLOAD_COPY_STREAM=0: ordinary compute-stream callers
    // keep the copy/compute overlap.
    bool copies_on_caller_stream = false;
    // One line a process, so a measured run states the topology it measured.
    bool copy_stream_reported = false;
    // Experts moved on the last progress() turn, for the path controller's miss estimate.
    std::uint32_t last_staged = 0;
// Incremented on every set_resident() that changed something (see layout_generation()).
std::uint64_t layout_generation = 0;
// ... and once per changed bank, which is the only form a per-bank publisher can compare against.
std::vector<std::uint64_t> bank_generation;
    std::array<cudaEvent_t, kStagingRing> staging_event{};
    std::vector<std::size_t> staging_used;
    // port (sm_89): the stream the consumer runs on. Uploads queued there are ordered before the
    // kernels that read them, so a Host-replica upload needs no barrier at all.
    cudaStream_t upload_stream = nullptr;
    // True when experts come from the artifact and therefore pass through the shared staging
    // buffer, whose slots cannot be reused until their copy has landed.
    bool staging_needed = false;
    // Which path each upload actually took, so the timing can say what the collect phase was
    // doing instead of inferring it from a constructor flag.
    std::uint64_t stat_direct = 0;
    std::uint64_t stat_staged = 0;
    std::uint64_t stat_views  = 0;
    std::uint64_t stat_arena  = 0;
    std::uint64_t stat_arena_experts = 0;
    std::uint64_t stat_arena_probes  = 0;
    std::uint64_t stat_file_experts  = 0;
    double stat_read_us              = 0.0;
    // Ledger 110 (item B): the data-path invariant, counted at the one place bytes enter VRAM.
    //   stat_ram_bytes  - copied out of a RAM-resident copy (the host tier's arena, or the read-ahead
    //                     ring that was filled from it). This is the SSD -> RAM -> VRAM leg B describes.
    //   stat_ssd_bytes  - copied out of an on-demand artifact read: a span memcpy off the mapping, a
    //                     buffered read_entry, or a cover read. Any non-zero value here is a violation
    //                     of B on the upload critical path.
    //   stat_ondemand   - how many uploads took their bytes that way (an upload, not a byte count).
    // The turn_* copies are the same three as the last upload turn, which is what "per turn" means.
    std::uint64_t stat_ram_bytes   = 0;
    std::uint64_t stat_ssd_bytes   = 0;
    std::uint64_t stat_ondemand    = 0;
    // P3q: turns whose picked address was gone by submit time (the publish refuses them).
    std::uint64_t stat_stale_publishes = 0;
    std::uint64_t turn_ram_bytes   = 0;
    std::uint64_t turn_ssd_bytes   = 0;
    std::uint64_t turn_ondemand    = 0;
    std::uint64_t turn_uploads     = 0;
    // Counted at the one place every upload passes through, so the figure cannot disagree with the
    // batch it describes the way the per-branch counters did.
    std::uint64_t stat_push = 0;
    // Q52: API submissions, which is the number "one submit per layer" is about. `stat_push` counts
    // slices and stays near 11.6 by construction (six planes an expert); a batch of those slices is
    // one submission, and that is what the driver is asked to do.
    std::uint64_t stat_submits = 0;
    // Reused across layers. Allocating these per call looked free and was not: a split layer pays
    // the upload turn forty times a token, and on this allocator seventy-two entries of scratch is
    // most of the collect budget on a layer that only has one expert to move.
    std::vector<UploadOp> upload_ops;
    // One turn's host copies, filled by upload_one and run by CopyPool (see its comment).
    std::vector<CopyJob> deferred_copies;
    std::vector<void*> upload_destinations;
    std::vector<const void*> upload_sources;
    std::vector<std::size_t> upload_sizes;
    // Ledger 119: the staging preparer. Item 118 measured both halves of the upload leg on ONE thread
    // - the host memcpy into the pinned slab (~35 GB/s, `one`+`run` of the [upload] line) and the DMA
    // out of the slab (~13 GB/s, the wait) - and both inside the GPU-idle window, so a layer paid
    // their sum: 467.7 MB / (1/35 + 1/13) = 10.1 GB/s. The preparer thread takes the memcpy half, so
    // the two run side by side and the leg is bounded by the DMA.
    //
    // WHAT IT MAY TOUCH: bytes. Its whole job is to land a turn's images in that turn's pinned slab
    // (from the RAM tier, from the artifact mapping, or - when the RAM tier cannot hold the set -
    // from the SSD through the reader's deep queue). It never names a slot: the pick, the seat tables
    // (`set_resident_experts` / `place_window`, expert_cache.cpp:1181-1274), `begin_step` (:1267) and
    // `window_frozen` (:1136) all stay on the step thread, which is the invariant item 118 broke by
    // warming seats from a second thread.
    //
    // WHAT IT MAY WAIT ON: nothing that is also waiting on it. The only cross-thread wait is the
    // promise below (mutex + condition variable on `done`), and the slab-reuse wait stays on the step
    // thread where the events are recorded, one turn before the clip that would need it.
    //
    // READINESS IS PER BLOCK (item 119's ordering rule). A block is one contiguous range of a turn's
    // staging slab that the turn's copy list reads, and it is written by exactly one mechanism: one
    // CopyPool job list, or one artifact read. Each carries its own promise, so the submit half can
    // name precisely the bytes its DMA consumes. A single flag per turn (let alone per layer or per
    // step) is what let a half-filled block be DMA'd; a single flag per layer is what produced
    // item 118's layer-10 invalid route id.
    struct StageBlock {
        std::mutex mutex;
        std::condition_variable done_cv;
        bool done    = false; // the bytes are in the slab
        bool failed  = false;
        std::string failure;

        void complete() {
            {
                std::lock_guard<std::mutex> guard(mutex);
                done = true;
            }
            done_cv.notify_all();
        }
        void fail(std::string what) {
            {
                std::lock_guard<std::mutex> guard(mutex);
                done    = true;
                failed  = true;
                failure = std::move(what);
            }
            done_cv.notify_all();
        }
        [[nodiscard]] bool is_done() {
            std::lock_guard<std::mutex> guard(mutex);
            return done;
        }
        // The one cross-thread wait of this design: a promise for the bytes a DMA consumes. It is not
        // a device sync and it names no stream. Throws when the block could not be filled, so a turn
        // is never submitted with a hole in it.
        void wait() {
            std::unique_lock<std::mutex> lock(mutex);
            done_cv.wait(lock, [&] { return done; });
            if (failed) { throw std::runtime_error(failure); }
        }
    };
    // task93: owns one picked turn's pool-arena lease token until it is handed to the per-slab owner
    // table at submit. If the turn is destroyed before that hand-off (an exception in the pick loop
    // or a never-submitted turn at teardown), this releases the token; no core caller can strand it.
    struct ArenaLeaseToken {
        const ExpertArenaSource* source = nullptr;
        std::uint64_t token = 0;
        ~ArenaLeaseToken() {
            if (source != nullptr && token != 0) {
                const_cast<ExpertArenaSource*>(source)->release_leases(token);
            }
        }
    };
    struct StageRead {
        const ExpertFileEntry* entry = nullptr;
        std::byte* destination       = nullptr;
        std::size_t bytes             = 0;
        // V13-BF: which (bank, expert) these bytes are, so the read side can offer them back to the
        // RAM tier. The key the pick already has; carried because the preparer only sees entries.
        std::uint32_t bank   = 0;
        std::uint32_t expert = 0;
    };
    struct StageTurn {
        std::size_t turn     = 0;
        std::size_t slab     = 0;
        std::size_t slab_base = 0;
        std::vector<CopyJob> copies;                        // RAM/artifact -> pinned slab (CopyPool)
        std::vector<std::shared_ptr<StageBlock>> copy_blocks; // one per copy job, same order
        std::vector<StageRead> reads;                       // SSD -> pinned slab (deep queue)
        std::vector<std::shared_ptr<StageBlock>> read_blocks; // one per read, same order
        std::vector<std::size_t> slots;                     // slab offsets this turn wrote
        // Carried to the submit half, which runs in a later progress() call.
        std::vector<UploadOp> ops;
        // Ledger 119: the experts this turn completes. Their `ready` flag is published by the submit
        // half, after the DMA has been issued on the copy stream and the consumer stream told to wait
        // for it - never at pick time, which is up to `stage_depth-1` turns earlier.
        std::vector<ExpertCacheKey> publish;
        // P3q: the pool slot each `publish` entry was ADDRESSED to when this turn was picked. The
        // submit runs a turn or more later; if the entry's slot has MOVED by then (the next layer's
        // install can re-seat it), the DMA landed at the old address and the key must not be published
        // ready - a ready key whose bytes are elsewhere is exactly the pumped arm's wrong token.
        std::vector<std::uint32_t> publish_slots;
        // task93: leases this turn took from the host arena. They are moved to the per-slab owner
        // table at submit (the guard token is zeroed there) and released when the turn event lands
        // (release_slab_lease).
        std::uint64_t arena_token = 0;
        std::shared_ptr<ArenaLeaseToken> arena_lease;
        std::size_t picked = 0;
        std::uint64_t bytes = 0;
        // Ledger 305: the asynchronous hand-off. `ready_ev` is the read-done signal the PREPARER
        // records after this turn's slab is filled. The layer thread enqueues the DMA before that
        // record exists and puts a `cudaStreamWaitEvent` on it ahead of the copies, so the copy engine
        // - not the host - waits for the read. A turn whose ops the layer thread issued itself leaves
        // `async_turn` false and keeps the blocking `stage_wait_blocks`.
        cudaEvent_t ready_ev   = nullptr;
        bool async_turn        = false;
        // Ledger 305: the GPU-side half of the hand-off. `gate_index` selects a mapped-pinned word and
        // `gate_gen` is the value the copy stream waits for; the preparer stores it when the fill ends.
        std::size_t gate_index = 0;
        std::uint32_t gate_gen = 0;
        // Turn-level "the preparer attempted every block": the ahead decision reads this; the
        // ordering rule reads the blocks themselves.
        std::mutex mutex;
        std::condition_variable done_cv;
        bool done = false;
        std::string failure;
    };
    std::deque<std::shared_ptr<StageTurn>> stage_queue;    // handed to the preparer, FIFO
    // Picked but not yet submitted, in pick order. A turn is removed by the submit that issued its
    // copy list; the depth is bounded by `stage_depth - 1` so the slab a pick is about to write was
    // already submitted `upload_turns` turns ago (see pick_upload_turn).
    std::deque<std::shared_ptr<StageTurn>> stage_inflight;
    std::thread stage_thread;
    std::mutex stage_mutex;
    std::condition_variable stage_cv;
    bool stage_stop    = false;
    bool stage_enabled = false;
    std::size_t stage_depth = 2;
    std::uint64_t pick_turn_no = 0;
    // Ledger 305: `NINFER_UPLOAD_ASYNC` replaces the submit's blocking `stage_wait_blocks` with a
    // mapped-pinned word the preparer stores when the slab is filled; the copy stream is parked on
    // `cuStreamWaitValue32` for that word, so the device waits and the host does not.
    bool upload_async = false;
    // One word per slab: a turn's word is reused only after `upload_turns` turns, by which time the
    // wait for the earlier generation is long past (the slab cannot be refilled before its copy
    // landed), so a late store can never release an older wait.
    std::uint32_t* async_flags_host = nullptr;
    CUdeviceptr async_flags_device  = 0;
    std::uint64_t async_gen = 0;
    // Ledger 305: a preparer failure that lands after the turn's submit cannot be thrown there (the
    // DMA is already queued), so it is sticky and rethrown by the next prepare, before that layer's
    // GEMM reads anything.
    void note_async_failure(const std::string& failure) {
        std::lock_guard<std::mutex> guard(async_failure_mutex);
        if (async_failure.empty()) { async_failure = failure; }
    }
    void throw_async_failure() {
        std::string failure;
        {
            std::lock_guard<std::mutex> guard(async_failure_mutex);
            failure = async_failure;
        }
        if (!failure.empty()) { throw std::runtime_error(failure); }
    }
    std::mutex async_failure_mutex;
    std::string async_failure;
    std::uint64_t stat_async_turns = 0;
    // Evidence: the leg the preparer took off the layer thread, and the SSD quarter of it.
    std::uint64_t stat_stage_turns      = 0;
    std::uint64_t stat_stage_copy_bytes = 0;
    double stat_stage_copy_seconds      = 0.0;
    std::uint64_t stat_stage_ssd_bytes  = 0;
    double stat_stage_ssd_seconds       = 0.0;
    double stat_stage_wait_seconds      = 0.0;
    // port (sm_89): the pool is a VMM reservation rather than one cudaMalloc, so whole segments can
    // be handed back to the driver while the pool is alive. Every expert offset indexes into this
    // reservation, so shrinking the pool never moves a published entry.
    static constexpr std::size_t kSegmentBytes = 8u << 20;
    std::unique_ptr<VmmPool> pool;
    // port (sm_89): the pool is one flat slot space. Every expert lives at `slot * slot_bytes`
    // measured from the reservation's base, so no address is derived from a window number. Slots
    // are handed out from one shared free list rather than to fixed per-bank ranges: a bank's
    // resident set can then grow or shrink on demand instead of being pinned to a share of the
    // pool that another layer may be short of.
    std::uint64_t slot_cap   = 0; // slots one bank is expected to hold (the split hint)
    std::uint64_t slots_max  = 0; // slots the reservation can back
    std::uint64_t slots_live = 0; // slots backed by device memory right now
    std::vector<std::size_t> first; // flat entry index of each bank's expert 0
    std::vector<Entry> entries;
    std::vector<ExpertCacheKey> required;
    std::uint64_t used = 0, uploads = 0, evictions = 0, epoch = 0, hits = 0;
    std::uint64_t slot_bytes = 0;
    // port (sm_89): heterogeneous banks. A bank's expert image has its own padded width, and a
    // single stride charges the widest bank to every slot. On the 35B-A3B MTP artifact that is 40
    // banks at 1.875 MiB plus the MTP layer at 3.25 MiB; the uniform stride turned an 18.8 GiB pool
    // into 5,774 of 10,496 resident experts (prefill 127.8 tok/s). When the banks disagree the slot
    // space is priced per bank: bank b owns a contiguous run at its own stride, laid out as
    // [every bank's live run][every bank's spare run]. Live ids stay below slots_live and spares
    // above it, so the mapped range is still a prefix and a resize only moves the ids at the edge.
    bool per_bank_layout = false;
    std::vector<std::uint64_t> bank_stride;    // padded expert width per bank, 0 when resident
    std::vector<std::uint32_t> bank_slot_base; // first slot id of the bank's live run
    std::vector<std::uint32_t> bank_slot_max;  // ids the bank's ceiling can back
    std::vector<std::uint32_t> bank_slot_live; // ids the bank has backed right now
    std::vector<std::vector<std::uint32_t>> bank_free; // per-bank free ids (live run first)
    // Ledger 111: the seat window. Empty and unreferenced unless `layer_window` is set, so the
    // default path stays the static equal partition it has always been.
    bool layer_window = true;  // V13-AV: default on, see the env default below
    // Ledger 295: NINFER_RING_KEEP, a pass ring that never evicts a layer it already placed.
    bool ring_keep_ = false;
    // V13 P0.6b (NINFER_EXPERT_RESIDENCY): how a decode step keeps its hot set across steps.
    //   window - ledger 111 unchanged: the install asks the class for the step's seats and a
    //            window may move (and evict a class-mate WHOLE) on every step.
    //   hot    - while a decode token runs the window is nailed to the bank's static home run, so
    //            a hit stays a hit across steps; the shortfall eviction order is the old lowest id.
    //   lru    - `hot` plus least-recently-used shortfall eviction inside the home run.
    // `hot` is the default (P0.6b); `NINFER_EXPERT_RESIDENCY=window` restores ledger 111 exactly.
    enum ResidencyMode { kResidencyWindow = 0, kResidencyHot = 1, kResidencyLru = 2 };
    ResidencyMode residency        = kResidencyWindow;
    bool          decode_pinned    = false; // P0.6b: set by the model on a decode token
    std::vector<std::vector<std::uint64_t>> last_use;   // bank -> expert -> last use tick
    std::uint64_t use_tick         = 0;     // monotonic, one per expert use
    std::uint64_t settle_moves     = 0;     // banks re-seated by the home pass (cumulative)
    std::uint64_t shortfall_evicts = 0;     // residents dropped to seat a step's set
    std::uint32_t ring_peak_banks = 0; // high-water mark of banks with a live window
    std::vector<std::uint64_t> class_stride;             // per stride class
    std::vector<std::uint32_t> class_base, class_end;    // per class, live id range
    std::vector<std::vector<std::uint32_t>> class_banks; // per class, its banks in id order
    std::vector<std::uint32_t> win_class;                // bank -> stride class
    std::vector<std::uint32_t> win_start, win_count;     // bank -> live window [start, start+n)
    std::vector<std::uint8_t> protect;                   // bank -> holds seats the current step wants
    std::vector<std::uint64_t> slot_offset;    // slot id -> byte offset in the reservation
    std::vector<std::uint32_t> slot_owner;     // slot id -> bank
    // 0 free, 1 prediction region, 2 fixed ring. One array for both roles: a slot is at most one.
    static constexpr std::uint8_t kRoleNone = 0, kRolePrefetch = 1, kRoleRing = 2;
    std::vector<std::uint8_t> slot_role;
    // Global slot of each expert, or kAbsentSlot when the pool does not hold it. A fully resident
    // bank keeps the identity, which is what lets a captured graph address expert i directly.
    std::vector<std::vector<std::uint32_t>> slot_of;
    // Every slot not owned by an expert. Free slots are shared: a bank that drops experts releases
    // them here and another bank's next resident set may take them.
    std::vector<std::uint32_t> free_slots;
    // How many experts of each bank own a slot right now.
    std::vector<std::uint32_t> resident_count;
    // A1: the two table segments' generations, per bank. `step_gen` moves on any set change and is
    // what the per-step segment is checked against; `hot_gen` moves only when the hot membership
    // does, so a boundary re-placement cannot make the per-step check fail.
    std::vector<std::uint64_t> hot_gen, step_gen, prefetch_gen;
    std::vector<std::vector<std::uint32_t>> prev_hot; // sorted hot set at the last decision
    // P3.7: static placement. When armed, a bank's resident set is decided once (stride-sampled
    // over the bank's experts, clamped to the seats the policy already allows) and never re-seated,
    // so every expert the pool holds keeps one slot for the whole process. A route that misses the
    // frozen set is served by the host leg (P4.6a) instead of evicting a resident.
    bool static_place = false;
    std::vector<std::vector<std::uint32_t>> static_set; // bank -> frozen resident list
    std::vector<std::uint8_t> static_ready;             // bank -> installed once
    // Q30/P6: the prediction region - slots reserved at the top of the pool, never handed to a
    // resident set. Separate from the spill ring on purpose: the ring holds exactly this step's
    // misses (C1) and is sized from the widest step (B4), while predictions belong to the NEXT layer;
    // sharing would make them the oldest arrivals, i.e. the first thing FIFO drops.
    std::uint32_t prefetch_per_bank = 0;
    // The prediction region, per bank: the slot ids this bank reserved for it, carved exactly the way
    // the ring is (each bank from its own free list). A slot id therefore always belongs to one bank,
    // which is what lets a per-bank stride address it without a global region base.
    std::vector<std::vector<std::uint32_t>> prefetch_slots;
    std::vector<std::vector<std::uint32_t>> prefetch_owner;   // bank -> region index -> expert
    std::vector<std::uint32_t> prefetch_cursor;               // bank -> next region index to reuse
    // Q20: fixed ring slots per bank, taken from the bank's own free list by configure_ring().
    std::vector<std::vector<std::uint32_t>> ring_slots;
    // Ledger 294: the independent ring (NINFER_RING2). It used to be a local in expert_pin_probe;
    // the buffer and the geometry that addresses it now live here, so there is one home for both.
    void* ring = nullptr;
    std::uint64_t ring_layer_bytes = 0;
    std::uint32_t ring_banks = 0;
    std::vector<RingRun> ring_runs;
    // Ledger 295: which experts the last feed of each (layer, bank) actually put in the ring, so the
    // published table names only rows that were written for that layer. One bitmap a run, cleared
    // per feed; empty until the ring is allocated.
    std::vector<std::vector<std::uint8_t>> ring_valid;
    // V13 P3f: one byte per layer, set once that layer's complement feed was issued (synchronously
    // or ahead). See ring_layer_fed() for why it is not on ExpertStream.
    std::vector<std::uint8_t> ring_fed_stamp;
    std::uint64_t ring_entry_of[3] = {0, 0, 0};
    // Ledger 301: the ring's start row per bank - the pool's own seat count for that bank, read the
    // way resident_capacity(bank) reads it. One entry a (layer, bank), in the pool's bank order, so
    // `at = layer * ring_banks + bank` names both `files` and this table. Empty until build_ring_first.
    std::vector<std::uint32_t> ring_first_;
    std::size_t ring_pinned_runs = 0;
    // Ledger 294 (this step): the ring's per-bank offset table is Device-resident and cache-owned.
    // It is allocated once with the ring (512 entries x 8 B a bank) and reused every layer; the
    // publisher only rewrites the host mirror and queues a 4 KiB H2D. `ring_offset_mirror` is the
    // same shape on the host, one 512-entry row a bank.
    void* ring_offset_table = nullptr;
    std::vector<std::uint64_t> ring_offset_mirror;
    // One event a layer, indexed layer & 7, recorded after that layer's feed and table copies so the
    // consumer can be ordered after them without a host wait. Bits mark events the arena still has
    // to settle; eight slots give the settle query several layers of slack before a re-record.
    std::array<cudaEvent_t, 8> ring_ready_event{};
    std::uint32_t ring_pending_bits = 0;
    bool ring_copy_queued = false;
    cudaEvent_t ring_compute_event = nullptr;
    // task-94: owner tokens for the arena leases a ring feed takes. A feed stores its token per
    // layer until ring_wait_ready() moves it to the event slot (layer & 7); that event is recorded
    // after every DMA of the feed, and release_ring_slot_lease() drops the token only when it has
    // landed. Ring tokens stay below 1<<62 (legacy) and the pool's top-bit namespace.
    std::vector<std::uint64_t> ring_feed_token;
    std::array<std::uint64_t, 8> ring_ready_token{};
    std::uint64_t ring_lease_seq = 0;
    std::uint64_t next_ring_lease_token() noexcept {
        do {
            ++ring_lease_seq;
        } while (ring_lease_seq == 0 || ring_lease_seq >= (std::uint64_t{1} << 62));
        return ring_lease_seq;
    }
    void release_ring_slot_lease(std::size_t bit) {
        if (bit >= ring_ready_token.size()) { return; }
        const auto token = ring_ready_token[bit];
        ring_ready_token[bit] = 0;
        if (token != 0 && arena_source != nullptr) {
            const_cast<ExpertArenaSource*>(arena_source)->release_leases(token);
        }
    }
    std::uint64_t* ring_table_row(std::uint32_t bank) {
        return static_cast<std::uint64_t*>(ring_offset_table) +
               std::size_t(bank) * std::size_t(kRingResident + kRingCompl);
    }
    // Ledger 300: the feed's stager, in the shape of Strata's prefill Stager (prefill.cpp:1126).
    //
    // The feed used to do the pageable -> ring leg in its caller, one cudaMemcpyAsync per expert:
    // 1023 experts a layer at ~600 KiB each measured 323 ms (1.9 GB/s). Two costs sit on that leg.
    // The visible one is the driver's bounce: a pageable source is copied through the driver's own
    // staging buffer on the submitting thread, so the copy engine has nothing queued while a ~600 KiB
    // memcpy runs. The other is underneath: the 33 GiB host arena's pages are cold by the time a layer
    // reads them (measured in-process - the first pass over 64 slots reads at 1.5 GB/s, the second at
    // 14-27 GB/s), so the read itself is page-fault bound on this tier.
    //
    // Strata's shape removes the first: a small pool of background threads copies pageable -> pinned,
    // and the launching thread only waits for a buffer's content, queues its DMA and records the
    // buffer's completion event, so the engine always has the next transfers queued. The second cost
    // stays where it lives (the host tier) and is what bounds the layer once the bounce is gone.
    //
    // Buffer i is reused by job i + kRing only after the DMA that last read it (recorded on the copy
    // stream) has completed; that is what the per-buffer event is for. The job's buffer index is its
    // index in the layer's job list modulo kRing, so the guard is one watermark plus one event wait.
    struct RingStager {
        static constexpr int kRing = 64; // V13: deeper ring (was 16) so the pump rarely waits a slot's DMA (Strata's STRATA_STAGER_RING)
        struct Job {
            // Either a pointer into the pageable arena (copied by a worker) or an artifact entry the
            // worker reads through the page cache; exactly one of them is set.
            const std::byte* src         = nullptr;
            const ExpertFileEntry* entry = nullptr;
            // V13 P3j: a job whose source is already locked and device-aliased names the device
            // address here. No worker touches it and no staging buffer is used: the copy engine reads
            // the tier's resident bytes directly, so the layer thread only queues the transfer.
            const void* dma_src = nullptr;
            // `read_bytes` is what the worker puts in the buffer; `dma_bytes` is what the caller
            // copies out of it. The ring row is the artifact's packed stride, while an entry image
            // may carry a trailing alignment tail the kernel never addresses.
            std::size_t read_bytes = 0;
            std::size_t dma_bytes  = 0;
            std::uint64_t ring_offset = 0;
            std::uint32_t layer  = 0;
            std::uint32_t expert = 0;
        };
        static constexpr std::size_t kNoJob = ~std::size_t{0};

        std::array<void*, kRing> buf{};
        std::array<bool, kRing> pinned{};
        std::vector<std::vector<std::byte>> pageable; // the fallback when nothing can be pinned
        std::array<cudaEvent_t, kRing> dma_done{};
        std::uint64_t capacity = 0; // bytes each buffer holds
        std::vector<Job> jobs;
        std::unique_ptr<std::atomic<std::uint8_t>[]> ready;
        std::size_t ready_cap = 0;
        // gen << 32 | next index: a claim is a CAS on the generation it woke for, so a worker late
        // from the previous layer can never take a job of this one.
        std::atomic<std::uint64_t> head{0};
        std::atomic<std::size_t> issued{0}; // watermark: jobs whose DMA the caller has queued
        std::atomic<int> active{0};
        std::uint64_t gen = 0;
        bool quit = false;
        std::mutex mutex;
        std::condition_variable cv;
        std::vector<std::thread> threads;
        const ExpertBlobReader* reader = nullptr;
        std::atomic<long long> stage_ns{0}; // memcpy (and artifact read) time spent in workers
        std::atomic<bool> failed{false};
        std::string failure_message;
        std::mutex failure_mutex;
        bool pageable_reported = false;
        bool started = false;
        // V13 P3: the L+1-ahead feed. `run_async` hands the layer's DMA queueing to this pump so the
        // layer thread returns to its compute; `layer_done_ev` is recorded on the copies stream after
        // the last DMA of the layer is queued, and `ring_wait_ready` makes the consumer stream wait on
        // it. With the pump running under layer L's own GEMM, the wait at L+1 finds the DMAs already
        // in flight (or done) instead of paying the queueing time on the layer thread.
        std::thread pump;
        cudaEvent_t layer_done_ev = nullptr;
        bool async_used = false;   // a run_async layer is queued and not yet consumed by a wait
        bool pumped    = false;    // the pump queued every job of the last async layer

        void start(const ExpertBlobReader* blob_reader, int thread_count) {
            if (started) { return; }
            reader  = blob_reader;
            started = true;
            for (int i = 0; i < kRing; ++i) {
                if (dma_done[std::size_t(i)] != nullptr) { continue; }
                const cudaError_t status =
                    cudaEventCreateWithFlags(&dma_done[std::size_t(i)], cudaEventDisableTiming);
                if (status != cudaSuccess) {
                    throw std::runtime_error(std::string("expert ring stager event: ") +
                                             cudaGetErrorString(status));
                }
            }
            int n = thread_count;
            if (n < 1) { n = 1; }
            if (n > 8) { n = 8; }
            if (layer_done_ev == nullptr) {
                const cudaError_t status =
                    cudaEventCreateWithFlags(&layer_done_ev, cudaEventDisableTiming);
                if (status != cudaSuccess) {
                    throw std::runtime_error(std::string("expert ring layer event: ") +
                                             cudaGetErrorString(status));
                }
            }
            for (int t = 0; t < n; ++t) { threads.emplace_back([this] { work(); }); }
        }

        void stop() {
            if (!started) { return; }
            if (pump.joinable()) { pump.join(); }
            finish();
            {
                std::lock_guard<std::mutex> guard(mutex);
                quit = true;
            }
            cv.notify_all();
            for (auto& thread : threads) {
                if (thread.joinable()) { thread.join(); }
            }
            threads.clear();
            if (layer_done_ev != nullptr) {
                (void)cudaEventDestroy(layer_done_ev);
                layer_done_ev = nullptr;
            }
            for (int i = 0; i < kRing; ++i) {
                if (dma_done[std::size_t(i)] != nullptr) {
                    (void)cudaEventDestroy(dma_done[std::size_t(i)]);
                    dma_done[std::size_t(i)] = nullptr;
                }
                if (buf[std::size_t(i)] != nullptr && pinned[std::size_t(i)]) {
                    (void)cudaFreeHost(buf[std::size_t(i)]);
                }
                buf[std::size_t(i)] = nullptr;
            }
            pageable.clear();
            capacity = 0;
            started  = false;
        }

        // Grow the ring so every buffer can hold the widest entry this layer feeds. Called before a
        // layer's jobs are published, after the previous layer's jobs finished; the old buffers can
        // still be read by DMAs already queued, so every event is drained first. Two or three
        // growths total (the widest entry seen), so this is not a hot path.
        void grow(std::uint64_t bytes) {
            if (bytes <= capacity) { return; }
            for (int i = 0; i < kRing; ++i) {
                if (dma_done[std::size_t(i)] != nullptr) {
                    (void)cudaEventSynchronize(dma_done[std::size_t(i)]);
                }
            }
            for (int i = 0; i < kRing; ++i) {
                if (buf[std::size_t(i)] != nullptr && pinned[std::size_t(i)]) {
                    (void)cudaFreeHost(buf[std::size_t(i)]);
                }
                buf[std::size_t(i)] = nullptr;
            }
            pageable.assign(kRing, {});
            const std::size_t size =
                (static_cast<std::size_t>(bytes) + 65535u) & ~std::size_t{65535};
            for (int i = 0; i < kRing; ++i) {
                void* slot = nullptr;
                if (cudaHostAlloc(&slot, size, cudaHostAllocDefault) == cudaSuccess) {
                    buf[std::size_t(i)]    = slot;
                    pinned[std::size_t(i)] = true;
                } else {
                    (void)cudaGetLastError();
                    pageable[std::size_t(i)].assign(size, std::byte{0});
                    buf[std::size_t(i)]    = pageable[std::size_t(i)].data();
                    pinned[std::size_t(i)] = false;
                    if (!pageable_reported) {
                        pageable_reported = true;
                        std::fprintf(stderr,
                                     "[ring2] stager: pinned buffer refused (%zu MiB), staging "
                                     "through pageable buffers\n",
                                     size >> 20);
                        std::fflush(stderr);
                    }
                }
            }
            capacity = size;
        }

        // No job of the published generation is running after this.
        void finish() {
            head.store(gen << 32, std::memory_order_release); // n = 0: nothing more to claim
            issued.store(std::size_t{1} << 30, std::memory_order_release);
            while (active.load(std::memory_order_acquire) != 0) { std::this_thread::yield(); }
        }

        std::size_t claim(std::uint64_t g) {
            std::uint64_t cur = head.load(std::memory_order_acquire);
            for (;;) {
                if ((cur >> 32) != g) { return kNoJob; }
                const std::size_t next = static_cast<std::size_t>(cur & 0xffffffffu);
                if (next >= jobs.size()) { return kNoJob; }
                if (head.compare_exchange_weak(cur, cur + 1, std::memory_order_acq_rel,
                                               std::memory_order_acquire)) {
                    return next;
                }
            }
        }

        // Publishes one layer's copies and returns after every DMA of it is queued. `dma_wait_ms`
        // accumulates the caller's waits on a buffer's previous DMA - the number that proves the
        // memcpy is no longer on this thread.
        void run(std::vector<Job>&& list, void* ring_base, cudaStream_t copies,
                 double& dma_wait_ms) {
            if (pump.joinable()) { pump.join(); }
            finish();
            jobs              = std::move(list);
            const std::size_t count = jobs.size();
            if (count == 0) { return; }
            if (ready_cap < count) {
                ready_cap = count * 2;
                ready.reset(new std::atomic<std::uint8_t>[ready_cap]);
            }
            for (std::size_t i = 0; i < count; ++i) {
                ready[i].store(0, std::memory_order_relaxed);
            }
            issued.store(0, std::memory_order_relaxed);
            {
                std::lock_guard<std::mutex> guard(mutex);
                ++gen;
                head.store(gen << 32, std::memory_order_release);
            }
            cv.notify_all();
            try {
                for (std::size_t i = 0; i < count; ++i) {
                    while (ready[i].load(std::memory_order_acquire) == 0) {
                        std::this_thread::yield();
                    }
                    if (failed.load(std::memory_order_acquire)) {
                        std::string message;
                        {
                            std::lock_guard<std::mutex> guard(failure_mutex);
                            message = failure_message;
                        }
                        throw std::runtime_error("expert ring feed stage: " + message);
                    }
                    const Job& job = jobs[i];
                    const std::size_t slot = i % std::size_t(kRing);
                    // V13 P3e: the host-side wait on this slot's previous DMA moved to the worker
                    // (work(), just before it writes the bytes). Keeping it here too serialised the
                    // queue on the copy engine: a seven-step sweep measured 16.9 GB/s with it and
                    // 20.5-21.1 GB/s without, at the same buffer safety.
                    (void)dma_wait_ms;
                    const cudaError_t status =
                        cudaMemcpyAsync(static_cast<std::byte*>(ring_base) + job.ring_offset,
                                        buf[slot], job.dma_bytes, cudaMemcpyHostToDevice, copies);
                    if (status != cudaSuccess) {
                        throw std::runtime_error(std::string("expert ring feed copy: ") +
                                                 cudaGetErrorString(status));
                    }
                    if (dma_done[slot] != nullptr) { (void)cudaEventRecord(dma_done[slot], copies); }
                    issued.store(i + 1, std::memory_order_release);
                }
            } catch (...) {
                // The workers must not be left waiting for a watermark that will never move.
                finish();
                throw;
            }
            finish();
        }

        // V13 P3: the same layer, with the DMA queueing on `pump` instead of the caller. The caller
        // starts it, goes back to its own compute, and joins at the next layer's wait. `layer_done_ev`
        // is recorded on the copies stream once the last DMA is queued; the consumer stream waits on
        // it (see make_consumer_wait), so the DMAs of the ahead layer complete while this layer's GEMM
        // runs.
        void run_async(std::vector<Job>&& list, void* ring_base, cudaStream_t copies) {
            if (pump.joinable()) { pump.join(); }
            finish();
            jobs              = std::move(list);
            const std::size_t count = jobs.size();
            if (count == 0) { return; }
            if (ready_cap < count) {
                ready_cap = count * 2;
                ready.reset(new std::atomic<std::uint8_t>[ready_cap]);
            }
            for (std::size_t i = 0; i < count; ++i) {
                ready[i].store(0, std::memory_order_relaxed);
            }
            issued.store(0, std::memory_order_relaxed);
            {
                std::lock_guard<std::mutex> guard(mutex);
                ++gen;
                head.store(gen << 32, std::memory_order_release);
            }
            cv.notify_all();
            async_used = true;
            pump = std::thread([this, ring_base, copies, count] {
                std::size_t i = 0;
                for (; i < count; ++i) {
                    while (ready[i].load(std::memory_order_acquire) == 0) {
                        if (failed.load(std::memory_order_acquire)) { break; }
                        std::this_thread::yield();
                    }
                    if (failed.load(std::memory_order_acquire)) { break; }
                    const Job& job = jobs[i];
                    const std::size_t slot = i % std::size_t(kRing);
                    // V13 P3e: same as run(); the worker waits on this slot before overwriting it.
                    (void)cudaMemcpyAsync(static_cast<std::byte*>(ring_base) + job.ring_offset,
                                          buf[slot], job.dma_bytes, cudaMemcpyHostToDevice, copies);
                    if (dma_done[slot] != nullptr) { (void)cudaEventRecord(dma_done[slot], copies); }
                    issued.store(i + 1, std::memory_order_release);
                }
                // Always record it, even after a failure: a consumer that waits on a never-recorded
                // event would hang instead of seeing the layer's error.
                if (layer_done_ev != nullptr) { (void)cudaEventRecord(layer_done_ev, copies); }
                pumped = (i == count);
            });
        }
        // The caller's side of run_async: the queueing is over (the DMAs are on `copies`).
        void wait_async() {
            if (pump.joinable()) { pump.join(); }
        }
        // Makes `stream` wait for the ahead layer's DMAs; returns false when no async layer is pending.
        bool make_consumer_wait(cudaStream_t stream) {
            if (!async_used || layer_done_ev == nullptr) { return false; }
            async_used = false;
            (void)cudaStreamWaitEvent(stream, layer_done_ev, 0);
            return true;
        }
        bool async_ok() const { return pumped || !async_used; }

        void work() {
            std::uint64_t seen = 0;
            for (;;) {
                {
                    std::unique_lock<std::mutex> lock(mutex);
                    cv.wait(lock, [&] { return quit || gen != seen; });
                    if (quit) { return; }
                    seen = gen;
                }
                for (;;) {
                    active.fetch_add(1, std::memory_order_acq_rel);
                    const std::size_t i = claim(seen);
                    if (i == kNoJob) {
                        active.fetch_sub(1, std::memory_order_acq_rel);
                        break;
                    }
                    const Job& job         = jobs[i];
                    const std::size_t slot = i % std::size_t(kRing);
                    // Buffer i shares with job i - kRing. Past a ring's depth that job's DMA also
                    // has to be queued first (`issued` is the watermark), and in every case -
                    // including a layer's first kRing jobs, whose buffer the previous layer's DMA
                    // may still be reading - the event has to have landed before this thread writes
                    // the bytes. A never-recorded event returns at once.
                    if (i >= std::size_t(kRing)) {
                        while (issued.load(std::memory_order_acquire) <= i - std::size_t(kRing)) {
                            std::this_thread::yield();
                        }
                    }
                    if (dma_done[slot] != nullptr) { (void)cudaEventSynchronize(dma_done[slot]); }
                    const auto copy_begin = std::chrono::steady_clock::now();
                    try {
                        if (job.src != nullptr) {
                            std::memcpy(buf[slot], job.src, job.read_bytes);
                        } else if (job.entry != nullptr && reader != nullptr) {
                            // read_entry_cached wants exactly entry.image_bytes.
                            reader->read_entry_cached(
                                *job.entry, {static_cast<std::byte*>(buf[slot]),
                                             static_cast<std::size_t>(job.entry->image_bytes)});
                        }
                    } catch (const std::exception& error) {
                        {
                            std::lock_guard<std::mutex> guard(failure_mutex);
                            if (failure_message.empty()) { failure_message = error.what(); }
                        }
                        failed.store(true, std::memory_order_release);
                    } catch (...) {
                        {
                            std::lock_guard<std::mutex> guard(failure_mutex);
                            if (failure_message.empty()) {
                                failure_message = "unknown failure in the ring stager";
                            }
                        }
                        failed.store(true, std::memory_order_release);
                    }
                    stage_ns.fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                           std::chrono::steady_clock::now() - copy_begin)
                                           .count(),
                                       std::memory_order_relaxed);
                    ready[i].store(1, std::memory_order_release);
                    active.fetch_sub(1, std::memory_order_acq_rel);
                }
            }
        }
    };
    RingStager ring_stager;
    static int ring_stage_threads_from_env() {
        static const int threads = [] {
            const char* value = std::getenv("NINFER_RING_STAGE_THREADS");
            const int parsed  = value != nullptr ? std::atoi(value) : 0;
            // V13 P2.3: 4 was the old shape's cap; the stager is the feed's bound (dma_wait is
            // 0.3-0.6 ms/layer), so the default moves to 4 and the cap to 8 (see RingStager::start).
            return parsed > 0 ? parsed : 4;
        }();
        return threads;
    }
    // The pool's seats for one bank, the same number ExpertCache::resident_capacity(bank) reports:
    // with per-bank pricing that is the bank's own live run, not the narrowest bank's.
    std::uint32_t ring_seats(std::size_t bank) const {
        if (!per_bank_layout) {
            return static_cast<std::uint32_t>(
                std::min<std::uint64_t>(slot_capacity(), slots_live));
        }
        return bank < bank_slot_live.size() ? bank_slot_live[bank] : 0;
    }
    // Ledger 301: where this bank's complement starts. The pool holds experts [0, first) itself, so
    // the ring holds [first, experts) - one bank at a time, which is what makes the start per bank.
    std::uint32_t ring_first_at(std::uint32_t layer, std::uint32_t bank) const {
        const std::size_t at = std::size_t(layer) * ring_banks + bank;
        return at < ring_first_.size() ? ring_first_[at] : kRingResident;
    }
    // Rows the ring holds for (layer, bank), clamped to the run: a bank the pool backs completely has
    // an empty complement and contributes nothing to the ring.
    std::uint32_t ring_rows(std::uint32_t layer, std::uint32_t bank) const {
        const std::size_t at = std::size_t(layer) * ring_banks + bank;
        if (at >= ring_runs.size()) { return 0; }
        const std::uint32_t experts = ring_runs[at].experts;
        const std::uint32_t first   = std::min(ring_first_at(layer, bank), experts);
        return experts - first;
    }
    // Reads the pool's seat counts into ring_first_. The 171 constant is the fallback for a bank the
    // pool reports no capacity for (a uniform slot space with nothing live yet).
    void build_ring_first() {
        ring_first_.assign(banks.size(), kRingResident);
        for (std::size_t b = 0; b < banks.size(); ++b) {
            const std::uint32_t seats = ring_seats(b);
            if (seats != 0) { ring_first_[b] = seats; }
        }
    }
    // The pitch a (layer, bank) gets. A bank whose expert is ONE chunk covering the whole packed
    // image is copied as one contiguous block, so its pitch is the artifact's own stride; a
    // plane-split bank uses the padded pool-entry pitch. The layer matters: the down bank's packed
    // stride differs between layers, and that is not the padded pitch. Every row of a run shares the
    // chunk shape, so the run's first ring row is a faithful sample - and the only one that is
    // guaranteed to be outside the pool (indexing kRingResident would read a resident row).
    std::uint64_t ring_pitch(std::uint32_t layer, std::uint32_t bank) const {
        const std::size_t at = std::size_t(layer) * ring_banks + bank;
        if (at >= files.size()) { return ring_entry_of[bank]; }
        const auto& experts = files[at].experts;
        const std::uint32_t first = ring_first_at(layer, bank);
        const auto& run = ring_runs[at];
        if (first < experts.size()) {
            const auto& chunks = experts[first].chunks;
            if (chunks.size() == 1 && chunks[0].image_offset == 0 &&
                chunks[0].bytes == run.stride) {
                return run.stride;
            }
        }
        return ring_entry_of[bank];
    }
    // The largest per-layer footprint the ring has to hold: each bank's rows at that bank's pitch.
    // The two halves are the same size, so the buffer is 2 x this. The pitch is taken as the wider of
    // the padded entry and the artifact stride so a layer's rows always fit the half that sized them.
    std::uint64_t ring_layer_bytes_of() const {
        std::uint64_t largest = 0;
        const std::uint32_t layers =
            ring_banks == 0 ? 0 : static_cast<std::uint32_t>(ring_runs.size() / ring_banks);
        for (std::uint32_t layer = 0; layer < layers; ++layer) {
            std::uint64_t bytes = 0;
            for (std::uint32_t bank = 0; bank < ring_banks; ++bank) {
                const std::uint64_t pitch =
                    std::max<std::uint64_t>(ring_entry_of[bank], ring_pitch(layer, bank));
                bytes += std::uint64_t(ring_rows(layer, bank)) * pitch;
            }
            largest = std::max(largest, bytes);
        }
        return largest;
    }
    std::uint64_t ring_prefix(std::uint32_t layer, std::uint32_t bank) const {
        std::uint64_t at = 0;
        for (std::uint32_t b = 0; b < bank; ++b) {
            at += std::uint64_t(ring_rows(layer, b)) * ring_pitch(layer, b);
        }
        return at;
    }
    // Offset inside the ring: which half, then the bank's place in it, then the expert's row. The
    // subtraction is unsigned on purpose: every caller checks `expert >= ring_first_at` first, and a
    // wrapped offset is a loud failure rather than a silent write over another bank's row.
    std::uint64_t ring_offset(std::uint32_t layer, std::uint32_t bank,
                              std::uint32_t expert) const {
        const std::uint32_t first = ring_first_at(layer, bank);
        return std::uint64_t(layer & 1u) * ring_layer_bytes + ring_prefix(layer, bank) +
               std::uint64_t(expert - first) * ring_pitch(layer, bank);
    }
    bool ring_ready() const noexcept { return ring != nullptr; }
    // V13 P3f: which layers this generation has already fed. It lives here, not in ExpertStream,
    // because the model owns more than one ExpertStream and each kept its own copy: both then fed
    // every layer, so the 4K prefill moved 2 x 26.9 GiB instead of 26.9 and logged two feeds a
    // layer (the second one at 19 GB/s). Layer 0's feed clears the stamp, so every new prefill
    // starts unfed.
    bool ring_layer_fed(std::uint32_t layer) const {
        return ring_ready() && layer < ring_fed_stamp.size() && ring_fed_stamp[layer] != 0;
    }
    void mark_ring_layer_fed(std::uint32_t layer) {
        if (!ring_ready() || ring_banks == 0) { return; }
        const std::size_t layers = ring_runs.size() / ring_banks;
        if (ring_fed_stamp.size() != layers) { ring_fed_stamp.assign(layers, 0); }
        if (layer == 0) { std::fill(ring_fed_stamp.begin(), ring_fed_stamp.end(), 0); }
        if (layer < ring_fed_stamp.size()) { ring_fed_stamp[layer] = 1; }
    }
    // Ledger 295: did the last feed of this (layer, bank) put this expert's row in the ring? The
    // publisher consults this instead of assuming the whole complement is there.
    bool ring_holds(std::uint32_t layer, std::uint32_t bank, std::uint32_t expert) const {
        if (ring_banks == 0) { return false; }
        const std::size_t at = std::size_t(layer) * ring_banks + bank;
        if (at >= ring_valid.size()) { return false; }
        const auto& valid = ring_valid[at];
        return expert < valid.size() && valid[expert] != 0;
    }
    // Ledger 295: the feed holds exactly this layer's MISSES. `required` is the caller's own upload
    // list - the keys it just handed prepare() - so no route set is recomputed here. A key moves
    // into the ring only when the pool does not already hold it and the resident prefix does not
    // cover it; the rows written are recorded in `ring_valid` so fill_ring_offsets() names exactly
    // them, and a kernel's ring leg and the pool's fallback cannot disagree about which bytes are
    // where. The per-expert table the kernel reads is built separately (fill_ring_offsets), so this
    // only moves bytes: arena image -> pinned stager buffer -> ring row, or artifact entry ->
    // pinned stager buffer -> ring row.
    void ring_feed_layer(std::uint32_t layer, std::span<const ExpertCacheKey> required,
                         cudaStream_t compute_stream, bool complement_only, bool async) {
        if (!ring_ready()) { return; }
        const std::uint32_t bank_count = std::min<std::uint32_t>(3, ring_banks);
        for (std::uint32_t bank = 0; bank < bank_count; ++bank) { ring_require(layer, bank); }
        if (ring_valid.size() != ring_runs.size()) { ring_valid.assign(ring_runs.size(), {}); }
        const auto ring_layer_count = ring_banks == 0 ? std::size_t{0} : ring_runs.size() / ring_banks;
        if (ring_feed_token.size() != ring_layer_count) {
            ring_feed_token.assign(ring_layer_count, 0);
        }
        for (std::uint32_t bank = 0; bank < bank_count; ++bank) {
            const std::size_t at = std::size_t(layer) * ring_banks + bank;
            ring_valid[at].assign(files[at].experts.size(), 0);
        }
        // The pool's own answer to "is this expert already addressable without the ring". This runs
        // after the layer's set was installed, so a route that just got a seat is a pool row the
        // uploader is already going to materialise - it is not a ring miss, even though its bytes
        // have not landed yet. Before this check the feed copied those routes a second time.
        //
        // V13-AC step B: this only applies to the ROUTE-driven feed (decode, and any step that is
        // cheaper to chase than to stream). The static-complement feed deliberately does NOT ask:
        // its membership is [ring_first_at, run.experts) whatever the pool happens to hold, which
        // is what lets the kernel address a complement row without a per-layer host pass. A pool
        // that already holds some of those experts is harmless - the ring row and the pool slot
        // carry the same bytes - and the kernel prefers the ring, so no row is read twice.
        const auto in_pool = [this](ExpertCacheKey key) {
            if (key.bank >= banks.size() || banks[key.bank].resident ||
                key.expert >= banks[key.bank].count) {
                return false;
            }
            return slot_of[key.bank][key.expert] != kAbsentSlot;
        };
        // The ring is two layers deep: this layer's half was last read by layer - 2, and the table
        // was last read by layer - 1. Recording the consumer's tail and making the copy stream wait
        // on it is the one dependency that lets the host run ahead without overwriting either. It
        // is armed lazily: a layer whose feed moves nothing (the pool seats every route) pays no
        // event and no wait at all.
        cudaStream_t copies = copies_for(compute_stream);
        bool ordered = false;
        const auto order_copies = [&] {
            if (ordered) { return; }
            ordered = true;
            if (copies != compute_stream && event_at(ring_compute_event)) {
                (void)cudaEventRecord(ring_compute_event, compute_stream);
                (void)cudaStreamWaitEvent(copies, ring_compute_event, 0);
            }
        };
        std::uint64_t arena_hits = 0, stage_hits = 0, moved = 0;
        std::uint64_t direct_hits = 0;
        // V13 P3j: opt-in only. The direct leg fires only for a slot the tier answers with a device
        // alias, and falls back to the staging ring otherwise - but on this box the alias itself is
        // the regression (a whole mapped block measures 397.6 tok/s against 968.6 for the same bytes
        // uploaded through the staging ring, model_instance.cpp:1627), so a run that has not asked
        // for it must not silently take it.
        static const bool direct_enabled = [] {
            const char* value = std::getenv("NINFER_RING_DIRECT");
            return value != nullptr && std::strcmp(value, "0") != 0;
        }();
        std::size_t keys_seen = 0, miss = 0, pool_held = 0;
        std::vector<RingStager::Job> stage_jobs;
        std::uint64_t stage_capacity = 0;
        std::uint64_t feed_token = 0;
        const auto lease_token = [&]() -> std::uint64_t {
            if (feed_token == 0) { feed_token = next_ring_lease_token(); }
            return feed_token;
        };
        const auto begin = std::chrono::steady_clock::now();
        const auto feed_one = [&](std::uint32_t bank_global, std::uint32_t expert,
                                  bool check_pool) {
            // A key's bank is the pool's global one; the ring numbers banks inside a layer.
            if (ring_banks == 0 || bank_global / ring_banks != layer) { return; }
            const std::uint32_t bank = bank_global - layer * ring_banks;
            if (bank >= bank_count) { return; }
            ++keys_seen;
            const std::size_t at   = std::size_t(layer) * ring_banks + bank;
            const auto& bank_files = files[at];
            const auto& run        = ring_runs[at];
            // The resident prefix is the pool's, and so is anything the pool already holds: the ring
            // does not shadow a row the kernel can reach without it. The prefix is this bank's seat
            // count, which is why the start is read per bank and not from the 171 constant.
            if (expert < ring_first_at(layer, bank) || expert >= run.experts ||
                expert >= bank_files.experts.size()) {
                return;
            }
            auto& valid = ring_valid[at];
            if (expert < valid.size() && valid[expert] != 0) { return; }
            if (check_pool && bank_global < banks.size() && !banks[bank_global].resident &&
                expert < banks[bank_global].count &&
                slot_of[bank_global][expert] != kAbsentSlot) {
                ++pool_held;
                return;
            }
            const std::uint64_t pitch = ring_pitch(layer, bank);
            const auto& entry = bank_files.experts[expert];
            // The job names where its bytes come from, not how they move: a tier slot is the pool
            // image already (a pointer the stager copies), a miss is the artifact entry (read into
            // the stager's buffer). Either way the memcpy out of pageable memory runs on a stage
            // thread, never here.
            // task-94: the ring takes token-owned arena leases, never a raw pointer without one.
            // The token is shared by this feed and released when its completion event lands.
            // Prefer the device alias (direct DMA), otherwise the host pointer (stager memcpy);
            // both stay protected by the same slot lease.
            std::uint64_t arena_bytes = 0;
            std::uint64_t alias_bytes = 0;
            const std::byte* image = nullptr;
            const void* alias = nullptr;
            if (arena_source != nullptr) {
                if (direct_enabled) {
                    auto lease = arena_source->arena_lease_image_device(
                        static_cast<std::uint32_t>(at), expert, lease_token());
                    if (lease) {
                        alias = lease->device_ptr;
                        alias_bytes = lease->bytes;
                    }
                }
                if (alias != nullptr && alias_bytes == 0) { alias = nullptr; }
                if (alias == nullptr) {
                    auto lease = arena_source->arena_lease_image(
                        static_cast<std::uint32_t>(at), expert, lease_token());
                    if (lease) {
                        image = lease->host_ptr;
                        arena_bytes = lease->bytes;
                    }
                }
            }
            RingStager::Job job;
            job.ring_offset = ring_offset(layer, bank, expert);
            job.layer       = layer;
            job.expert      = expert;
            if (alias != nullptr) {
                const std::uint64_t copy_bytes = std::min<std::uint64_t>(alias_bytes, pitch);
                if (copy_bytes == 0) { return; }
                job.dma_src   = alias;
                job.dma_bytes = static_cast<std::size_t>(copy_bytes);
                ++direct_hits;
                moved += copy_bytes;
            } else if (image != nullptr && arena_bytes != 0) {
                const std::uint64_t copy_bytes = std::min<std::uint64_t>(arena_bytes, pitch);
                if (copy_bytes == 0) { return; }
                job.src        = image;
                job.read_bytes = static_cast<std::size_t>(copy_bytes);
                job.dma_bytes  = static_cast<std::size_t>(copy_bytes);
                ++arena_hits;
                moved += copy_bytes;
            } else {
                // Ledger 301: the tier is supposed to carry [ring_first, experts) of every bank. A
                // row it does not answer for is a geometry disagreement, not a cache miss, and it
                // costs an artifact read (~1.5 ms) on the stage threads. Name the first dozen so a
                // non-zero `artifact=` count can be located without a rebuild.
                static std::uint32_t quiet_rows = 0;
                if (quiet_rows < 12) {
                    ++quiet_rows;
                    std::fprintf(stderr, "[ring2] no-arena row: bank=%u expert=%u layer=%u\n",
                                 bank_global, expert, layer);
                    std::fflush(stderr);
                }
                if (file_reader == nullptr || entry.image_bytes == 0) { return; }
                const std::uint64_t stage_bytes =
                    std::min<std::uint64_t>(entry.image_bytes, pitch);
                if (stage_bytes == 0) { return; }
                job.entry      = &entry;
                job.read_bytes = static_cast<std::size_t>(entry.image_bytes);
                job.dma_bytes  = static_cast<std::size_t>(stage_bytes);
                ++stage_hits;
                moved += stage_bytes;
            }
            stage_capacity = std::max<std::uint64_t>(stage_capacity, job.read_bytes);
            stage_jobs.push_back(job);
            ++miss;
            if (expert < valid.size()) { valid[expert] = 1; }
        };
        if (complement_only) {
            for (std::uint32_t bank = 0; bank < bank_count; ++bank) {
                const std::size_t at = std::size_t(layer) * ring_banks + bank;
                const std::uint32_t last = static_cast<std::uint32_t>(std::min<std::size_t>(
                    ring_runs[at].experts, files[at].experts.size()));
                const std::uint32_t first = ring_first_at(layer, bank);
                // A bank the pool backs completely has no complement: nothing to feed.
                if (first >= last) { continue; }
                for (std::uint32_t expert = first; expert < last; ++expert) {
                    feed_one(layer * ring_banks + bank, expert, /*check_pool=*/false);
                }
            }
        } else {
            for (const auto& key : required) { feed_one(key.bank, key.expert, /*check_pool=*/true); }
        }
        // The copy leg. Workers fill pinned buffers; this thread only queues the DMAs, one per job,
        // in job order. No cudaStreamSynchronize here either: the copies are on the copy stream and
        // the consumer is ordered after them by ring_wait_ready(). task-94: the arena slots are held
        // by this feed's token lease and released by wait_for_progress() only when the completion
        // event (recorded after all DMAs) has landed - not by a wholesale clear.
        // V13 P3j: a direct job is queued here, in job order, on the copies stream. No worker, no
        // staging buffer, no host bytes touched: the engine reads the tier's resident slot itself,
        // and ring_wait_ready()'s own event - recorded on this same stream - already orders the
        // compute after it. Everything the tier could not alias keeps the staging ring.
        bool direct_queued = false;
        if (!stage_jobs.empty()) {
            order_copies();
            std::size_t kept = 0;
            for (std::size_t i = 0; i < stage_jobs.size(); ++i) {
                if (stage_jobs[i].dma_src == nullptr) {
                    if (kept != i) { stage_jobs[kept] = stage_jobs[i]; }
                    ++kept;
                    continue;
                }
                const cudaError_t status = cudaMemcpyAsync(
                    static_cast<std::byte*>(ring) + stage_jobs[i].ring_offset, stage_jobs[i].dma_src,
                    stage_jobs[i].dma_bytes, cudaMemcpyDeviceToDevice, copies);
                if (status != cudaSuccess) {
                    throw std::runtime_error(std::string("expert ring direct copy: ") +
                                             cudaGetErrorString(status));
                }
                direct_queued = true;
            }
            stage_jobs.resize(kept);
        }
        bool queued = !stage_jobs.empty();
        double stage_ms = 0.0, dma_wait_ms = 0.0;
        if (queued) {
            ring_stager.start(file_reader, ring_stage_threads_from_env());
            ring_stager.grow(stage_capacity);
            const long long stage_before = ring_stager.stage_ns.load(std::memory_order_relaxed);
            if (async) {
                // V13 P3: the layer thread returns; the pump queues the DMAs while this layer's own
                // GEMM runs (the consumer stream waits on layer_done_ev at ring_wait_ready).
                ring_stager.run_async(std::move(stage_jobs), static_cast<void*>(ring), copies);
            } else {
                ring_stager.run(std::move(stage_jobs), static_cast<void*>(ring), copies,
                                dma_wait_ms);
            }
            stage_ms = static_cast<double>(ring_stager.stage_ns.load(std::memory_order_relaxed) -
                                           stage_before) /
                       1.0e6;
        }
        if (queued || direct_queued) {
            ring_copy_queued = true;
            if (feed_token != 0) {
                if (layer < ring_feed_token.size()) { ring_feed_token[layer] = feed_token; }
                feed_token = 0;
            }
        }
        static std::uint64_t feeds = 0, house_arena = 0, house_stage = 0, house_direct = 0;
        ++feeds;
        house_arena += arena_hits;
        house_stage += stage_hits;
        house_direct += direct_hits;
        const double ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - begin)
                              .count();
        std::fprintf(stderr,
                     "[ring2] feed layer=%u keys=%zu miss=%zu ms=%.2f (arena=%llu direct=%llu "
                     "artifact=%llu "
                     "%.1f MiB %.1f GB/s, pool-held=%zu) | stage_memcpy_ms=%.2f dma_wait_ms=%.2f | "
                     "cum feeds=%llu arena=%llu direct=%llu artifact=%llu\n",
                     layer, keys_seen, miss, ms, static_cast<unsigned long long>(arena_hits),
                     static_cast<unsigned long long>(direct_hits),
                     static_cast<unsigned long long>(stage_hits), double(moved) / 1048576.0,
                     ms > 0.0 ? double(moved) / (ms * 1.0e6) : 0.0, pool_held, stage_ms, dma_wait_ms,
                     static_cast<unsigned long long>(feeds),
                     static_cast<unsigned long long>(house_arena),
                     static_cast<unsigned long long>(house_direct),
                     static_cast<unsigned long long>(house_stage));
        std::fflush(stderr);
    }
    // Ledger 294: the public geometry is addressed the way the pool addresses banks - (layer,
    // bank within the layer). This is the one place that turns the pair into a ring run and the one
    // place that refuses a pair no run belongs to: the ring is 3 banks a layer, and its layer count
    // is what the fill actually produced. Without this the unsigned subtraction in ring_offset would
    // wrap a resident expert onto some other bank's row.
    void ring_require(std::uint32_t layer, std::uint32_t bank) const {
        if (!ring_ready()) {
            throw std::out_of_range(
                "expert ring is not allocated (NINFER_RING2 is off or the probe did not fill it)");
        }
        const std::uint32_t layers =
            ring_banks == 0 ? 0 : static_cast<std::uint32_t>(ring_runs.size() / ring_banks);
        if (bank >= ring_banks || layer >= layers) {
            throw std::out_of_range("expert ring has no run for layer " + std::to_string(layer) +
                                    " bank " + std::to_string(bank) + " (layers " +
                                    std::to_string(layers) + ", banks " +
                                    std::to_string(ring_banks) + ")");
        }
    }
    // Ledger 294: fills the ring above. Defined out of line below, at the probe.
    void expert_pin_probe(const ExpertBlobReader* reader, const ExpertCacheRequirements& req);
    // V13-AC step A: the ring's storage, independent of the PIN probe. NINFER_RING2 alone allocates
    // it; the probe keeps its own arena for the rate measurements and skips this if it already ran.
    void setup_ring();
    int ordinal = 0;

    // task93: opt-in direct-DMA lease of the pinned host arena. Off by default; the task90 snapshot
    // remains the fallback for pageable tiers, for capture/single-stream turns, and whenever the
    // source has no lease implementation.
    static bool upload_arena_lease_enabled() {
        static const bool value = [] {
            const char* setting = std::getenv("NINFER_UPLOAD_ARENA_LEASE");
            return setting != nullptr && *setting != '\0' && setting[0] != '0';
        }();
        return value;
    }
    // Release the owner token whose copies used this slab. Only call once the event that covers the
    // copies has landed; releasing early would hand the arena away while the copy engine reads it.
    void release_slab_lease(std::size_t slab) {
        if (slab >= turn_lease_token.size()) { return; }
        const auto token = turn_lease_token[slab];
        if (token == 0) { return; }
        turn_lease_token[slab] = 0;
        if (arena_source != nullptr) {
            const_cast<ExpertArenaSource*>(arena_source)->release_leases(token);
        }
    }
    void release_all_slab_leases() {
        for (std::size_t i = 0; i < turn_lease_token.size(); ++i) { release_slab_lease(i); }
    }
    void release_pending_turn_leases() {
        for (auto& turn : stage_inflight) {
            if (!turn || turn->arena_token == 0) { continue; }
            if (turn->arena_lease) { turn->arena_lease->token = 0; }
            if (arena_source != nullptr) {
                const_cast<ExpertArenaSource*>(arena_source)->release_leases(turn->arena_token);
            }
            turn->arena_token = 0;
        }
        // Submitted slab tokens may still have copies in flight at teardown. Drain their recorded
        // events before releasing; a token without an event falls back to a device drain.
        bool missing_event = false;
        for (std::size_t i = 0; i < turn_lease_token.size(); ++i) {
            if (turn_lease_token[i] == 0) { continue; }
            if (i < turn_event.size() && turn_event[i] != nullptr) {
                (void)cudaEventSynchronize(turn_event[i]);
            } else {
                missing_event = true;
            }
        }
        if (missing_event) { (void)cudaDeviceSynchronize(); }
        release_all_slab_leases();
    }
    // task93: submit-time exception guard. The StageTurn guard is disarmed first and this guard owns
    // the token until the turn event has been recorded and the per-slab table holds it. Any throw
    // before that point drains the copies (if they may have been issued) and releases the token.
    struct LeaseReleaseGuard {
        Impl* impl = nullptr;
        std::uint64_t token = 0;
        cudaStream_t copies = nullptr;
        bool active = false;
        ~LeaseReleaseGuard() {
            if (!active || token == 0) { return; }
            if (copies != nullptr) { (void)cudaStreamSynchronize(copies); }
            if (impl != nullptr && impl->arena_source != nullptr) {
                const_cast<ExpertArenaSource*>(impl->arena_source)->release_leases(token);
            }
        }
    };

    ~Impl() {
        // task93: picked-but-never-submitted turns and any slab whose completion query never ran
        // must not leave an arena lease behind. A submitted turn whose DMA is still live is left to
        // the cache teardown order; normal operation releases it from wait_for_progress().
        release_pending_turn_leases();
        stop_stager();
        stop_watchdog();
        // Ledger 305: the preparer must be gone before its mapped flags are released.
        if (upload_copy_ops_host != nullptr) {
            (void)cudaFreeHost(upload_copy_ops_host);
            upload_copy_ops_host   = nullptr;
            upload_copy_ops_device = nullptr;
        }
        if (async_flags_host != nullptr) {
            (void)cudaFreeHost(async_flags_host);
            async_flags_host = nullptr;
        }
        // Ledger 300: the feed's stager threads own the pinned buffers the ring's last DMAs may
        // still be reading, so they are torn down before the ring itself.
        ring_stager.stop();
        // task-94: pending ring-feed arena leases may only be released after every DMA that reads
        // them has landed. The stager is stopped (all DMAs queued), so drain the device once, then
        // release the ring tokens; legacy-only uploads_settled() is not used here.
        bool ring_leases_pending = false;
        for (const auto token : ring_ready_token) {
            if (token != 0) { ring_leases_pending = true; break; }
        }
        if (!ring_leases_pending) {
            for (const auto token : ring_feed_token) {
                if (token != 0) { ring_leases_pending = true; break; }
            }
        }
        if (ring_leases_pending) { (void)cudaDeviceSynchronize(); }
        for (std::size_t bit = 0; bit < ring_ready_token.size(); ++bit) {
            release_ring_slot_lease(bit);
        }
        for (auto& token : ring_feed_token) {
            if (token != 0 && arena_source != nullptr) {
                const_cast<ExpertArenaSource*>(arena_source)->release_leases(token);
            }
            token = 0;
        }
        if (ring != nullptr) {
            (void)cudaFree(ring);
            ring = nullptr;
        }
        if (ring_offset_table != nullptr) {
            (void)cudaFree(ring_offset_table);
            ring_offset_table = nullptr;
        }
        for (auto& event : ring_ready_event) {
            if (event != nullptr) { (void)cudaEventDestroy(event); event = nullptr; }
        }
        if (ring_compute_event != nullptr) {
            (void)cudaEventDestroy(ring_compute_event);
            ring_compute_event = nullptr;
        }
    }

    Impl(std::span<const ExpertBankSpec> specs, const ExpertCacheRequirements& req,
         const DeviceContext& device, std::span<const ExpertBankPair> bank_views,
         std::span<const ExpertFileBank> file_banks, const ExpertBlobReader* reader)
        : config(req.config), banks(req.banks), views(bank_views.begin(), bank_views.end()),
          files(file_banks.begin(), file_banks.end()), file_reader(reader),
          max_entry_bytes(req.max_entry_bytes) {
        if (req != describe_expert_cache(specs, req.config)) {
            throw std::invalid_argument("expert cache requirements differ from their sources");
        }
        upload_turns = upload_turns_from_env();
        upload_batch = upload_batch_from_env();
        watchdog_ms  = upload_watchdog_ms_from_env();
        // Ledger 124: the fill-ahead ring. `ahead` extra slabs so the pick may name turns past the
        // one being submitted; the preparer thread fills them while the DMA drains (see
        // upload_ahead_from_env). 0 is ledger 119's shape.
        upload_ahead = upload_ahead_from_env();
        upload_turns += upload_ahead;
        // One packed slab per turn that may be in flight (NINFER_UPLOAD_TURNS), each holding
        // `upload_batch` aligned entries, so a turn's reservations cannot cross into another slab
        // (see staging_slab_bytes). ledger 104: both numbers are read before this allocation, which
        // is why the slab is built here instead of in the member list.
        staging_slab_bytes =
            upload_batch * static_cast<std::size_t>((req.max_entry_bytes + kStagingAlign - 1) /
                                                    kStagingAlign * kStagingAlign);
        if (req.max_entry_bytes != 0) {
            staging = std::make_unique<PinnedHostBuffer>(upload_turns * staging_slab_bytes, true);
            // One descriptor slice per staging slab. A slab cannot be picked again until the
            // upload server has acknowledged its turn, so slices cannot be overwritten in flight.
            upload_copy_ops_capacity = upload_turns * upload_batch;
            const bool mapped =
                cudaHostAlloc(reinterpret_cast<void**>(&upload_copy_ops_host),
                              upload_copy_ops_capacity * sizeof(NinferMappedCopyOp),
                              cudaHostAllocMapped) == cudaSuccess &&
                cudaHostGetDevicePointer(reinterpret_cast<void**>(&upload_copy_ops_device),
                                         upload_copy_ops_host, 0) == cudaSuccess &&
                cudaHostGetDevicePointer(&staging_device, staging->data(), 0) == cudaSuccess;
            if (!mapped) {
                if (upload_copy_ops_host != nullptr) {
                    (void)cudaFreeHost(upload_copy_ops_host);
                    upload_copy_ops_host = nullptr;
                }
                upload_copy_ops_device = nullptr;
                staging_device         = nullptr;
                (void)cudaGetLastError();
                std::fprintf(stderr,
                             "[upload] mapped staging/descriptors unavailable; the GPU upload "
                             "server cannot serve a merged Round graph\n");
                std::fflush(stderr);
            } else {
                std::fprintf(stderr, "[upload] upload server staging ready (%zu descriptors)\n",
                             upload_copy_ops_capacity);
                std::fflush(stderr);
            }
        }
        staging_slab_event.assign(upload_turns, nullptr);
        staging_slab_armed.assign(upload_turns, 0);
        slab_trace.assign(upload_turns, SlabTrace{});
        turn_event.assign(upload_turns, nullptr);
        turn_event_armed.assign(upload_turns, 0);
        turn_lease_token.assign(upload_turns, std::uint64_t{0});
        // Ledger 305: the read-done ring. One event per turn slot plus a small margin, so a record for
        // a later turn can never satisfy an earlier turn's wait (the ring is only ever N turns ahead).
        {
            // Ledger 305: on by default. The submit used to block until the preparer had filled the
            // turn's slab; it now hands the bytes to the copy engine and lets it wait for a word the
            // preparer writes, so the fill runs under the previous layer's GPU work instead of in
            // front of this layer's. `NINFER_UPLOAD_ASYNC=0` restores the blocking submit.
            const char* value = std::getenv("NINFER_UPLOAD_ASYNC");
            upload_async      = value == nullptr || value[0] != '0';
            if (upload_async) {
                // A mapped-pinned word per slab. The preparer stores the generation with a plain host
                // write (no CUDA call, so nothing to bind or serialise on that thread) and the copy
                // stream polls it, which is the only ordering primitive that lets a wait sit ahead of
                // a record instead of behind one.
                if (cudaHostAlloc(reinterpret_cast<void**>(&async_flags_host),
                                  upload_turns * sizeof(std::uint32_t),
                                  cudaHostAllocMapped) != cudaSuccess) {
                    async_flags_host = nullptr;
                    upload_async     = false;
                    throw std::runtime_error("expert cache: the async upload's mapped flags were "
                                             "refused");
                }
                for (std::size_t i = 0; i < upload_turns; ++i) { async_flags_host[i] = 0; }
                async_flags_device = 0;
                if (cudaHostGetDevicePointer(reinterpret_cast<void**>(&async_flags_device),
                                             async_flags_host, 0) != cudaSuccess) {
                    async_flags_device = 0;
                }
                if (std::getenv("NINFER_ASYNC_TRACE") != nullptr) {
                    std::fprintf(stderr, "[atr] flags host=%p dev=0x%llx words=%zu\n",
                                 static_cast<void*>(async_flags_host),
                                 static_cast<unsigned long long>(async_flags_device),
                                 upload_turns);
                    std::fflush(stderr);
                }
            }
        }
        // Ledger 119: the preparer needs its own slab to fill while the previous turn's DMA drains,
        // which is exactly the ring depth NINFER_UPLOAD_TURNS already owns. `NINFER_UPLOAD_PREPARE=0`
        // is the A/B rollback to the one-thread leg item 118 measured, without a rebuild.
        {
            static const bool enabled_by_env = [] {
                const char* value = std::getenv("NINFER_UPLOAD_PREPARE");
                return value == nullptr || std::strcmp(value, "0") != 0;
            }();
            stage_enabled = enabled_by_env && staging != nullptr && upload_turns >= 2;
            stage_depth   = upload_turns;
        }
        // Ledger 305: the async hand-off needs the preparer (it is the thread that records the
        // read-done event) and a staging buffer to fill, so it is decided after both are known.
        if (upload_async) {
            upload_async = stage_enabled && staging != nullptr;
            if (upload_async) {
                std::fprintf(stderr,
                             "[async] upload hand-off on: the submit no longer waits for the slab "
                             "fill; the copies are ordered behind a read-done event the preparer "
                             "records (NINFER_UPLOAD_ASYNC=0 turns it off)\n");
                std::fflush(stderr);
            }
        }
        if (!bank_views.empty() && views.size() != banks.size()) {
            throw std::invalid_argument("expert cache views differ from their banks");
        }
        if (bank_views.empty()) { views.resize(banks.size()); }
        std::size_t flat = 0;
        for (const auto& bank : banks) {
            first.push_back(flat);
            if (!bank.resident) { flat += bank.count; }
        }
        entries.resize(flat);
        // port (sm_89): a strided bank must advance by a whole layout block. This artifact stores
        // row_split_k128 codes at 1024 bytes/row, so one block is 128 KiB.
        // Slot-stride alignment. row_split artifacts need 128 KiB here; a 1-D GGML expert run only
        // needs page alignment, and the padding costs about 9% of the pool (a 840 KiB entry was
        // rounded up to 896 KiB). NINFER_EXPERT_SLOT_ALIGN overrides it for the A/B.
        // A row_split bank keeps codes/high/scales in separate planes, so its slot stride must be a
        // 128 KiB block; a 1-D contiguous bank (the GGML expert runs) only needs page alignment and
        // the 128 KiB rounding costs about 9% of the pool (an 840 KiB expert becomes 896 KiB).
        bool plane_banked = false;
        for (const auto& bank : req.banks) {
            if (bank.resident) { continue; }
            if (bank.high.bytes != 0 || bank.scales.bytes != 0 || bank.down_high.bytes != 0 ||
                bank.down_scales.bytes != 0) {
                plane_banked = true;
                break;
            }
        }
        const std::uint64_t slot_align = [] {
            const char* value = std::getenv("NINFER_EXPERT_SLOT_ALIGN");
            const long parsed = value != nullptr ? std::strtol(value, nullptr, 10) : 0;
            return parsed >= 4096 ? static_cast<std::uint64_t>(parsed) : std::uint64_t{0};
        }();
        const std::uint64_t block = slot_align != 0
                                        ? slot_align
                                        : (plane_banked ? std::uint64_t{128} * 1024
                                                        : std::uint64_t{4} * 1024);
        slot_bytes = (req.max_entry_bytes + block - 1) / block * block;
        std::uint64_t widest_bank = 0;
        std::uint64_t layer_count = 0;
        for (const auto& bank : req.banks) {
            if (bank.resident) { continue; }
            widest_bank = std::max(widest_bank, std::uint64_t{bank.count});
            ++layer_count;
        }
        // Per-bank pricing: decide before anything is laid out. Uniform banks (the common case, and
        // every artifact shipped before the 35B MTP one) keep the flat slot space untouched; only a
        // genuine width disagreement switches the pool to per-bank strides. NINFER_EXPERT_UNIFORM_SLOTS
        // pins the old behaviour for an A/B.
        const bool uniform_forced = std::getenv("NINFER_EXPERT_UNIFORM_SLOTS") != nullptr;
        bank_stride.assign(banks.size(), 0);
        for (std::size_t b = 0; b < banks.size(); ++b) {
            if (!banks[b].resident) { bank_stride[b] = align_up(banks[b].entry_bytes, block); }
        }
        // Heterogeneous means "one bank is wide enough to starve the others", not "no two banks are
        // byte-identical": rounding to the block already absorbs a layer whose down matrix carries a
        // high plane (a 128 KiB difference on 1.875 MiB). The payout of pricing per bank is a slot
        // count, and that only changes where experts land once the widest bank is a quarter wider
        // than the narrowest - the MTP case is 3.25 against 1.875. Below the line the flat space is
        // kept, because it is the layout every recorded perplexity byte belongs to.
        std::uint64_t narrowest_stride = 0;
        for (const auto stride : bank_stride) {
            if (stride == 0) { continue; }
            narrowest_stride =
                narrowest_stride == 0 ? stride : std::min(narrowest_stride, stride);
        }
        const bool heterogeneous =
            narrowest_stride != 0 && slot_bytes >= narrowest_stride + narrowest_stride / 4;
        // On by default when the banks disagree: a single stride charges the widest bank to every
        // slot, and on the 35B-A3B MTP artifact (40 banks at 1.875 MiB, the MTP layer at 3.25 MiB)
        // that held 5,740 of 10,496 experts and measured 143 prefill / 84 decode against 10,344 and
        // 2,094 / 404 with per-bank pricing (pp2048+tg128, INT8, -r 5, same machine). Artifacts whose
        // banks agree never enter this branch. NINFER_EXPERT_UNIFORM_SLOTS restores the old layout
        // for an A/B.
        per_bank_layout = heterogeneous && !uniform_forced;
        // port (sm_89): a bank owns a fixed run of slots. As long as a bank can hold a whole layer,
        // a pool that misses even one layer pays a full layer reupload every step: 39 windows over
        // 40 layers measured 20.1 tok/s against 203.9 when every layer fit. Divide the slots rather
        // than the banks, so each bank keeps a smaller permanent set and no layer is ever evicted.
        // A bank that cannot hold its whole layer then reports capacity < count, which sends the
        // rest of the layer down the existing split path: resident experts run on the Device, the
        // others on the host tier.
        //
        // That is the shape a model larger than the card needs: keep a per-layer hot set, leave
        // every other expert in host memory, and never spill VRAM to a slot swap.
        ordinal    = device.device;
        for (const auto& bank : files) {
            for (const auto& expert : bank.experts) {
                if (expert.image_bytes) {
                    staging_needed = true;
                    break;
                }
            }
            if (staging_needed) { break; }
        }
        // port (sm_89): reserve one contiguous address range and back it with fixed-size segments.
        // Slot i always addresses the same place inside the reservation; only the backing pages can
        // be returned to the driver by resize(). The reservation is the growth ceiling, not the live
        // pool: VmmPool reserves virtual address space and maps segments on demand, so reserving room
        // for the auto-sized maximum while only capacity_bytes start mapped costs no device memory
        // and makes the L1 dial's upward steps reachable (the 2026-11-05 acceptance measured the old
        // behaviour: slots_max == slots_live, so every grow was clamped back).
        const auto limit_bytes = std::max(req.config.capacity_bytes,
                                          req.config.capacity_limit_bytes);
        const auto reserved = static_cast<std::size_t>(
            (limit_bytes + kSegmentBytes - 1) / kSegmentBytes * kSegmentBytes);
        // port (sm_89): the reservation is address space, the growth ceiling is not memory. Reserve
        // the ceiling and back only the live capacity; resize() acquires the rest when the
        // controller actually grows the pool. Mapping the whole ceiling is what killed the 115 GB
        // Qwen4Exp artifact: a 17.5 GiB pool plus 3.2 GiB of dense weights plus KV died in
        // cuMemCreate while the weights were still on the card.
        const auto live_target = static_cast<std::size_t>(std::min<std::uint64_t>(
            reserved, align_up(std::max<std::uint64_t>(req.config.capacity_bytes, kSegmentBytes),
                               kSegmentBytes)));
        pool = std::make_unique<VmmPool>(Device::cuda(ordinal), reserved, kSegmentBytes,
                                         live_target);
        slot_of.resize(banks.size());
        resident_count.assign(banks.size(), 0);
        ring_slots.resize(banks.size());
        if (per_bank_layout) {
            // Equal byte shares: every non-resident bank gets capacity/layers of live bytes and
            // limit/layers of ceiling bytes, charged at its own stride. Live runs come first, so
            // the mapped range is a prefix; the spare runs that follow are what a resize grows into.
            const auto live_share    = req.config.capacity_bytes / layer_count;
            const auto ceiling_share = limit_bytes / layer_count;
            bank_slot_base.assign(banks.size(), 0);
            bank_slot_max.assign(banks.size(), 0);
            bank_slot_live.assign(banks.size(), 0);
            bank_free.assign(banks.size(), {});
            // V13-seats: `NINFER_EXPERT_SEAT_BORROW` (default off). Equal *bytes* per bank is the
            // wrong currency when the bank's own stride sets the price: a 1 MiB bank gets 109 seats
            // of its 91.5 MiB share while a 512 KiB bank gets 218, although the routing asks every
            // bank for the same number of experts (decode runs 3 x top-10 through each of the 144
            // banks every step, and the 199-step union measures 151.7 keys/bank for the 512 KiB
            // class against 155.7 for the 1 MiB one - the demand is per bank, not per byte). The
            // borrowing is therefore *across* stride classes: the seat target is one count for the
            // whole pool, `capacity / sum(stride)`, so the cheap 512/640 KiB banks lend the seats
            // their byte share handed them to the 768 KiB/1 MiB banks.
            //
            // This is a layout-time choice on purpose. A runtime re-partition (same class or not)
            // has to move the class byte bases, and every resident expert's slot address is
            // `base_of(class) + slot * stride`: moving seats across classes re-numbers slots that
            // already hold expert images, so the pool would have to re-upload whatever it still
            // wants to keep (the whole 24 GiB hot set on this artifact) - strictly worse than
            // choosing the right seat count before the first upload. A *same-class* re-partition
            // needs no moves but cannot fix the class that matters: the 1 MiB class is short 884
            // seats against its own union and has only 44 surplus seats to borrow from its own
            // banks. So the borrow is static, class-crossing, and changes only how many live runs
            // each bank gets - stride, alignment and slot bytes stay exactly as the per-bank layout
            // already defines them.
            // Contiguous (GGML) banks default to borrowing: equal byte shares hand an 896 KiB bank
            // fewer seats than a 640 KiB one although routing asks every bank for the same count.
            // A plane-banked (row_split) artifact keeps the historical policy unless env asks.
            const char* borrow_env = std::getenv("NINFER_EXPERT_SEAT_BORROW");
            const bool  seat_borrow =
                borrow_env != nullptr && borrow_env[0] != '\0'
                    ? borrow_env[0] != '0'
                    : !plane_banked;
            std::uint64_t live_total = 0, max_total = 0;
            if (seat_borrow) {
                std::uint64_t stride_sum = 0;
                std::uint32_t min_count  = ~0u;
                for (std::size_t b = 0; b < banks.size(); ++b) {
                    if (banks[b].resident) { continue; }
                    stride_sum += bank_stride[b];
                    min_count   = std::min(min_count, banks[b].count);
                }
                if (stride_sum == 0 || min_count == 0) {
                    throw std::invalid_argument("expert pool cannot hold one slot per bank");
                }
                const auto seats_for = [&](std::uint64_t bytes) {
                    return static_cast<std::uint32_t>(std::min<std::uint64_t>(
                        min_count, bytes / stride_sum));
                };
                const std::uint32_t live_seats = seats_for(req.config.capacity_bytes);
                std::uint32_t max_seats        = seats_for(limit_bytes);
                if (live_seats == 0) {
                    throw std::invalid_argument("expert pool cannot hold one slot per bank");
                }
                // Rounding `capacity / sum(stride)` down drops up to one stride-sum of residency;
                // give it back one seat at a time, cheapest stride first, so the leftover lands on
                // the banks that buy the most seats for the bytes (a 512 KiB bank first).
                std::uint64_t left =
                    req.config.capacity_bytes - static_cast<std::uint64_t>(live_seats) * stride_sum;
                std::vector<std::size_t> cheap;
                cheap.reserve(banks.size());
                for (std::size_t b = 0; b < banks.size(); ++b) {
                    if (!banks[b].resident) { cheap.push_back(b); }
                }
                std::stable_sort(cheap.begin(), cheap.end(), [&](std::size_t a, std::size_t c) {
                    return bank_stride[a] < bank_stride[c];
                });
                std::vector<std::uint32_t> live_vec(banks.size(), live_seats);
                for (bool progress = true; progress;) {
                    progress = false;
                    for (const std::size_t b : cheap) {
                        if (banks[b].count <= live_vec[b]) { continue; }
                        if (left < bank_stride[b]) { continue; }
                        ++live_vec[b];
                        left -= bank_stride[b];
                        progress = true;
                    }
                }
                max_seats = std::max(max_seats, live_seats);
                std::uint32_t seat_min = ~0u, seat_max = 0;
                for (std::size_t b = 0; b < banks.size(); ++b) {
                    if (banks[b].resident) { continue; }
                    bank_slot_live[b] = live_vec[b];
                    bank_slot_max[b]  = std::max(max_seats, bank_slot_live[b]);
                    live_total += bank_slot_live[b];
                    max_total  += bank_slot_max[b];
                    seat_min = std::min(seat_min, bank_slot_live[b]);
                    seat_max = std::max(seat_max, bank_slot_live[b]);
                }
                std::fprintf(stderr,
                             "[pool] seat borrow: %u..%u seat(s)/bank (equal bytes: total capacity "
                             "%.1f MiB, %llu bank(s), mean stride %.1f KiB), spare %.1f MiB handed "
                             "back by stride\n",
                             seat_min, seat_max,
                             static_cast<double>(req.config.capacity_bytes) / 1048576.0,
                             static_cast<unsigned long long>(cheap.size()),
                             static_cast<double>(stride_sum) / 1024.0 /
                                 static_cast<double>(cheap.empty() ? 1 : cheap.size()),
                             static_cast<double>(left) / 1048576.0);
                std::fflush(stderr);
            } else {
                for (std::size_t b = 0; b < banks.size(); ++b) {
                    if (banks[b].resident) { continue; }
                    const auto stride = bank_stride[b];
                    bank_slot_live[b] = static_cast<std::uint32_t>(std::min<std::uint64_t>(
                        banks[b].count, stride != 0 ? live_share / stride : 0));
                    bank_slot_max[b] = static_cast<std::uint32_t>(std::min<std::uint64_t>(
                        banks[b].count, stride != 0 ? ceiling_share / stride : 0));
                    live_total += bank_slot_live[b];
                    max_total  += bank_slot_max[b];
                }
            }
            if (live_total == 0) {
                throw std::invalid_argument("expert pool cannot hold one slot per bank");
            }
            // Ledger 111: the seat window (NINFER_EXPERT_LAYER_WINDOW). The equal share above is a
            // decode shape - every bank is used on every token. A prefill runs one layer's three
            // runs at a time, and a layer needs `distinct` seats per run (409 at 436 columns), twice
            // the 1/144 share, so the seats the other 141 banks never touch are unreachable. Two
            // things make them reachable without touching a kernel:
            //   * the id space is laid out BY STRIDE CLASS, so a class is one contiguous run of ids
            //     whose byte offsets advance at that class's stride;
            //   * a bank's window is [start, start+n) inside its class and slot_bias(bank) is
            //     published from the window's start, so the Device's `slot * stride + bias` still
            //     names the right bytes for any window.
            // The ids a bank grows into are therefore its class-mates', and a growth evicts the
            // banks it takes them from - in a prefill, the layers already past.
            // V13-AV: default on. The static equal partition cannot cover a pass whose routing is a
    // different set per layer; out of the box the 4052-token prefill was 306 s on the CPU half, and
    // 13.5 s with only the pool sized by hand. `NINFER_EXPERT_LAYER_WINDOW=0` restores the partition.
    {
        const char* window_env = std::getenv("NINFER_EXPERT_LAYER_WINDOW");
        layer_window = window_env == nullptr || window_env[0] == '\0' || window_env[0] != '0';
    }
    // V13 P0.6b: the decode residency knob. `hot` is the default because a decode token visits all
    // 144 banks and the window's equal share is exactly the bank's home run, so pinning it costs
    // nothing and stops the every-step `place_window` ping-pong: measured 24.8 -> 32.7 tok/s on the
    // 200-token decode (uploads 254.2 -> 83.9 keys and 167.11 -> 51.24 MB per step, window moves
    // 4,011 -> 0). `window` restores ledger 111 exactly, `lru` adds least-recently-used shortfall
    // eviction. Only meaningful with the per-bank layout and the window armed, so an artifact that
    // never enters this branch ignores it.
    {
        const char* mode = std::getenv("NINFER_EXPERT_RESIDENCY");
        residency        = kResidencyHot;
        if (mode != nullptr) {
            if (std::strcmp(mode, "window") == 0) {
                residency = kResidencyWindow;
            } else if (std::strcmp(mode, "lru") == 0) {
                residency = kResidencyLru;
            }
        }
    }
    // P3.7 (NINFER_PLACE_STATIC): decide each bank's resident set once and never re-seat it, so the
    // pool's addresses are constant for the process and the host leg can be addressed instead of
    // evicted. Off by default: the window/hot policies stay the default for every other artifact.
    //
    // P4.2b: the two fixed-set forms are mutually exclusive. P4.2a's permanent partition pins the
    // tier to the profile complement and expects the pool to be free to seat it on the first decode
    // step; the P3.7 freeze instead pins the pool to 3/4 of its FIRST call's routing, so the
    // prefill window cannot be re-seated at all and every later chunk outruns it on the CPU half.
    // Measured with both knobs on (96-token arm, 2026-12-08): prefill 2.1 s wall -> 5.5 tok/s, a
    // 100x regression. Ignoring the freeze here keeps an env mixup from corrupting a run.
    const bool partition = std::getenv("NINFER_STATIC_PLACEMENT") != nullptr;
    static_place = std::getenv("NINFER_PLACE_STATIC") != nullptr && !partition;
    if (partition && std::getenv("NINFER_PLACE_STATIC") != nullptr) {
        std::fprintf(stderr,
                     "[expert-cache] NINFER_PLACE_STATIC ignored: the static decode partition "
                     "needs a free pool (P4.2b)\n");
        std::fflush(stderr);
    }
            ring_keep_   = std::getenv("NINFER_RING_KEEP") != nullptr;
            std::vector<std::size_t> order; // non-resident banks, in id-layout order
            order.reserve(banks.size());
            for (std::size_t b = 0; b < banks.size(); ++b) {
                if (!banks[b].resident) { order.push_back(b); }
            }
            if (layer_window) {
                // Descending stride: a class's byte range is then contiguous and its bias is
                // `byte_base - id_base * stride`, non-negative for every class after the first.
                std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t c) {
                    return bank_stride[a] > bank_stride[c];
                });
                win_class.assign(banks.size(), 0);
                win_start.assign(banks.size(), 0);
                win_count.assign(banks.size(), 0);
            }
            slot_offset.assign(static_cast<std::size_t>(max_total), 0);
            slot_owner.assign(static_cast<std::size_t>(max_total), 0);
            std::uint64_t base = 0, byte = 0;
            for (const std::size_t b : order) { // live runs
                if (layer_window) {
                    const auto stride = bank_stride[b];
                    if (class_stride.empty() || class_stride.back() != stride) {
                        class_stride.push_back(stride);
                        class_base.push_back(static_cast<std::uint32_t>(base));
                        class_end.push_back(static_cast<std::uint32_t>(base));
                        class_banks.emplace_back();
                    }
                    win_class[b] = static_cast<std::uint32_t>(class_stride.size() - 1);
                    class_banks.back().push_back(static_cast<std::uint32_t>(b));
                }
                bank_slot_base[b] = static_cast<std::uint32_t>(base);
                for (std::uint32_t i = 0; i < bank_slot_live[b]; ++i, ++base) {
                    slot_offset[base] = byte;
                    slot_owner[base]  = static_cast<std::uint32_t>(b);
                    byte += bank_stride[b];
                }
                if (layer_window) {
                    class_end.back() = static_cast<std::uint32_t>(base);
                    win_start[b]     = bank_slot_base[b];
                    win_count[b]     = bank_slot_live[b];
                }
            }
            for (const std::size_t b : order) { // growth tail
                for (std::uint32_t i = bank_slot_live[b]; i < bank_slot_max[b]; ++i, ++base) {
                    slot_offset[base] = byte;
                    slot_owner[base]  = static_cast<std::uint32_t>(b);
                    byte += bank_stride[b];
                }
            }
            slots_live = live_total;
            slots_max  = max_total;
            slot_cap   = 0;
            for (std::size_t b = 0; b < banks.size(); ++b) {
                if (banks[b].resident) { continue; }
                auto& list = bank_free[b];
                list.reserve(static_cast<std::size_t>(bank_slot_live[b]));
                // Only the live run is handed out: the spare run sits above the mapped prefix and is
                // not backed until resize() grows the pool, so putting it on the free list would let
                // a bank take a slot the driver has not given us (measured: cudaErrorIllegalAddress
                // inside the first layer that placed beyond its run).
                // Live run pushed high to low, so the first pop hands out the bank's base id: a
                // fresh bank keeps the identity mapping expert e -> base + e.
                for (std::uint32_t i = bank_slot_live[b]; i > 0; --i) {
                    list.push_back(static_cast<std::uint32_t>(bank_slot_base[b] + i - 1));
                }
                slot_cap = std::max<std::uint64_t>(slot_cap, bank_slot_live[b]);
            }
        } else {
            const auto pool_slots = req.config.capacity_bytes / slot_bytes;
            const auto whole_layers = widest_bank * layer_count;
            std::uint64_t cap = 1;
            if (widest_bank != 0 && layer_count != 0) {
                if (pool_slots >= whole_layers) {
                    cap = widest_bank;
                } else {
                    cap = std::max<std::uint64_t>(kMinimumHotSet, pool_slots / layer_count);
                }
            }
            if (const char* cap_env = std::getenv("NINFER_EXPERT_WINDOW_SLOTS")) {
                const auto requested = std::strtoull(cap_env, nullptr, 10);
                if (requested > 0) { cap = requested; }
            }
            if (pool_slots == 0) {
                throw std::invalid_argument("expert cache holds no complete expert slot");
            }
            slots_max  = reserved / slot_bytes;
            slots_live = pool_slots;
            // A pool narrower than one hot set per bank cannot give every bank its own run: narrow
            // the hot set instead of addressing past the live pool (growth adds windows, not a
            // wider one).
            if (layer_count != 0) {
                const auto per_bank = slots_live / layer_count;
                if (per_bank == 0) {
                    throw std::invalid_argument("expert pool cannot hold one slot per bank");
                }
                cap = std::min(cap, per_bank);
            }
            slot_cap = cap;
            free_slots.clear();
            free_slots.reserve(static_cast<std::size_t>(slots_max));
            // Pushed high to low so the first pop hands out slot 0: a fresh bank then keeps the
            // identity mapping it needs for a graph, exactly as the per-bank runs used to lay it out.
            for (std::uint64_t slot = slots_live; slot > 0; --slot) {
                free_slots.push_back(static_cast<std::uint32_t>(slot - 1));
            }
        }
        slot_role.assign(static_cast<std::size_t>(slots_max), kRoleNone);
        // Q20: the fixed ring is a slice of each bank's own window, not extra capacity. Taking it
        // after seeding failed by construction on an 8 GiB pool (106 slots/bank, 39 free in total,
        // 8 x 40 needed), so it is taken here and the hot seed is shortened by the same amount.
        std::uint32_t ring_per_bank = 0;
        if (ninfer::prediction_device_admit_ring_selected()) {
            ring_per_bank = 8;
            if (const char* value = std::getenv("NINFER_RING_SLOTS");
                value != nullptr && *value != '\0') {
                ring_per_bank = static_cast<std::uint32_t>(std::strtoul(value, nullptr, 10));
            }
            ring_per_bank = std::min<std::uint32_t>(ring_per_bank, slot_cap / 2);
        }
        // Q30/P6, C4: size the prediction region BEFORE seeding and take it out of each bank's seed
        // (hot = capacity - S_p, the same shape B4 uses for the ring). The number now comes from the
        // controller's decision (ExpertCacheConfig::prefetch_slots_per_bank); the environment is an
        // override for an experiment, and the source is printed with the size.
        const char* region_source = "controller";
        prefetch_per_bank = prefetch_slots_from_env(config, &region_source);
        if (prefetch_per_bank != 0 && !banks.empty()) {
            const auto room = static_cast<std::uint32_t>(slot_cap / 4);
            prefetch_per_bank = std::min(prefetch_per_bank, room);
        }
        if (per_bank_layout && ring_per_bank != 0 && prefetch_per_bank != 0) {
            // Both regions are carved per bank now, so the only thing that could mis-address is a
            // consumer that assumed the global region base - and there is none left: the ring hands
            // out slot ids it reserved, and so does the prediction region. Kept as a named refusal
            // only if a future region reintroduces a global base.
        }
        for (std::size_t b = 0; b < banks.size() && ring_per_bank != 0; ++b) {
            auto& list = free_list(static_cast<std::uint32_t>(b));
            if (list.size() < ring_per_bank) {
                throw std::invalid_argument("expert pool cannot reserve a ring for every bank");
            }
            ring_slots[b].reserve(ring_per_bank);
            for (std::uint32_t index = 0; index < ring_per_bank; ++index) {
                const std::uint32_t slot = list.back();
                list.pop_back();
                slot_role[slot] = kRoleRing;
                ring_slots[b].push_back(slot);
            }
        }
        if (ring_per_bank != 0) {
            std::fprintf(stderr, "[ring] fixed slots=%u/bank (%u total), hot seed reduced\n",
                         ring_per_bank, ring_per_bank * static_cast<std::uint32_t>(banks.size()));
            std::fflush(stderr);
        }
        // The prediction region comes out of each bank's own window, before the seed is taken: the
        // same shape as the ring above, and the reason a per-bank stride needs no global space.
        if (prefetch_per_bank != 0) {
            prefetch_owner.assign(banks.size(),
                                  std::vector<std::uint32_t>(prefetch_per_bank, kAbsentSlot));
            prefetch_cursor.assign(banks.size(), 0);
            prefetch_gen.assign(banks.size(), 0);
            prefetch_slots.assign(banks.size(), {});
            for (std::size_t b = 0; b < banks.size(); ++b) {
                if (banks[b].resident) { continue; }
                auto& list = free_list(static_cast<std::uint32_t>(b));
                if (list.size() < prefetch_per_bank) {
                    throw std::invalid_argument(
                        "expert pool cannot reserve a prediction region for every bank");
                }
                prefetch_slots[b].reserve(prefetch_per_bank);
                for (std::uint32_t index = 0; index < prefetch_per_bank; ++index) {
                    const std::uint32_t slot = list.back();
                    list.pop_back();
                    slot_role[slot] = kRolePrefetch;
                    prefetch_slots[b].push_back(slot);
                }
            }
            std::fprintf(stderr,
                         "[pool] prefetch region: %u slot(s)/bank (source=%s), carved per bank like the "
                         "ring - %llu MiB of residency, not extra memory\n",
                         prefetch_per_bank, region_source,
                         static_cast<unsigned long long>(
                             (static_cast<std::uint64_t>(prefetch_per_bank) *
                              static_cast<std::uint64_t>(banks.size()) * slot_bytes) >> 20));
            // Zero-sum on a box where the pool already took every byte above the KV reservation
            // (model_instance.cpp sizes `requested` from plan_device_split, and the split gives the
            // pool everything that is left). So this region is not "an extra cache": it is residency
            // the hot set no longer has, and the ledger's pool bytes do not move while the usable
            // slot count falls by exactly this much. Measured 2026-11-16 with 20 slots/bank:
            // pool=11856 MiB unchanged in the ledger, 1.44 tok/s against 7.52 without the region.
            // Making it a separate allocation would change the labels, not the arithmetic, unless
            // the pool's share is lowered by the same amount - which is why this line states the
            // cost instead of implying the region is free.
            std::fflush(stderr);
        }
        const std::uint32_t reserved_per_bank = prefetch_per_bank + ring_per_bank;
        // port (sm_89): only the experts that fit the per-bank hint start resident. The identity
        // mapping is right when the hint holds the whole layer; a smaller hint must start with the
        // rest absent, or a stale slot index would point at another bank's expert.
        std::uint32_t seed = 0;
        for (std::size_t b = 0; b < banks.size(); ++b) {
            slot_of[b].assign(banks[b].count, kAbsentSlot);
            if (banks[b].resident) { continue; }
            // Per-bank pricing gives every bank its own live run; the uniform space shares one hint.
            const auto cap_b = per_bank_layout ? bank_slot_live[b]
                                               : static_cast<std::uint32_t>(slot_cap);
            const std::uint32_t bank_seed =
                reserved_per_bank < cap_b ? cap_b - reserved_per_bank : cap_b;
            seed = std::max(seed, bank_seed);
            auto& list = free_list(static_cast<std::uint32_t>(b));
            for (std::uint32_t e = 0; e < banks[b].count && e < bank_seed; ++e) {
                if (list.empty()) {
                    throw std::invalid_argument("expert pool cannot seed every bank's hot set");
                }
                slot_of[b][e] = list.back();
                list.pop_back();
                ++resident_count[b];
            }
        }
        if (heterogeneous) {
            // The one line that says which pricing is in force and what it bought: a width
            // disagreement is the only reason the layout can differ, and the residency count is what
            // the prefill rate follows.
            std::uint64_t resident = 0, total = 0;
            for (std::size_t b = 0; b < banks.size(); ++b) {
                total += banks[b].count;
                resident += banks[b].resident ? banks[b].count : resident_count[b];
            }
            std::fprintf(stderr,
                         "[pool] %s layout over %zu bank(s), widest stride %.1f KiB: %llu of %llu "
                         "experts resident\n",
                         per_bank_layout ? "per-bank" : "uniform", banks.size(),
                         static_cast<double>(slot_bytes) / 1024.0,
                         static_cast<unsigned long long>(resident),
                         static_cast<unsigned long long>(total));
            std::fflush(stderr);
            {
                std::uint64_t smin = ~std::uint64_t{0}, smax = 0, emin = ~std::uint64_t{0}, emax = 0;
                std::uint64_t sum_entry = 0, sum_slots = 0;
                for (std::size_t b = 0; b < banks.size(); ++b) {
                    smin = std::min(smin, bank_stride[b]);
                    smax = std::max(smax, bank_stride[b]);
                    emin = std::min(emin, static_cast<std::uint64_t>(banks[b].entry_bytes));
                    emax = std::max(emax, static_cast<std::uint64_t>(banks[b].entry_bytes));
                    sum_entry += static_cast<std::uint64_t>(banks[b].entry_bytes) * banks[b].count;
                    sum_slots += bank_stride[b] * banks[b].count;
                }
                std::fprintf(stderr, "[pool] strides %llu..%llu entries %llu..%llu | bank0 stride=%llu entry=%llu\n",
                             static_cast<unsigned long long>(smin), static_cast<unsigned long long>(smax),
                             static_cast<unsigned long long>(emin), static_cast<unsigned long long>(emax),
                             static_cast<unsigned long long>(bank_stride.empty() ? 0 : bank_stride[0]),
                             static_cast<unsigned long long>(banks.empty() ? 0 : banks[0].entry_bytes));
                // SUM entry is what the artifact stores; SUM slots is what the layout asks for. Their
                // ratio is the slack the tier pays, and it is the only number that says whether a set
                // that fits in RAM is being turned away by the slot geometry.
                std::fprintf(stderr, "[pool] SUM entry=%.1f GB slots=%.1f GB ratio=%.2f\n",
                             static_cast<double>(sum_entry) / 1073741824.0,
                             static_cast<double>(sum_slots) / 1073741824.0,
                             sum_entry == 0 ? 0.0
                                            : static_cast<double>(sum_slots) /
                                                  static_cast<double>(sum_entry));
                std::fflush(stderr);
            }
        }
        if (stage_enabled) {
            start_stager();
            std::fprintf(stderr,
                         "[upload] staging preparer on: %zu turn(s) deep, %u lane(s) x depth %u for "
                         "SSD reads (NINFER_UPLOAD_PREPARE=0 turns it off)\n",
                         stage_depth, stage_lanes_setting(), kStageReadDepth);
            std::fflush(stderr);
        }
    }

    // Q30/P6: the prediction's entry point. Only experts the pool does NOT already hold are placed;
    // the caller filters by the same rule, and this repeats it because a stale prediction list must
    // not displace a slot that is currently serving routes.
    //
    // The region is a ring per bank: the next placement reuses the oldest region slot. With a delta
    // of one or two experts a layer (prediction minus what is already resident), the region needs to
    // be that small, not top-k - an over-sized region only steals slots from the hot set.
    //
    // No upload happens here: the placed keys come back to the caller, which hands them to
    // prepare()/progress() on the compute stream (the tested upload path, and the copy is ordered
    // before the layer that reads it).
    std::uint32_t set_prefetch(std::uint32_t bank, std::span<const std::uint32_t> experts,
                               std::vector<ExpertCacheKey>& placed) {
        if (prefetch_per_bank == 0 || bank >= banks.size()) { return 0; }
        auto& slots  = slot_of[bank];
        auto& owner  = prefetch_owner[bank];
        auto& cursor = prefetch_cursor[bank];
        std::uint32_t count = 0;
        for (const std::uint32_t expert : experts) {
            if (expert >= slots.size()) { continue; }
            if (slots[expert] != kAbsentSlot) { continue; } // already in the pool: nothing to do
            const std::uint32_t region = cursor++ % prefetch_per_bank;
            const std::uint32_t slot   = prefetch_slots[bank][region];
            const std::uint32_t old    = owner[region];
            if (old != kAbsentSlot && old < slots.size() && slots[old] == slot) {
                slots[old]                       = kAbsentSlot;
                entries[first[bank] + old].ready = false;
                ++evictions;
            }
            owner[region]                       = expert;
            slots[expert]                       = slot;
            entries[first[bank] + expert].ready = false;
            placed.push_back(ExpertCacheKey{bank, expert});
            ++count;
        }
        if (count != 0) {
            if (prefetch_gen.size() <= bank) { prefetch_gen.resize(bank + 1, 0); }
            ++prefetch_gen[bank];
        }
        return count;
    }

    // P2.2: the placement the DEVICE chose, applied by the host. Same bookkeeping as set_prefetch()
    // above, except that the two decisions it takes (which experts, which region slot) arrive as
    // arguments. Everything the pool owes afterwards is identical: the region index names this bank's
    // reserved slot, the previous owner of that slot loses its row, the arriving expert's image is
    // marked unready so the uploader moves the bytes, and the region's generation moves so the Device
    // mirror is re-exported.
    //
    // The region index is checked against this bank's own region and against the pool's slot roles.
    // A pair that fails either test is a caller using one slot space as the other, and the two numbers
    // are printed before the throw: a wrong slot is not a miss, it is another expert's weights.
    std::uint32_t adopt_prefetch(std::uint32_t bank, std::span<const PrefetchPlacement> placements,
                                 std::vector<ExpertCacheKey>& placed) {
        if (prefetch_per_bank == 0 || bank >= banks.size()) { return 0; }
        auto& slots  = slot_of[bank];
        auto& owner  = prefetch_owner[bank];
        std::uint32_t count = 0;
        for (const auto& placement : placements) {
            if (placement.region >= prefetch_per_bank ||
                bank >= prefetch_slots.size() || placement.region >= prefetch_slots[bank].size()) {
                throw std::runtime_error(
                    "prefetch region index " + std::to_string(placement.region) +
                    " is outside bank " + std::to_string(bank) + "'s region (" +
                    std::to_string(prefetch_per_bank) + " slot(s)); the Device named a region slot " +
                    "the pool did not reserve");
            }
            if (placement.expert >= slots.size()) {
                throw std::runtime_error(
                    "prefetch placement names expert " + std::to_string(placement.expert) +
                    " outside bank " + std::to_string(bank) + " (width " +
                    std::to_string(slots.size()) + ")");
            }
            const std::uint32_t slot = prefetch_slots[bank][placement.region];
            if (!prefetch_slot(slot)) {
                throw std::runtime_error(
                    "prefetch region index " + std::to_string(placement.region) + " of bank " +
                    std::to_string(bank) + " names pool slot " + std::to_string(slot) +
                    ", which is not a region slot - a pool slot was passed where a region index "
                    "was expected");
            }
            if (slots[placement.expert] != kAbsentSlot) {
                // Already resident (or already placed in this region): nothing to do, and nothing to
                // upload. The Device filters these too; the check is repeated because the device
                // reads a mirror and this is the table the run will actually address.
                continue;
            }
            const std::uint32_t old = owner[placement.region];
            if (old != kAbsentSlot && old < slots.size() && slots[old] == slot) {
                slots[old]                       = kAbsentSlot;
                entries[first[bank] + old].ready = false;
                ++evictions;
            }
            owner[placement.region]                      = placement.expert;
            slots[placement.expert]                      = slot;
            entries[first[bank] + placement.expert].ready = false;
            placed.push_back(ExpertCacheKey{bank, placement.expert});
            ++count;
        }
        if (count != 0) {
            if (prefetch_gen.size() <= bank) { prefetch_gen.resize(bank + 1, 0); }
            ++prefetch_gen[bank];
        }
        return count;
    }

    // Idle-boundary resize of the prediction region. The region is still a slice of each bank's
    // own pool run (never extra memory); this only changes how many seats that slice holds and
    // which free-list / resident experts own the boundary seats. Region indices below the new
    // size keep their meaning, so the Device mirror can be incrementally republished from the
    // bumped prefetch generation. See ExpertCache::reconfigure_prefetch_region().
    std::uint32_t reconfigure_prefetch(std::uint32_t requested,
                                       const std::vector<std::vector<std::uint32_t>>* keep_per_bank) {
        if (banks.empty() || slot_cap == 0) { return prefetch_per_bank; }
        for (const auto& bank : banks) {
            if (bank.resident) { return prefetch_per_bank; }
        }
        const std::uint32_t ceiling =
            std::max<std::uint32_t>(1, static_cast<std::uint32_t>(slot_cap / 4));
        requested = std::min(requested, ceiling);
        const std::uint32_t current = prefetch_per_bank;
        if (requested == current) { return current; }
        if (requested > current) {
            // Uniform growth: every bank must be able to provide the same number of extra seats.
            std::uint32_t can_grow = requested - current;
            const auto evictable_outside_keep = [&](std::size_t b) -> std::uint32_t {
                std::uint32_t evictable = 0;
                if (keep_per_bank != nullptr && b < keep_per_bank->size()) {
                    std::vector<std::uint8_t> keep(slot_of[b].size(), 0);
                    const auto& listed = (*keep_per_bank)[b];
                    for (const auto e : listed) {
                        if (e < keep.size()) { keep[e] = 1; }
                    }
                    for (std::size_t e = 0; e < slot_of[b].size(); ++e) {
                        const auto slot = slot_of[b][e];
                        if (slot == kAbsentSlot || prefetch_slot(slot) || ring_slot(slot) || keep[e]) {
                            continue;
                        }
                        ++evictable;
                    }
                }
                return evictable;
            };
            if (per_bank_layout) {
                for (std::size_t b = 0; b < banks.size(); ++b) {
                    const auto& fl = free_list(static_cast<std::uint32_t>(b));
                    can_grow = std::min<std::uint32_t>(
                        can_grow, static_cast<std::uint32_t>(fl.size()) + evictable_outside_keep(b));
                }
            } else {
                // Shared slot space: every bank draws from the same free list, so the supply is the
                // shared free slots plus the residents all banks can give up outside their keep sets.
                std::uint32_t evictable_total = 0;
                for (std::size_t b = 0; b < banks.size(); ++b) {
                    evictable_total += evictable_outside_keep(b);
                }
                const std::uint64_t supply =
                    static_cast<std::uint64_t>(free_slots.size()) + evictable_total;
                can_grow = std::min<std::uint32_t>(
                    can_grow, static_cast<std::uint32_t>(supply / banks.size()));
            }
            if (can_grow == 0) { return current; }
            requested = current + can_grow;
        }
        if (current == 0 && requested > 0) {
            prefetch_owner.assign(banks.size(), {});
            prefetch_cursor.assign(banks.size(), 0);
            prefetch_gen.resize(banks.size(), 0);
            prefetch_slots.assign(banks.size(), {});
        }
        if (slot_role.size() < slots_max) { slot_role.resize(slots_max, kRoleNone); }
        if (requested < current) {
            for (std::size_t b = 0; b < banks.size(); ++b) {
                auto& slots = prefetch_slots[b];
                auto& owner = prefetch_owner[b];
                for (std::uint32_t idx = current; idx > requested; --idx) {
                    const std::size_t r = idx - 1;
                    if (r >= slots.size()) { continue; }
                    const std::uint32_t slot = slots[r];
                    const std::uint32_t old = r < owner.size() ? owner[r] : kAbsentSlot;
                    if (old != kAbsentSlot && old < slot_of[b].size() &&
                        slot_of[b][old] == slot) {
                        slot_of[b][old]                       = kAbsentSlot;
                        entries[first[b] + old].ready         = false;
                        if (resident_count[b] != 0) { --resident_count[b]; }
                        ++evictions;
                    }
                    if (slot < slot_role.size()) { slot_role[slot] = kRoleNone; }
                    free_list(static_cast<std::uint32_t>(b)).push_back(slot);
                    slots.pop_back();
                    if (r < owner.size()) { owner.pop_back(); }
                }
                if (requested == 0) {
                    slots.clear();
                    owner.clear();
                    prefetch_cursor[b] = 0;
                } else if (prefetch_cursor[b] >= requested) {
                    prefetch_cursor[b] %= requested;
                }
            }
        } else {
            const std::uint32_t add = requested - current;
            for (std::size_t b = 0; b < banks.size(); ++b) {
                auto& slots = prefetch_slots[b];
                auto& owner = prefetch_owner[b];
                auto& fl    = free_list(static_cast<std::uint32_t>(b));
                if (fl.size() < add) {
                    // Evict only residents outside the caller's keep set (the controller passes
                    // the new top-held set computed from the live heat rows). Prefetch/ring slots
                    // are not the hot set's to free and are left to their own owners.
                    std::vector<std::uint8_t> keep(slot_of[b].size(), 0);
                    const bool has_keep = keep_per_bank != nullptr && b < keep_per_bank->size();
                    if (has_keep) {
                        for (const auto e : (*keep_per_bank)[b]) {
                            if (e < keep.size()) { keep[e] = 1; }
                        }
                    }
                    for (std::size_t e = 0; e < slot_of[b].size() && fl.size() < add; ++e) {
                        const auto slot = slot_of[b][e];
                        if (slot == kAbsentSlot || prefetch_slot(slot) || ring_slot(slot)) {
                            continue;
                        }
                        if (has_keep && keep[e]) { continue; }
                        slot_of[b][e]                  = kAbsentSlot;
                        entries[first[b] + e].ready    = false;
                        if (resident_count[b] != 0) { --resident_count[b]; }
                        ++evictions;
                        fl.push_back(slot);
                    }
                }
                for (std::uint32_t k = 0; k < add && !fl.empty(); ++k) {
                    const std::uint32_t slot = fl.back();
                    fl.pop_back();
                    slot_role[slot] = kRolePrefetch;
                    slots.push_back(slot);
                    owner.push_back(kAbsentSlot);
                }
                if (prefetch_cursor[b] >= requested) { prefetch_cursor[b] = 0; }
            }
        }
        prefetch_per_bank = requested;
        required.erase(std::remove_if(required.begin(), required.end(),
                                      [&](const ExpertCacheKey& key) {
                                          return key.bank >= slot_of.size() ||
                                                 key.expert >= slot_of[key.bank].size() ||
                                                 slot_of[key.bank][key.expert] == kAbsentSlot;
                                      }),
                       required.end());
        ++layout_generation;
        const auto size = banks.size();
        const auto grow = [size](std::vector<std::uint64_t>& generations) {
            if (generations.size() < size) { generations.resize(size, 0); }
            for (auto& generation : generations) { ++generation; }
        };
        grow(bank_generation);
        grow(hot_gen);
        grow(step_gen);
        grow(prefetch_gen);
        std::fprintf(stderr,
                     "[prefetch-region] resize %u -> %u slot(s)/bank at idle boundary "
                     "(pool=%llu slots/bank, region=%u)\n",
                     current, requested, static_cast<unsigned long long>(slot_cap), requested);
        std::fflush(stderr);
        return prefetch_per_bank;
    }

    // True when this global slot belongs to a bank's prediction region.
    [[nodiscard]] bool prefetch_slot(std::uint32_t slot) const noexcept {
        return slot < slot_role.size() && slot_role[slot] == kRolePrefetch;
    }
    [[nodiscard]] bool ring_slot(std::uint32_t slot) const noexcept {
        return slot < slot_role.size() && slot_role[slot] == kRoleRing;
    }

    // Ledger 111: the seat window. A bank's seats are [win_start, win_start+win_count) inside its
    // stride class, which is one contiguous run of ids whose byte offsets advance at that class's
    // stride. Any contiguous sub-range is therefore addressable by any bank of the class:
    // `slot_bias(bank)` is published from the window's start and the Device's `slot*stride+bias`
    // names the right bytes. Growing a window means taking ids from class-mates, and a bank whose
    // window those ids belong to is evicted WHOLE - its experts leave the pool, its tables are bumped,
    // and the caller that wants those experts uploads them again. Banks in `protect` are never taken
    // from: they are the runs this step is installing, and their tables are live on the stream.
    [[nodiscard]] bool window_pinned(std::uint32_t bank) const noexcept {
        if (bank < protect.size() && protect[bank] != 0) { return true; }
        return window_frozen(bank);
    }

    // A ring or a prediction region is a set of ids inside this bank's window, carved at
    // construction and named by the Device. Moving the window under them would make the ring
    // address another expert's bytes, so those banks never move theirs.
    [[nodiscard]] bool window_frozen(std::uint32_t bank) const noexcept {
        if (bank < ring_slots.size() && !ring_slots[bank].empty()) { return true; }
        return prefetch_per_bank != 0;
    }

    // Drop every expert a bank's window holds, and release the window itself.
    void evict_window(std::uint32_t bank) {
        auto& slots = slot_of[bank];
        for (std::size_t e = 0; e < slots.size(); ++e) {
            if (slots[e] == kAbsentSlot) { continue; }
            slots[e]                           = kAbsentSlot;
            entries[first[bank] + e].ready     = false;
            ++evictions;
        }
        resident_count[bank] = 0;
        win_count[bank]      = 0;
        required.erase(std::remove_if(required.begin(), required.end(),
                                      [&](const ExpertCacheKey& key) { return key.bank == bank; }),
                       required.end());
        if (bank_generation.size() <= bank) { bank_generation.resize(bank + 1, 0); }
        if (step_gen.size() <= bank) { step_gen.resize(bank + 1, 0); }
        if (hot_gen.size() <= bank) { hot_gen.resize(bank + 1, 0); }
        ++bank_generation[bank];
        ++step_gen[bank];
        ++hot_gen[bank];
        ++layout_generation;
    }

    // The ids of this bank's window that no expert holds. Rebuilt after the window moves; the
    // steady state keeps it up to date through the ordinary push/pop in set_resident.
    void rebuild_free(std::uint32_t bank) {
        auto& list = bank_free[bank];
        list.clear();
        for (std::uint32_t i = win_start[bank]; i < win_start[bank] + win_count[bank]; ++i) {
            list.push_back(i);
        }
        // High ids first, so the first pop hands out the window's base - a fresh bank then keeps the
        // identity mapping expert e -> base + e that a captured graph addresses.
        std::sort(list.begin(), list.end(), std::greater<std::uint32_t>());
        for (const auto expert : slot_of[bank]) {
            if (expert == kAbsentSlot) { continue; }
            list.erase(std::remove(list.begin(), list.end(), expert), list.end());
        }
    }

    // V13 P0.6b: put every bank's seat window back on its static home run [bank_slot_base,
    // +bank_slot_live). A prefill grows a bank's window into its class-mates' ids and evicts them
    // WHOLE - correct for a pass that is over. A decode visits every bank on every token and the
    // equal share is one home run a bank, so a window that keeps moving there is a hot set that
    // keeps being evicted: measured on the 16000 pool as 4,010 window moves over 200 tokens (~20 a
    // step, the same banks re-taken every step) with ~13 experts resident per bank against 109-218
    // seats. Home runs tile each class exactly and are disjoint across banks, so one pass restores
    // the static partition: evicting the squatters of a home run touches only banks whose own home
    // lies elsewhere, and the pass restores each of them the same way. Idempotent and cheap once
    // the windows are home, so a decode step can call it every layer.
    bool settle_home_windows() {
        if (!layer_window || !per_bank_layout || residency == kResidencyWindow) { return false; }
        if (win_count.size() != banks.size() || class_banks.empty()) { return false; }
        std::uint32_t moved = 0;
        std::vector<std::uint32_t> owners;
        for (const auto& cls : class_banks) {
            for (const auto b : cls) {
                const auto home = bank_slot_base[b];
                const auto live = bank_slot_live[b];
                if (win_start[b] == home && win_count[b] == live) { continue; }
                owners.clear();
                for (std::uint32_t id = home; id < home + live; ++id) {
                    const auto owner = slot_owner[id];
                    if (owner == b || owner >= win_count.size() || win_count[owner] == 0) { continue; }
                    if (id < win_start[owner] || id >= win_start[owner] + win_count[owner]) { continue; }
                    if (std::find(owners.begin(), owners.end(), owner) == owners.end()) {
                        owners.push_back(owner);
                    }
                }
                for (const auto owner : owners) { evict_window(owner); }
                if (win_count[b] != 0) { evict_window(b); }
                win_start[b] = home;
                win_count[b] = live;
                for (std::uint32_t id = home; id < home + live; ++id) {
                    slot_owner[id] = static_cast<std::uint32_t>(b);
                }
                rebuild_free(static_cast<std::uint32_t>(b));
                ++moved;
            }
        }
        if (moved != 0) {
            ++layout_generation;
            settle_moves += moved;
            if (std::getenv("NINFER_WINDOW_TRACE") != nullptr ||
                std::getenv("NINFER_EXPERT_TIMING") != nullptr) {
                std::fprintf(stderr,
                             "[residency] mode=%s settle: moved=%u banks in %zu class(es), total=%llu\n",
                             residency == kResidencyLru ? "lru" : "hot", moved, class_banks.size(),
                             static_cast<unsigned long long>(settle_moves));
                std::fflush(stderr);
            }
        }
        return moved != 0;
    }

    [[nodiscard]] bool place_window(std::uint32_t bank, std::uint32_t want) {
        if (!layer_window || bank >= win_count.size() || win_class.empty()) { return false; }
        if (window_frozen(bank)) { return false; }
        const auto cls = win_class[bank];
        const auto lo  = class_base[cls];
        const auto hi  = class_end[cls];
        want = std::min<std::uint32_t>(want, hi - lo);
        if (want == 0) { return false; }
        if (win_count[bank] >= want) { return true; }
        // An id is free when no bank's window contains it. Windows are the only thing that can own
        // an id, so the test needs nothing but the two vectors.
        const auto held_by = [&](std::uint32_t id) -> std::uint32_t {
            const auto owner = slot_owner[id];
            if (owner >= win_count.size() || win_count[owner] == 0) { return 0xffffffffu; }
            return id >= win_start[owner] && id < win_start[owner] + win_count[owner] ? owner
                                                                                     : 0xffffffffu;
        };
        std::uint32_t start = 0xffffffffu;
        // 1) grow in place: the tail of this bank's own window only has to be free.
        if (win_count[bank] != 0 && win_start[bank] + want <= hi) {
            bool ok = true;
            for (std::uint32_t i = win_start[bank] + win_count[bank]; i < win_start[bank] + want; ++i) {
                const auto owner = held_by(i);
                if (owner != 0xffffffffu && owner != bank) { ok = false; break; }
            }
            if (ok) { start = win_start[bank]; }
        }
        // 2) the first wholly free range: this is what appends a prefill's next layer to the tail of
        // the class instead of evicting a layer that is still wanted. `best_run` is the largest free
        // run in the class, which is what a pass ring that refuses to evict can still take.
        std::uint32_t best_run = 0;
        std::uint32_t best_at  = 0xffffffffu;
        if (start == 0xffffffffu) {
            std::uint32_t run = 0;
            for (std::uint32_t i = lo; i < hi; ++i) {
                if (held_by(i) == 0xffffffffu) {
                    ++run;
                    if (run > best_run) { best_run = run; best_at = i + 1 - run; }
                    if (run >= want) { start = i + 1 - want; break; }
                } else {
                    run = 0;
                }
            }
        }
        // Ledger 295 (NINFER_RING_KEEP): a pass ring that never evicts a layer it already placed. The
        // class tail is taken while it is free (step 2) and the bank shrinks to the largest remaining
        // free run once the class is full; the caller's set is truncated by the free list, exactly as
        // every other capacity limit is. Off by default: with 48 layers x 3 banks needing ~2.1x the
        // pool, a no-eviction ring serves only the first ~N layers from the device and leaves the rest
        // to the CPU half.
        const bool ring_keep = ring_keep_ && best_run >= 8;
        if (start == 0xffffffffu && ring_keep) {
            want  = best_run;
            start = best_at;
        }
        // 3) evict: take the lowest range whose banks are all outside this step. Ascending from the
        // class base is what makes the layer visited longest ago the one that pays.
        std::vector<std::uint32_t> owners;
        if (start == 0xffffffffu && !ring_keep_) {
            for (std::uint32_t s = lo; s + want <= hi;) {
                owners.clear();
                std::uint32_t jump = 0xffffffffu;
                for (std::uint32_t i = s; i < s + want; ++i) {
                    const auto owner = held_by(i);
                    if (owner == 0xffffffffu || owner == bank) { continue; }
                    if (window_pinned(owner)) {
                        // Skip past this run entirely: its ids are not ours to take.
                        jump = win_start[owner] + win_count[owner];
                        break;
                    }
                    if (std::find(owners.begin(), owners.end(), owner) == owners.end()) {
                        owners.push_back(owner);
                    }
                }
                if (jump != 0xffffffffu) {
                    s = jump > s ? jump : s + 1;
                    continue;
                }
                start = s;
                break;
            }
        }
        if (start == 0xffffffffu) { return false; }
        for (const auto owner : owners) { evict_window(owner); }
        if (win_count[bank] != 0 && (start != win_start[bank] || win_count[bank] != want)) {
            evict_window(bank);
        }
        win_start[bank] = start;
        win_count[bank] = want;
        for (std::uint32_t i = start; i < start + want; ++i) { slot_owner[i] = bank; }
        rebuild_free(bank);
        if (std::getenv("NINFER_WINDOW_TRACE") != nullptr) {
            std::fprintf(stderr,
                         "[window] bank=%u class=%u ids=%u..%u seats=%u evicted=%zu stride=%llu\n",
                         bank, cls, start, start + want, want, owners.size(),
                         static_cast<unsigned long long>(bank_stride[bank]));
            std::fflush(stderr);
        }
        if (std::getenv("NINFER_RING_TRACE") != nullptr) {
            std::uint32_t covered = 0;
            for (std::uint32_t b = 0; b < win_count.size(); ++b) {
                if (win_count[b] != 0) { ++covered; }
            }
            if (covered > ring_peak_banks) { ring_peak_banks = covered; }
            const auto bank_total = static_cast<std::uint32_t>(win_count.size());
            std::fprintf(stderr,
                         "[ring] bank=%u class=%u seats=%u free_run=%u evicted=%zu covered=%u/%u banks "
                         "(%u/%u layers) peak=%u keep=%d\n",
                         bank, cls, want, best_run, owners.size(), covered, bank_total, covered / 3,
                         bank_total / 3, ring_peak_banks, ring_keep_ ? 1 : 0);
            std::fflush(stderr);
        }
        return true;
    }

    // One step's runs: they must not be evicted while it installs them.
    void begin_step(std::span<const std::uint32_t> runs) {
        if (!layer_window) { return; }
        if (protect.size() != banks.size()) { protect.assign(banks.size(), 0); }
        std::fill(protect.begin(), protect.end(), std::uint8_t{0});
        for (const auto bank : runs) {
            if (bank < protect.size()) { protect[bank] = 1; }
        }
    }

    // Does `expert` count as a member of the bank's resident set (as opposed to a prediction)? The
    // distinction matters in set_resident: a prediction is not the hot set's to free, and it must not
    // make a step look changed when the hot set is identical.
    [[nodiscard]] bool resident_slot(std::uint32_t bank, std::uint32_t expert) const noexcept {
        if (bank >= slot_of.size() || expert >= slot_of[bank].size()) { return false; }
        const auto slot = slot_of[bank][expert];
        if (slot == kAbsentSlot) { return false; }
        return !prefetch_slot(slot) && !ring_slot(slot);
    }

    // Makes `experts` the bank's resident set, in list order, with the first `hot_count` entries
    // being the hot segment. The caller recomputes and republishes its offset table afterwards.
    // Returns true when the resident set changed. Experts that stay resident keep their slot, so a
    // step that routes to experts already present uploads nothing and never discards them; slots of
    // the ones leaving go back to the shared free list, and arrivals take whatever the list has left.
    bool set_resident(std::uint32_t bank, std::span<const std::uint32_t> experts,
                      std::uint32_t hot_count) {
        if (bank >= banks.size()) { throw std::out_of_range("expert cache bank"); }
        // Ledger 111: with the window armed the set this step wants is the request, not the static
        // share, so the bank asks for as many seats as the caller named and the class decides
        // whether they exist. A refusal leaves the window where it is and the caller's set is
        // truncated by the free list, which is the same shape every other capacity limit has.
        //
        // V13 P0.6b: on a decode token with the residency knob armed, the window is already on the
        // bank's home run (settle_home_windows put it there once) and the equal share is exactly
        // that run, so asking the class for seats can only take a class-mate's hot set away. Skip
        // it; a bank still off its home run (no settle yet) keeps the old growth so its routes are
        // seated this step rather than falling to the host leg.
        if (layer_window && !experts.empty()) {
            const auto want = static_cast<std::uint32_t>(experts.size());
            const bool pinned_home =
                decode_pinned && residency != kResidencyWindow && bank < win_count.size() &&
                win_start[bank] == bank_slot_base[bank] &&
                win_count[bank] == bank_slot_live[bank];
            if (!pinned_home) { (void)place_window(bank, want); }
        }
        auto& slots = slot_of[bank];
        // P3.7: the frozen set is installed on the first call and every later request is refused.
        // Refusing early is what keeps the addresses constant: no keep/evict scan runs, so no slot
        // is released and no generation moves. The caller sees moved=false and does not republish.
        if (static_place) {
            if (static_ready.size() <= bank) {
                static_ready.resize(bank + 1, 0);
                static_set.resize(bank + 1);
            }
            if (static_ready[bank] != 0) { return false; }
            if (static_set[bank].empty()) {
                // Three quarters of the seats go to the frozen set; the rest stays free so a miss
                // can still be staged for this step. P4.6a removes the need for that headroom by
                // reading the host body in place.
                const auto want = static_cast<std::uint32_t>(experts.size()) * 3 / 4;
                const auto count = std::min<std::uint32_t>(want, static_cast<std::uint32_t>(slots.size()));
                static_set[bank].reserve(count);
                if (count >= slots.size()) {
                    for (std::uint32_t e = 0; e < count; ++e) { static_set[bank].push_back(e); }
                } else {
                    for (std::uint32_t i = 0; i < count; ++i) {
                        static_set[bank].push_back(static_cast<std::uint32_t>(
                            (static_cast<std::uint64_t>(i) * slots.size()) / count));
                    }
                }
            }
            static_ready[bank] = 1;
            experts = std::span<const std::uint32_t>(static_set[bank].data(), static_set[bank].size());
            hot_count = UINT32_MAX;
        }
        std::vector<std::uint32_t> wanted;
        wanted.reserve(experts.size());
        std::vector<bool> keep(slots.size(), false);
        for (const std::uint32_t expert : experts) {
            if (expert >= slots.size()) { throw std::out_of_range("expert cache expert"); }
            if (keep[expert]) { continue; }
            keep[expert] = true;
            wanted.push_back(expert);
        }
        // P0.6b: a hit and a fresh seat are both a use, so LRU ranks by "when did this bank last
        // route to it" rather than "when was it seated". Touched on every path that returns, so an
        // unchanged step still counts as a use.
        const auto touch_used = [&]() {
            if (residency != kResidencyLru) { return; }
            if (last_use.size() != banks.size()) {
                last_use.assign(banks.size(), {});
                for (std::size_t b = 0; b < banks.size(); ++b) {
                    last_use[b].assign(banks[b].count, 0);
                }
            }
            for (const std::uint32_t expert : wanted) {
                if (slots[expert] != kAbsentSlot) { last_use[bank][expert] = ++use_tick; }
            }
        };
        // A bank may ask for more slots than the pool has left; the shared free list decides how
        // many it actually gets, and the caller reads the result back off the offset table.
        bool changed = false;
        for (std::size_t expert = 0; expert < slots.size(); ++expert) {
            // A prediction is not a member of the resident set: it must not make the set look
            // changed, or every step that ever prefetched would republish the whole table.
            if (resident_slot(bank, static_cast<std::uint32_t>(expert)) != keep[expert]) {
                changed = true;
                break;
            }
        }
        // A1: the hot segment's own membership. Compared as a sorted set because the caller's order is
        // a policy detail, while a generation has to mean "the same experts are hot".
        const std::uint32_t hot_n =
            hot_count == UINT32_MAX ? static_cast<std::uint32_t>(wanted.size())
                                    : std::min(hot_count, static_cast<std::uint32_t>(wanted.size()));
        std::vector<std::uint32_t> hot_now(wanted.begin(), wanted.begin() + hot_n);
        std::sort(hot_now.begin(), hot_now.end());
        if (prev_hot.size() <= bank) { prev_hot.resize(bank + 1); }
        const bool hot_changed = prev_hot[bank] != hot_now;
        if (hot_changed) { prev_hot[bank] = hot_now; }
        // Consecutive steps usually route to the same experts. Keeping the set when it is unchanged
        // turns a per-token reupload into a hit.
        if (!changed && !hot_changed) { touch_used(); return false; }
        ++layout_generation;
        // The same bump, per bank: this is the one a publisher of this bank's tables can compare
        // against without being invalidated by the other banks (see bank_generation()).
        if (bank_generation.size() <= bank) { bank_generation.resize(bank + 1, 0); }
        ++bank_generation[bank];
        // A1: the split. `step_generation` is what the per-step table segment is checked against and
        // moves whenever anything in the set does; `hot_generation` is the epoch-segment's, and only
        // a hot re-placement moves it - which is what lets a boundary publish leave the per-step
        // check untouched.
        if (step_gen.size() <= bank) { step_gen.resize(bank + 1, 0); }
        if (hot_gen.size() <= bank) { hot_gen.resize(bank + 1, 0); }
        if (changed) { ++step_gen[bank]; }
        if (hot_changed) { ++hot_gen[bank]; }
        if (!changed) { touch_used(); return true; } // hot-only change: nothing in the slot tables moves
        // V13 P0.6a: evict ONLY what the new set cannot seat otherwise. The old shape released
        // every expert not routed this step, so the next layer re-uploaded the same experts (measured
        // 408 keys / 254 MB per layer against the ledger's "~10 from the third layer on"). A pool
        // that already holds them is a hit; the free list only has to cover the shortfall.
        std::uint32_t missing = 0;
        for (const std::uint32_t expert : wanted) {
            if (slots[expert] == kAbsentSlot) { ++missing; }
        }
        if (free_list(bank).size() < missing) {
            std::uint32_t need = missing - static_cast<std::uint32_t>(free_list(bank).size());
            // P0.6b (lru): the order is the policy. The old walk took the lowest id, which under a
            // stable home run re-evicts the same experts and re-uploads them next step; LRU takes
            // the one this bank has gone longest without routing. `hot` keeps the ascending walk so
            // the A/B attributes the gain to retention and not to the order. Prefetch/ring slots
            // are dropped in either order: they are not the hot set's to free, and the slot they
            // release does not pay for a resident seat.
            const auto release = [&](std::size_t expert) {
                if (slots[expert] == kAbsentSlot || keep[expert]) { return; }
                if (prefetch_slot(slots[expert]) || ring_slot(slots[expert])) {
                    // The region/ring recycles its own slots. Handing one to the free list would
                    // give a prediction slot to another bank's hot set and leave the ring
                    // addressing bytes the ring no longer owns.
                    slots[expert]                       = kAbsentSlot;
                    entries[first[bank] + expert].ready = false;
                    return;
                }
                // Leaving: hand the slot back to this bank's own list. Per-bank pricing means the
                // bytes behind an id are only addressable at this bank's stride, so a slot cannot
                // migrate.
                free_list(bank).push_back(slots[expert]);
                slots[expert]                       = kAbsentSlot;
                entries[first[bank] + expert].ready = false;
                ++shortfall_evicts;
                --need;
            };
            if (residency == kResidencyLru && last_use.size() == banks.size()) {
                std::vector<std::uint32_t> leaving;
                leaving.reserve(slots.size());
                for (std::size_t expert = 0; expert < slots.size(); ++expert) {
                    if (slots[expert] == kAbsentSlot || keep[expert]) { continue; }
                    leaving.push_back(static_cast<std::uint32_t>(expert));
                }
                const auto& used = last_use[bank];
                std::stable_sort(leaving.begin(), leaving.end(),
                                 [&](std::uint32_t a, std::uint32_t c) { return used[a] < used[c]; });
                for (const auto expert : leaving) {
                    if (need == 0) { break; }
                    release(expert);
                }
            } else {
                for (std::size_t expert = 0; expert < slots.size() && need > 0; ++expert) {
                    release(expert);
                }
            }
        }
        std::uint32_t held = 0;
        for (std::size_t expert = 0; expert < slots.size(); ++expert) {
            if (slots[expert] != kAbsentSlot && keep[expert]) { ++held; }
        }
        std::uint32_t taken = 0;
        for (const std::uint32_t expert : wanted) {
            if (held + taken >= wanted.size()) { break; }
            if (slots[expert] != kAbsentSlot) { continue; }
            if (free_list(bank).empty()) { break; }
            slots[expert]                       = free_list(bank).back();
            free_list(bank).pop_back();
            entries[first[bank] + expert].ready = false;
            ++taken;
        }
        resident_count[bank] = held + taken;
        touch_used();
        required.erase(std::remove_if(required.begin(), required.end(),
                                      [&](const ExpertCacheKey& key) {
                                          return key.bank == bank &&
                                                 slot_of[bank][key.expert] == kAbsentSlot;
                                      }),
                       required.end());
        return true;
    }


    // Q20 device-side admission: the Device named the expert and the ring slot; the host copied the
    // bytes. This makes that pair the bank's residency without a second slot assignment, and hands
    // the slot's previous owner back to the free list.
    bool adopt_slot(std::uint32_t bank, std::uint32_t expert, std::uint32_t slot) {
        if (bank >= banks.size() || expert >= slot_of[bank].size() || slot >= slots_live ||
            prefetch_slot(slot) || !ring_slot(slot)) {
            return false;
        }
        // The ring is per-bank: a slot configured for another bank names bytes this bank's offset
        // table must never address.
        const auto& owned = ring_slots[bank];
        if (std::find(owned.begin(), owned.end(), slot) == owned.end()) { return false; }
        auto& slots = slot_of[bank];
        if (slots[expert] != slot) {
            // One slot names one expert. Clearing the old owner is what keeps the offset table from
            // pointing two rows at the same bytes.
            for (std::uint32_t other = 0; other < slots.size(); ++other) {
                if (other != expert && slots[other] == slot) {
                    slots[other]                        = kAbsentSlot;
                    entries[first[bank] + other].ready = false;
                }
            }
            if (slots[expert] != kAbsentSlot) {
                if (!prefetch_slot(slots[expert]) && !ring_slot(slots[expert])) {
                    free_list(bank).push_back(slots[expert]);
                }
                entries[first[bank] + expert].ready = false;
            }
            slots[expert]                       = slot;
            entries[first[bank] + expert].ready = true;
            required.erase(std::remove_if(required.begin(), required.end(),
                                          [&](const ExpertCacheKey& key) {
                                              return key.bank == bank && key.expert == expert;
                                          }),
                           required.end());
            if (step_gen.size() <= bank) { step_gen.resize(bank + 1, 0); }
            if (bank_generation.size() <= bank) { bank_generation.resize(bank + 1, 0); }
            ++step_gen[bank];
            ++bank_generation[bank];
        } else {
            entries[first[bank] + expert].ready = true;
        }
        resident_count[bank] = static_cast<std::uint32_t>(
            std::count_if(slots.begin(), slots.end(), [](auto value) { return value != kAbsentSlot; }));
        return true;
    }

        // Q20: take a fixed run of slots out of the bank's own free list. The ids are stable for the life
    // of the pool, so the Device can name one and the host can address it without a second lookup.
    void configure_ring(std::uint32_t bank, std::uint32_t slots) {
        if (bank >= banks.size() || slots == 0) { return; }
        auto& owned = ring_slots[bank];
        if (!owned.empty()) { return; }
        auto& list = free_list(bank);
        if (list.size() < slots) {
            throw std::invalid_argument("expert pool cannot reserve a ring for every bank");
        }
        if (slot_role.size() < slots_max) { slot_role.resize(slots_max, kRoleNone); }
        owned.reserve(slots);
        for (std::uint32_t index = 0; index < slots; ++index) {
            const std::uint32_t slot = list.back();
            list.pop_back();
            slot_role[slot] = kRoleRing;
            owned.push_back(slot);
        }
        std::fprintf(stderr, "[ring] bank=%u fixed slots=%u\n", bank, slots);
        std::fflush(stderr);
    }

    std::size_t index(ExpertCacheKey key) const {        if (key.bank >= banks.size() || banks[key.bank].resident ||
            key.expert >= banks[key.bank].count) {
            throw std::out_of_range("expert cache key");
        }
        return first[key.bank] + key.expert;
    }

    // port (sm_89): slots are uniform. Banks may differ in entry size (a layer whose down matrix
    // carries a high plane is 128 KiB larger), so only a slot of max_entry_bytes can be handed to
    // any bank.
    //
    // Per-bank pricing keeps that rule for banks that share a width and only splits the space when
    // they genuinely disagree; `free_list` and `slot_address` are the two places the split shows,
    // so nothing downstream multiplies a slot id by a stride any more.
    std::vector<std::uint32_t>& free_list(std::uint32_t bank) {
        return per_bank_layout ? bank_free[bank] : free_slots;
    }
    [[nodiscard]] std::uint64_t slot_address(std::uint32_t slot) const {
        if (!per_bank_layout) { return std::uint64_t{slot} * slot_bytes; }
        return slot < slot_offset.size() ? slot_offset[slot] : kAbsent;
    }
    std::uint64_t slot_capacity() const { return slot_cap; }

    // Bytes the pool is allowed to use right now.
    std::uint64_t live_bytes() const {
        if (!per_bank_layout) { return slots_live * slot_bytes; }
        std::uint64_t bytes = 0;
        for (std::size_t b = 0; b < banks.size(); ++b) {
            if (banks[b].resident) { continue; }
            bytes += std::uint64_t{bank_slot_live[b]} * bank_stride[b];
        }
        return bytes;
    }

    // Every bank's whole layer fits at once. With per-bank pricing each bank has its own run, so the
    // question is per bank; the uniform space shares one list, so the total is what matters.
    bool holds_every_layer() const noexcept {
        if (per_bank_layout) {
            for (std::size_t b = 0; b < banks.size(); ++b) {
                if (banks[b].resident) { continue; }
                if (bank_slot_live[b] < banks[b].count) { return false; }
            }
            return true;
        }
        std::uint64_t needed = 0;
        for (const auto& bank : banks) {
            if (bank.resident) { continue; }
            needed += bank.count;
        }
        return needed != 0 && needed <= slots_live;
    }

    // Uploads the whole resident set once. A captured graph freezes the expert addresses, so every
    // expert the decode may route to has to be present before the capture runs; afterwards the
    // steady state touches no upload path at all.
    void preload_every_layer() {
        if (!pool || !holds_every_layer()) { return; }
        DeviceScope scope(Device::cuda(ordinal));
        std::size_t staged = 0;
        for (std::uint32_t b = 0; b < banks.size(); ++b) {
            if (banks[b].resident) { continue; }
            for (std::uint32_t e = 0; e < banks[b].count; ++e) {
                if (entries[first[b] + e].ready) { continue; }
                upload_one({b, e}, nullptr, false, staged);
                if (++staged == upload_batch) {
                    const auto settled = cudaStreamSynchronize(nullptr);
                    if (settled != cudaSuccess) { throw std::runtime_error(cudaGetErrorString(settled)); }
                    staged = 0;
                }
            }
        }
        if (staged != 0) {
            const auto settled = cudaStreamSynchronize(nullptr);
            if (settled != cudaSuccess) { throw std::runtime_error(cudaGetErrorString(settled)); }
        }
    }

    // Per-bank heterogeneous pools have to shrink every bank, not just the tail of the id space.
    // The original prefix shrink cut the last stride classes (and a boundary bank) to zero seats;
    // precision's static host-leg pivot then saw banks with no seats and failed, and dynamic
    // prefill refused the layer. Rebuild the same live-run/tail layout with a balanced seat count,
    // clear resident mappings (the next layer reloads on demand) and keep the VmmPool mapped range
    // equal to the new live bytes. Only WDDM idle callers shrink; all requests/contexts are idle.
    std::uint64_t resize_per_bank_uniform(std::uint64_t target_bytes) {
        if (!pool || !per_bank_layout) { return 0; }
        for (const auto& ring : ring_slots) {
            if (!ring.empty()) {
                throw std::invalid_argument(
                    "per-bank expert pool cannot shrink while fixed ring slots are armed");
            }
        }
        std::vector<std::uint32_t> next_live = bank_slot_live;
        const auto live_bytes_now = [&] {
            std::uint64_t total = 0;
            for (std::size_t b = 0; b < banks.size(); ++b) {
                if (!banks[b].resident) {
                    total += static_cast<std::uint64_t>(next_live[b]) * bank_stride[b];
                }
            }
            return total;
        };
        const std::uint64_t target =
            std::min<std::uint64_t>(pool->size(),
                                    align_up(std::max<std::uint64_t>(target_bytes, 1),
                                             kSegmentBytes));
        std::uint64_t bytes = live_bytes_now();
        while (bytes > target) {
            std::size_t widest = banks.size();
            std::uint32_t most = 1;
            for (std::size_t b = 0; b < banks.size(); ++b) {
                if (banks[b].resident) { continue; }
                if (next_live[b] > most) {
                    most = next_live[b];
                    widest = b;
                }
            }
            if (widest == banks.size()) { break; }
            --next_live[widest];
            bytes -= bank_stride[widest];
        }
        if (bytes > target) {
            throw std::invalid_argument(
                "per-bank expert pool cannot shrink below one seat per bank");
        }
        const std::size_t keep = static_cast<std::size_t>(
            std::min<std::uint64_t>(pool->size(), align_up(bytes, kSegmentBytes)));
        if (cudaDeviceSynchronize() != cudaSuccess) {
            throw std::runtime_error("per-bank expert pool uniform resize synchronize failed");
        }
        std::vector<std::size_t> order;
        for (std::size_t b = 0; b < banks.size(); ++b) {
            if (!banks[b].resident) { order.push_back(b); }
        }
        if (layer_window) {
            std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t c) {
                return bank_stride[a] > bank_stride[c];
            });
        }
        std::uint64_t total_max = 0;
        for (const std::size_t b : order) { total_max += bank_slot_max[b]; }
        if (total_max == 0) { throw std::logic_error("per-bank expert pool has no slots"); }
        slot_offset.assign(static_cast<std::size_t>(total_max), 0);
        slot_owner.assign(static_cast<std::size_t>(total_max), 0);
        if (layer_window) {
            class_stride.clear();
            class_base.clear();
            class_end.clear();
            class_banks.clear();
            win_class.assign(banks.size(), 0);
            win_start.assign(banks.size(), 0);
            win_count.assign(banks.size(), 0);
        }
        std::uint64_t base = 0, byte = 0, live_total = 0;
        for (const std::size_t b : order) {
            const auto stride = bank_stride[b];
            if (layer_window) {
                if (class_stride.empty() || class_stride.back() != stride) {
                    class_stride.push_back(stride);
                    class_base.push_back(static_cast<std::uint32_t>(base));
                    class_end.push_back(static_cast<std::uint32_t>(base));
                    class_banks.emplace_back();
                }
                win_class[b] = static_cast<std::uint32_t>(class_stride.size() - 1);
                class_banks.back().push_back(static_cast<std::uint32_t>(b));
            }
            bank_slot_base[b] = static_cast<std::uint32_t>(base);
            const auto count = next_live[b];
            for (std::uint32_t i = 0; i < count; ++i, ++base) {
                slot_offset[base] = byte;
                slot_owner[base] = static_cast<std::uint32_t>(b);
                byte += stride;
            }
            if (layer_window) {
                class_end.back() = static_cast<std::uint32_t>(base);
                win_start[b] = bank_slot_base[b];
                win_count[b] = count;
            }
            live_total += count;
        }
        for (const std::size_t b : order) {
            const auto stride = bank_stride[b];
            for (std::uint32_t i = next_live[b]; i < bank_slot_max[b]; ++i, ++base) {
                slot_offset[base] = byte;
                slot_owner[base] = static_cast<std::uint32_t>(b);
                byte += stride;
            }
        }
        slots_live = live_total;
        slots_max = total_max;
        bank_slot_live = std::move(next_live);
        slot_role.assign(static_cast<std::size_t>(total_max), kRoleNone);
        // The resident mappings are stale under the rebuilt id/offset layout. Drop them;
        // dynamic/ensure loads the experts again on the next fill. This is idle-only.
        for (std::size_t b = 0; b < banks.size(); ++b) {
            if (banks[b].resident) { continue; }
            slot_of[b].assign(banks[b].count, kAbsentSlot);
            resident_count[b] = 0;
            auto& list = bank_free[b];
            list.clear();
            list.reserve(bank_slot_live[b]);
            for (std::uint32_t i = bank_slot_live[b]; i > 0; --i) {
                list.push_back(bank_slot_base[b] + i - 1);
            }
            for (std::uint32_t e = 0; e < banks[b].count; ++e) {
                entries[first[b] + e].ready = false;
                entries[first[b] + e].queued = false;
            }
        }
        prune_required_to_live_slots();
        // A moved layout cannot preserve the old prediction/ring slot ids. WDDM shrink is idle,
        // so drop the prediction region and let dynamic admission use the whole live run.
        prefetch_per_bank = 0;
        prefetch_slots.clear();
        prefetch_owner.clear();
        slot_cap = 0;
        for (std::size_t b = 0; b < banks.size(); ++b) {
            if (banks[b].resident) { continue; }
            slot_cap = std::max<std::uint64_t>(slot_cap, bank_slot_live[b]);
        }
        const std::size_t mapped = pool->mapped();
        if (keep < mapped) { pool->release(mapped - keep, keep); }
        ++layout_generation;
        {
            const auto size = banks.size();
            const auto grow = [size](std::vector<std::uint64_t>& generations) {
                if (generations.size() < size) { generations.resize(size, 0); }
                for (auto& generation : generations) { ++generation; }
            };
            grow(bank_generation);
            grow(hot_gen);
            grow(step_gen);
            grow(prefetch_gen);
        }
        std::fprintf(stderr,
                     "[expert-cache] per-bank uniform shrink: %llu live experts, %llu slots, "
                     "mapped %.1f MiB (seat range %u..%u)\n",
                     static_cast<unsigned long long>(live_total),
                     static_cast<unsigned long long>(slots_live),
                     static_cast<double>(pool->mapped()) / 1048576.0,
                     [&] { std::uint32_t lo = ~0u, hi = 0; for (std::size_t b = 0; b < banks.size(); ++b) { if (!banks[b].resident) { lo = std::min(lo, bank_slot_live[b]); hi = std::max(hi, bank_slot_live[b]); } } return lo; }(),
                     [&] { std::uint32_t hi = 0; for (std::size_t b = 0; b < banks.size(); ++b) { if (!banks[b].resident) { hi = std::max(hi, bank_slot_live[b]); } } return hi; }());
        std::fflush(stderr);
        return live_bytes();
    }

    // Hands device memory back to (or takes it from) the driver. Slots above the new count are
    // dropped, so their experts stream again; the caller must be at a layer boundary because an
    // unmapped slot that a kernel still reads is a use-after-free.
    // A resize is idle-only and may drop slots an old layer's `required` list still names.
    // `wait_for_progress` can never publish a key with no slot, so prune those names before the
    // next drain. Live keys keep their upload state.
    void prune_required_to_live_slots() {
        std::erase_if(required, [&](const ExpertCacheKey& key) {
            if (key.bank >= slot_of.size() || key.expert >= slot_of[key.bank].size()) {
                return true;
            }
            const auto slot = slot_of[key.bank][key.expert];
            return slot == kAbsentSlot || slot >= slots_live;
        });
    }

    std::uint64_t resize(std::uint64_t target_bytes) {
        if (!pool) { return 0; }
        if (per_bank_layout && target_bytes < live_bytes()) {
            return resize_per_bank_uniform(target_bytes);
        }
        std::uint64_t wanted = 0;
        std::size_t keep = 0;
        if (per_bank_layout) {
            // Live ids are ordered [every bank's live run][every bank's spare run], so the new edge
            // is the number of ids whose address starts below the backing we are about to keep.
            keep = static_cast<std::size_t>(
                (align_up(std::max<std::uint64_t>(target_bytes, 1), kSegmentBytes)));
            if (keep > pool->size()) { keep = pool->size(); }
            while (wanted < slot_offset.size() &&
                   slot_offset[wanted] + bank_stride[slot_owner[wanted]] <= keep) {
                ++wanted;
            }
        } else {
            wanted = target_bytes / slot_bytes;
            wanted = std::max<std::uint64_t>(wanted, 1);
            wanted = std::min<std::uint64_t>(wanted, slots_max);
            keep   = static_cast<std::size_t>(
                (wanted * slot_bytes + kSegmentBytes - 1) / kSegmentBytes * kSegmentBytes);
        }
        if (wanted == slots_live) { return live_bytes(); }
        const bool shrank = wanted < slots_live;
        DeviceScope scope(Device::cuda(ordinal));
        const auto settled = cudaDeviceSynchronize();
        if (settled != cudaSuccess) {
            throw std::runtime_error(std::string("expert pool resize: ") +
                                     cudaGetErrorString(settled));
        }
        if (wanted < slots_live) {
            // Q20: a fixed ring slot that the shrink would unmap has no replacement address. The
            // ring is not "expert residency" the resize is allowed to drop.
            for (const auto& owned : ring_slots) {
                for (const auto slot : owned) {
                    if (slot >= wanted) {
                        throw std::invalid_argument(
                            "expert pool cannot shrink below its fixed ring slots");
                    }
                }
            }
            // Experts above the new limit lose their slot; the reservation still owns those
            // addresses, so a grow later hands them out again from the free list.
            for (std::uint32_t b = 0; b < banks.size(); ++b) {
                if (banks[b].resident) { continue; }
                for (std::uint32_t e = 0; e < banks[b].count; ++e) {
                    const auto slot = slot_of[b][e];
                    if (slot == kAbsentSlot || slot < wanted) { continue; }
                    slot_of[b][e]                        = kAbsentSlot;
                    entries[first[b] + e].ready          = false;
                    --resident_count[b];
                }
            }
            if (per_bank_layout) {
                for (auto& list : bank_free) {
                    std::erase_if(list, [&](std::uint32_t slot) { return slot >= wanted; });
                }
            } else {
                std::erase_if(free_slots,
                              [&](std::uint32_t slot) { return slot >= wanted; });
            }
            pool->release(pool->mapped() - keep, keep);
        } else {
            if (per_bank_layout) {
                for (std::uint64_t slot = slots_live; slot < wanted; ++slot) {
                    bank_free[slot_owner[slot]].push_back(static_cast<std::uint32_t>(slot));
                }
            } else {
                for (std::uint64_t slot = slots_live; slot < wanted; ++slot) {
                    free_slots.push_back(static_cast<std::uint32_t>(slot));
                }
            }
            pool->acquire(keep - pool->mapped());
        }
        slots_live = wanted;
        prune_required_to_live_slots();
        if (per_bank_layout) {
            std::fill(bank_slot_live.begin(), bank_slot_live.end(), 0);
            for (std::uint64_t slot = 0; slot < wanted; ++slot) {
                ++bank_slot_live[slot_owner[slot]];
            }
            slot_cap = 0;
            for (std::size_t b = 0; b < banks.size(); ++b) {
                if (banks[b].resident) { continue; }
                slot_cap = std::max<std::uint64_t>(slot_cap, bank_slot_live[b]);
            }
        } else {
            // Shared-slot pools have one `slot_cap` hint for every bank; after a shrink the old
            // per-bank cap can exceed the new fair share (e.g. 19680 -> 19050 slots over 120
            // banks). Static-seat replanning reads resident_capacity(bank), so a stale 164
            // instead of 158 asks the pool for 630 experts that do not exist and the pivot
            // evicts an earlier bank. Recompute the constructor's cap from the live pool.
            std::size_t active_banks = 0;
            for (const auto& bank : banks) {
                if (!bank.resident) { ++active_banks; }
            }
            if (active_banks != 0) {
                slot_cap = std::min<std::uint64_t>(slot_cap, slots_live / active_banks);
            }
            // A shared-slot shrink leaves the old resident mappings below the new edge. They
            // occupy the one global free list while a static-seat replan asks every bank to
            // re-install its (new) pool set in order; early banks can then take slots the late
            // banks still own and the final pivot loses an expert. At this idle boundary drop every
            // mapping and rebuild the free list over the new live range, exactly as the per-bank
            // uniform path does. Ring and prediction regions own slots outside the bank sets, so
            // leave the old partial-shrink behaviour in place when either is armed.
            bool ring_free = true;
            for (const auto& owned : ring_slots) {
                if (!owned.empty()) { ring_free = false; break; }
            }
            if (shrank && ring_free && prefetch_per_bank == 0) {
                for (std::uint32_t b = 0; b < banks.size(); ++b) {
                    if (banks[b].resident) { continue; }
                    slot_of[b].assign(banks[b].count, kAbsentSlot);
                    resident_count[b] = 0;
                    for (std::uint32_t e = 0; e < banks[b].count; ++e) {
                        entries[first[b] + e].ready = false;
                        entries[first[b] + e].queued = false;
                    }
                }
                free_slots.clear();
                free_slots.reserve(static_cast<std::size_t>(slots_live));
                for (std::uint64_t slot = slots_live; slot > 0; --slot) {
                    free_slots.push_back(static_cast<std::uint32_t>(slot - 1));
                }
                std::fill(slot_role.begin(), slot_role.end(), kRoleNone);
                prefetch_slots.clear();
                prefetch_owner.clear();
                prefetch_cursor.clear();
                static_set.assign(banks.size(), {});
                static_ready.assign(banks.size(), 0);
                required.clear();
            }
        }
        if (slot_role.size() < wanted) { slot_role.resize(wanted, kRoleNone); }
        // 13.5 (step 5): the layout just moved. Experts above the new edge lost their slots, and
        // the backing below it changed hands with the driver. The published offset tables name
        // slots, and a stream republishes them exactly when the generations below move - so bump
        // every one of them, for every bank. The per-bank vectors are filled lazily on first
        // placement, so they are sized up first: a resize that arrives before any placement (the
        // pool is elastic from construction) must still invalidate the table a placement
        // publisher would otherwise compare as already published. A table left stale by a shrink
        // still names a segment the driver has taken back, which the GPU reports as an illegal
        // address the first time a grouped kernel reads it (found by the resize-under-load
        // acceptance on the e2 artifact).
        ++layout_generation;
        {
            const auto size = banks.size();
            const auto grow = [size](std::vector<std::uint64_t>& generations) {
                if (generations.size() < size) { generations.resize(size, 0); }
                for (auto& generation : generations) { ++generation; }
            };
            grow(bank_generation);
            grow(hot_gen);
            grow(step_gen);
            grow(prefetch_gen);
        }
        return live_bytes();
    }

    // port (sm_89): Q60. Read the range that covers this turn's keys once, into pinned memory.
    //
    // The shape of the turn decides whether that is possible: the keys must be one bank and one
    // object (a fused artifact keeps a layer's experts in a few contiguous runs of one object, an e2
    // artifact gives each expert its own), the covering range must be bounded, and the reader must be
    // able to answer a byte range at all. Anything else returns null and the caller takes the
    // per-expert path it has always taken - so a run without the switch, or on a source that cannot
    // coalesce, behaves exactly as before.
    const std::byte* cover_for(const std::uint32_t* banks, const std::uint32_t* experts,
                               std::size_t count, std::uint64_t& lo_out, std::uint64_t& end_out) {
        static const bool enabled = std::getenv("NINFER_UPLOAD_COALESCE") != nullptr;
        if (!enabled || count == 0 || file_reader == nullptr) { return nullptr; }
        const auto bank = banks[0];
        if (bank >= files.size()) { return nullptr; }
        const bool trace = std::getenv("NINFER_UPLOAD_TIMING") != nullptr;
        std::uint32_t file_index = 0;
        std::uint64_t lo         = ~std::uint64_t{0};
        std::uint64_t hi         = 0;
        for (std::size_t i = 0; i < count; ++i) {
            if (banks[i] != bank || experts[i] >= files[bank].experts.size()) {
                if (trace) { std::fprintf(stderr, "[cover] reject: bank/expert i=%zu\n", i); }
                return nullptr;
            }
            for (const auto& chunk : files[bank].experts[experts[i]].chunks) {
                if (i == 0) {
                    file_index = chunk.file_index;
                } else if (chunk.file_index != file_index) {
                    if (trace) { std::fprintf(stderr, "[cover] reject: file_index mix\n"); }
                    return nullptr;
                }
                lo = std::min(lo, chunk.file_offset);
                hi = std::max(hi, chunk.file_offset + chunk.bytes);
            }
        }
        constexpr std::uint64_t kMaxCover = 64ULL << 20;
        // The point of a cover is that its bytes are the members' bytes. A range that also spans
        // everything between two experts reads - and copies - the whole gap, so the test is
        // contiguity, not just size: the covering range may not exceed what the members need by more
        // than a small slack. This is also the fuse-vs-e2 dispatch, measured rather than declared -
        // a fused bank's experts are adjacent runs and pass, an e2 bank's are separate objects spread
        // across the file and fail it in one comparison.
        constexpr std::uint64_t kCoverSlack = 1ULL << 20;
        std::uint64_t sum = 0;
        for (std::size_t i = 0; i < count; ++i) {
            for (const auto& chunk : files[bank].experts[experts[i]].chunks) { sum += chunk.bytes; }
        }
        if (hi <= lo || hi - lo > kMaxCover || hi - lo > sum + kCoverSlack) {
            if (trace) {
                std::fprintf(stderr, "[cover] reject: range lo=%llu hi=%llu need=%llu\n",
                             static_cast<unsigned long long>(lo),
                             static_cast<unsigned long long>(hi),
                             static_cast<unsigned long long>(sum));
            }
            return nullptr;
        }
        const auto bytes = static_cast<std::size_t>(hi - lo);
        if (!cover || cover->size() < bytes) {
            cover      = std::make_unique<PinnedHostBuffer>(bytes);
            cover_bytes = hi - lo;
        }
        if (!file_reader->read_range(
                file_index, lo,
                {static_cast<std::byte*>(cover->data()), bytes})) {
            if (trace) { std::fprintf(stderr, "[cover] reject: read_range false\n"); }
            return nullptr;
        }
        ++stat_cover_reads;
        lo_out  = lo;
        end_out = hi;
        return static_cast<const std::byte*>(cover->data());
    }

    // Diagnostic: NINFER_DUMP_ENTRY=<bank>:<expert> writes the assembled entry image and the chunk
    // list that produced it. `bank` may be `all`, and `expert` may be `*` (the first few experts of
    // that bank actually routed by this run) or `first` (the first routed expert of every bank).
    // Only routed experts are ever uploaded, so a fixed index may never appear. Comparing the same
    // bank/expert across two artifacts tells a reader that lands on the wrong bytes apart from a
    // mapping that copies the right bytes to the wrong place.
    void dump_entry(const ExpertCacheKey& key, const ExpertFileEntry& file,
                    const std::byte* image) const {
        static const char* wanted = std::getenv("NINFER_DUMP_ENTRY");
        if (wanted == nullptr) { return; }
        char bank_field[16] = {};
        char expert_field[16] = {};
        if (std::sscanf(wanted, "%15[^:]:%15s", bank_field, expert_field) != 2) { return; }
        const bool any_bank = std::strcmp(bank_field, "all") == 0;
        if (!any_bank && key.bank != static_cast<std::uint32_t>(std::atoi(bank_field))) {
            return;
        }
        const bool any_expert = std::strcmp(expert_field, "*") == 0;
        const bool first_expert = std::strcmp(expert_field, "first") == 0;
        if (!any_expert && !first_expert &&
            key.expert != static_cast<std::uint32_t>(std::atoi(expert_field))) {
            return;
        }
        if (first_expert) {
            static std::vector<std::uint32_t> banks_done;
            for (const auto bank : banks_done) {
                if (bank == key.bank) { return; }
            }
            banks_done.push_back(key.bank);
        } else if (any_expert) {
            static std::vector<std::pair<std::uint32_t, std::uint32_t>> seen;
            constexpr std::size_t kLimit = 4096;
            std::size_t same_bank = 0;
            for (const auto& entry : seen) {
                if (entry.first != key.bank) { continue; }
                ++same_bank;
                if (entry.second == key.expert) { return; }
            }
            if (same_bank >= (any_bank ? 8u : 4096u)) { return; }
            seen.emplace_back(key.bank, key.expert);
        }
        char path[256];
        std::snprintf(path, sizeof(path), "entry-%u-%u.bin", key.bank, key.expert);
        if (FILE* out = std::fopen(path, "wb")) {
            std::fwrite(image, 1, static_cast<std::size_t>(file.image_bytes), out);
            std::fclose(out);
        }
        std::snprintf(path, sizeof(path), "entry-%u-%u.chunks", key.bank, key.expert);
        if (FILE* out = std::fopen(path, "w")) {
            std::fprintf(out, "image_bytes %llu\n",
                         static_cast<unsigned long long>(file.image_bytes));
            for (const auto& chunk : file.chunks) {
                std::fprintf(out, "chunk %llu %llu %llu %llu\n",
                             static_cast<unsigned long long>(chunk.file_index),
                             static_cast<unsigned long long>(chunk.file_offset),
                             static_cast<unsigned long long>(chunk.bytes),
                             static_cast<unsigned long long>(chunk.image_offset));
            }
            std::fclose(out);
        }
        std::fprintf(stderr, "[dump] bank=%u expert=%u image=%llu bytes\n", key.bank, key.expert,
                     static_cast<unsigned long long>(file.image_bytes));
    }

    // port (sm_89): one artifact read in flight, issued before the turn's upload loop reaches its key.
    // The tier read one expert, waited, copied, then moved on - a queue depth of one, measured at
    // 3.5 GB/s against a 7 GB/s device. begin_entry is the reader's async half; a pre-read is used only
    // when its byte count comes back exactly, so it can only ever save work.
    struct ReadAhead {
        int bank          = -1;
        int expert        = -1;
        std::byte* dest   = nullptr;
        std::size_t bytes = 0;
        std::vector<std::unique_ptr<artifact::DirectReadState>> states;
    };
    std::vector<ReadAhead> pending_reads;

    const ExpertFileEntry* find_file(int bank, int expert) const {
        if (file_reader == nullptr || bank < 0 || bank >= static_cast<int>(files.size())) {
            return nullptr;
        }
        const auto& bank_files = files[static_cast<std::size_t>(bank)];
        if (expert < 0 || expert >= static_cast<int>(bank_files.experts.size())) { return nullptr; }
        const auto& candidate = bank_files.experts[static_cast<std::size_t>(expert)];
        return candidate.image_bytes ? &candidate : nullptr;
    }

    bool prefetch_read(ExpertCacheKey key, std::byte* dest, std::size_t bytes) {
        static std::atomic<unsigned> calls{0}, declined{0};
        ++calls;
        const auto* file = find_file(key.bank, key.expert);
        if (file == nullptr || file->image_bytes != bytes) {
            if ((++declined % 256u) == 1u) {
                std::fprintf(stderr, "[read-ahead] declined=%u/%u no-file\n", declined.load(), calls.load());
            }
            return false;
        }
        std::vector<std::unique_ptr<artifact::DirectReadState>> states;
        if (!file_reader->begin_entry(*file, {dest, bytes}, states)) {
            if ((++declined % 256u) == 1u) {
                std::fprintf(stderr, "[read-ahead] declined=%u/%u begin-false\n", declined.load(), calls.load());
            }
            return false;
        }
        pending_reads.push_back({static_cast<int>(key.bank), static_cast<int>(key.expert), dest,
                                  bytes, std::move(states)});
        return true;
    }

    bool join_prefetch(ExpertCacheKey key, std::byte* dest, std::size_t bytes) {
        for (std::size_t i = 0; i < pending_reads.size(); ++i) {
            auto& pending = pending_reads[i];
            if (pending.bank != key.bank || pending.expert != key.expert ||
                pending.dest != dest || pending.bytes != bytes) {
                continue;
            }
            const auto got = file_reader->complete_entry(pending.states);
            pending_reads.erase(pending_reads.begin() + static_cast<std::ptrdiff_t>(i));
            return got == bytes;
        }
        return false;
    }

    void drop_prefetches() { pending_reads.clear(); }

    // ledger 103: the stream a turn's copies go on. Its own stream when one can be had, the caller's
    // stream when the caller is capturing a graph (nothing may be submitted off the capture) or the
    // driver refused a second stream - in both of those cases the old single-FIFO shape is exactly
    // what runs, so a fallback is a loss of overlap and never of correctness.
    cudaStream_t copies_for(cudaStream_t stream) {
        if (capture_active || copies_on_caller_stream) { return stream; }
        // A/B switch, read once: the same binary has to be able to measure the FIFO it replaces, or
        // the comparison is across builds and this box moves more than the difference being measured.
        static const bool enabled = [] {
            const char* value = std::getenv("NINFER_UPLOAD_COPY_STREAM");
            return value == nullptr || value[0] != '0';
        }();
        if (!enabled) { return stream; }
        if (copy_stream == nullptr) {
            if (cudaStreamCreateWithFlags(&copy_stream, cudaStreamNonBlocking) != cudaSuccess) {
                copy_stream = nullptr;
                if (!copy_stream_reported) {
                    copy_stream_reported = true;
                    std::fprintf(stderr,
                                 "[copy] upload stream refused by the driver; copies stay on the "
                                 "consumer stream\n");
                    std::fflush(stderr);
                }
                return stream;
            }
        }
        if (!copy_stream_reported) {
            copy_stream_reported = true;
            const std::size_t slab_mib =
                staging_slab_bytes * upload_turns / (1024U * 1024U);
            std::fprintf(stderr,
                         "[copy] upload stream on, turns=%zu (NINFER_UPLOAD_TURNS) ahead=%zu "
                         "(NINFER_UPLOAD_AHEAD) staging=%zuMiB "
                         "pinned, consumer ordered per turn by event\n",
                         upload_turns, upload_ahead, slab_mib);
            std::fflush(stderr);
        }
        return copy_stream;
    }

    static bool event_at(cudaEvent_t& event) {
        if (event != nullptr) { return true; }
        return cudaEventCreateWithFlags(&event, cudaEventDisableTiming) == cudaSuccess;
    }
    static const char* event_state(cudaEvent_t event) {
        if (event == nullptr) { return "none"; }
        const auto status = cudaEventQuery(event);
        if (status == cudaSuccess) { return "ready"; }
        if (status == cudaErrorNotReady) { return "pending"; }
        return cudaGetErrorString(status);
    }
    // ledger 104: every host wait in the upload path goes through here, so that a wait which outlives
    // NINFER_UPLOAD_WATCHDOG_MS prints the ring and aborts instead of parking the process on an event
    // nobody records.
    //
    // The wait itself is still the driver's blocking call. Polling it (cudaEventQuery + a sleep) is the
    // obvious way to notice a deadline, and it was measured at 4.8 tok/s decode against 23.4 with the
    // blocking form on this box - the polling was the cost, not the copies. So the deadline is watched
    // from a supervisor thread instead, and the hot path is unchanged.
    bool wait_for_event(cudaEvent_t event, const char* what, std::size_t slab) {
        if (event == nullptr) { return true; }
        if (watchdog_ms <= 0) {
            const auto plain = cudaEventSynchronize(event);
            if (plain != cudaSuccess) {
                throw std::runtime_error(std::string("expert upload wait: ") +
                                         cudaGetErrorString(plain));
            }
            return true;
        }
        start_watchdog();
        {
            std::lock_guard<std::mutex> guard(wd_mutex);
            watchdog_slab = slab;
            wd_wait_what.store(what);
            const auto now_us = steady_us();
            wd_wait_start.store(now_us);
            // Published last: the supervisor only acts on a deadline it can see.
            wd_wait_deadline.store(now_us + static_cast<long long>(watchdog_ms) * 1000);
        }
        const auto status = cudaEventSynchronize(event);
        wd_wait_deadline.store(0);
        wd_wait_what.store(nullptr);
        if (status != cudaSuccess) {
            throw std::runtime_error(std::string("expert upload wait: ") +
                                     cudaGetErrorString(status));
        }
        return true;
    }
    static long long steady_us() {
        return static_cast<long long>(std::chrono::duration_cast<std::chrono::microseconds>(
                                          std::chrono::steady_clock::now().time_since_epoch())
                                          .count());
    }
    void start_watchdog() {
        if (wd_thread.joinable()) { return; }
        wd_thread = std::thread([this] {
            while (!wd_stop.load()) {
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
                const auto deadline = wd_wait_deadline.load();
                if (deadline == 0) { continue; }
                const auto now = steady_us();
                if (now < deadline) { continue; }
                std::lock_guard<std::mutex> guard(wd_mutex);
                dump_ring(wd_wait_what.load(), static_cast<double>(now - wd_wait_start.load()) / 1000.0,
                          watchdog_slab);
                std::fflush(stderr);
                std::abort();
            }
        });
    }
    void stop_watchdog() {
        wd_stop.store(true);
        if (wd_thread.joinable()) { wd_thread.join(); }
    }
    void dump_ring(const char* what, double waited_ms, std::size_t slab) const {
        // Read without a lock by design: the caller is the watchdog and the process aborts on the next
        // line, so this print only has to be readable, not to serialise with the collecting turn.
        unsigned collecting = 0, submitted = 0;
        for (const auto& trace : slab_trace) {
            if (std::strcmp(trace.stage, "collecting") == 0) { ++collecting; }
            if (std::strcmp(trace.stage, "submitted") == 0) { ++submitted; }
        }
        std::fprintf(stderr,
                     "[upload-watchdog] %s on slab %zu waited %.1f ms; turns=%zu batch=%zu "
                     "turn=%llu collecting=%u submitted=%u pending_mask=0x%08x\n",
                     what, slab, waited_ms, upload_turns, upload_batch,
                     static_cast<unsigned long long>(staging_turn), collecting, submitted,
                     static_cast<unsigned>(turn_pending_bits));
        for (std::size_t i = 0; i < slab_trace.size(); ++i) {
            std::fprintf(stderr,
                         "[upload-watchdog]   slab %zu turn=%llu stage=%s waiter=%s bytes=%zu "
                         "slab_event=%s/%d turn_event=%s/%d\n",
                         i, static_cast<unsigned long long>(slab_trace[i].turn),
                         slab_trace[i].stage, slab_trace[i].waiter, slab_trace[i].bytes,
                         event_state(staging_slab_event[i]), staging_slab_armed[i] ? 1 : 0,
                         event_state(turn_event[i]), turn_event_armed[i] ? 1 : 0);
        }
        std::fprintf(stderr,
                     "[upload-watchdog]   staging_offset=%zu slab_bytes=%zu copy_stream=%p "
                     "consumer_event=%s\n",
                     staging_offset, staging_slab_bytes,
                     reinterpret_cast<const void*>(copy_stream), event_state(consumer_event));
        std::fflush(stderr);
    }
    void upload_one(ExpertCacheKey key, cudaStream_t stream, bool settle = true,
                    std::size_t staging_slot = 0, std::vector<UploadOp>* batch = nullptr,
                    const std::byte* cover_base = nullptr, std::uint64_t cover_lo = 0,
                    std::uint64_t cover_end = 0, std::vector<CopyJob>* deferred = nullptr,
                    std::vector<std::shared_ptr<StageBlock>>* copy_blocks = nullptr,
                    std::vector<StageRead>* reads = nullptr,
                    std::vector<std::shared_ptr<StageBlock>>* read_blocks = nullptr,
                    std::vector<std::size_t>* slots = nullptr,
                    std::vector<ExpertCacheKey>* publish = nullptr,
                    std::vector<std::uint32_t>* publish_slots = nullptr,
                    std::uint64_t arena_token = 0) {
        // Ledger 132 probe: how long ONE upload_one call takes. It runs once per (bank,expert) -
        // about 540 times a layer - so 94 us here would be the whole 76 ms/layer of ffn host time.
        // RAII so every early return is counted. The getenv is hoisted into a static on purpose:
        // calling it per op would cost more than the thing being measured.
        struct OpTimer {
            std::chrono::steady_clock::time_point t0{std::chrono::steady_clock::now()};
            ~OpTimer() {
                static const bool on = std::getenv("NINFER_OP_SPLIT") != nullptr;
                if (!on) { return; }
                static std::atomic<std::uint64_t> us_total{0}, n_ops{0};
                us_total.fetch_add(static_cast<std::uint64_t>(
                    std::chrono::duration_cast<std::chrono::microseconds>(
                        std::chrono::steady_clock::now() - t0).count()));
                const auto n = n_ops.fetch_add(1, std::memory_order_relaxed) + 1;
                if (n % 2000 == 0) {
                    std::fprintf(stderr, "[op] n=%llu us/op=%.2f total=%llu ms\n",
                                 (unsigned long long)n,
                                 double(us_total.load()) / double(n),
                                 (unsigned long long)(us_total.load() / 1000));
                    std::fflush(stderr);
                }
            }
        } op_timer;
        const auto& bank = banks[key.bank];
        auto& entry = entries[index(key)];
        const auto slot = slot_of[key.bank][key.expert];
        if (slot == kAbsentSlot) { return; }
        if (slot >= slots_live) {
            throw std::runtime_error("expert slot is not backed: slot=" + std::to_string(slot) +
                                     " live=" + std::to_string(slots_live));
        }
        entry.offset = slot_address(slot);
        if (!pool || pool->mapped() == 0) {
            throw std::runtime_error("expert pool has no Device storage");
        }
        const auto limit = pool->mapped();
        if (entry.offset == kAbsent || entry.offset > limit ||
            bank.entry_bytes > limit - entry.offset) {
            throw std::runtime_error("expert slot is inconsistent: offset=" +
                                     std::to_string(entry.offset) + " entry=" +
                                     std::to_string(bank.entry_bytes) + " pool=" +
                                     std::to_string(limit) + " bank=" +
                                     std::to_string(key.bank) + " expert=" +
                                     std::to_string(key.expert));
        }
        auto* base = static_cast<std::byte*>(pool->data()) + entry.offset;

        const ExpertFileEntry* file = nullptr;
        // Ledger 119: which staging slots this turn touched. It lives on the turn, not on the cache,
        // because two turns can be picked before either is submitted - a shared list would have its
        // second half cleared by the first turn's submit, and its slab event would never be armed.
        const auto note_staged = [&] {
            if (slots != nullptr) {
                slots->push_back(staging_slot);
            } else {
                staging_used.push_back(staging_slot);
            }
        };
        // Ledger 119: an expert is published by the submit half, after its DMA has been issued, not
        // here - the pick runs up to `stage_depth-1` turns ahead of the submit, so a `ready` written
        // at pick time names a slot whose bytes are still being staged or not yet even copied.
        const auto publish_here = [&] {
            if (publish != nullptr) {
                publish->push_back(key);
                if (publish_slots != nullptr) { publish_slots->push_back(slot); }
                entry.queued = true;
            } else {
                entry.ready    = true;
                entry.last_use = ++epoch;
                ++uploads;
            }
        };
        if (file_reader && key.bank < files.size() &&
            key.expert < files[key.bank].experts.size()) {
            const auto& candidate = files[key.bank].experts[key.expert];
            if (candidate.image_bytes) { file = &candidate; }
        }
        if (file) {
            // port (sm_89): the layout sizes slots from its own entry_bytes, and the tier's capacity is
            // decided by that number, so the one thing worth checking is whether it agrees with what
            // the artifact actually stores. Printed for the largest bank seen (not the first), because
            // a bank that agrees can sit next to one that does not.
            if (std::getenv("NINFER_ENTRY_SIZE") != nullptr) {
                static std::uint64_t widest = 0;
                if (bank.entry_bytes > widest) {
                    widest = bank.entry_bytes;
                    std::fprintf(stderr,
                                 "[entry] bank=%u artifact_image=%llu payload=%llu entry_bytes=%llu "
                                 "slot=%llu\n",
                                 static_cast<unsigned>(key.bank),
                                 static_cast<unsigned long long>(file->image_bytes),
                                 static_cast<unsigned long long>(bank.payload_bytes),
                                 static_cast<unsigned long long>(bank.entry_bytes),
                                 static_cast<unsigned long long>(slot_bytes));
                    std::fflush(stderr);
                }
            }
            // port (sm_89): the pinned host tier is the best source when it holds this expert. It is
            // the same working set the CPU half reads, already locked. Its slot is not stable while
            // a fill window is open (fill_parallel writes slot bytes holding only that window), so
            // take a private snapshot under the tier's writer exclusion and key/owner validation,
            // then DMA out of the snapshot - never out of the live arena slot. The snapshot lives in
            // this turn's slice of the pinned staging slab, whose event already keeps it alive until
            // the copies that read it have landed. Falls through to the mapped artifact when the
            // arena does not hold (or cannot safely hand over) this expert.
            if (arena_source != nullptr) {
                std::uint64_t arena_bytes = 0;
                const std::byte* arena_image = nullptr;
                bool arena_leased = false;
                // task93: a pinned, DMA-ready arena can be the copy engine's source directly as long
                // as the slot is leased until the turn event lands. The lease is validated under the
                // same window+mutex as the snapshot, and the lease core refuses any claim/write that
                // would replace its owner while the count is live. Pageable arenas keep the snapshot.
                if (batch != nullptr && arena_token != 0 &&
                    arena_source->arena_image_dma_ready(key.bank, key.expert)) {
                    auto lease = arena_source->arena_lease_image(key.bank, key.expert, arena_token);
                    if (lease) {
                        arena_image = lease->host_ptr;
                        arena_bytes = lease->bytes;
                        arena_leased = true;
                        static const bool lease_trace =
                            std::getenv("NINFER_ARENA_LEASE_TRACE") != nullptr;
                        if (lease_trace) {
                            static std::atomic<std::uint64_t> n_lease{0}, b_lease{0};
                            const auto n = n_lease.fetch_add(1, std::memory_order_relaxed) + 1;
                            const auto b =
                                b_lease.fetch_add(arena_bytes, std::memory_order_relaxed) +
                                arena_bytes;
                            if (n == 1 || n % 8192 == 0) {
                                std::fprintf(stderr,
                                             "[arena-lease] n=%llu bytes=%.2fMB avg=%.0fB\n",
                                             static_cast<unsigned long long>(n),
                                             static_cast<double>(b) / (1024.0 * 1024.0),
                                             static_cast<double>(b) / static_cast<double>(n));
                                std::fflush(stderr);
                            }
                        }
                    }
                }
                if (!arena_leased && staging != nullptr && file->image_bytes <= max_entry_bytes &&
                    staging_slot <= staging->size() &&
                    file->image_bytes <= staging->size() - staging_slot) {
                    auto* snapshot = static_cast<std::byte*>(staging->data()) + staging_slot;
                    if (arena_source->arena_image_copy(key.bank, key.expert, snapshot,
                                                       file->image_bytes, arena_bytes)) {
                        arena_image = snapshot;
                    }
                }
                // Ledger 113: every Nth arena hit USED to be served from the artifact on purpose, so
                // the cold side of the warm-tier decision kept producing a number while the warm side
                // won (1y.7 step 3f). That default made the invariant "SSD -> RAM -> VRAM" false by
                // design: on the 452-token prompt it was 352 MB of the 398 MB that `[upload-src]`
                // called `ssd`, i.e. every upload's 64th was an artifact read with the slot sitting
                // right there. A measurement that costs the run it measures is only right when asked
                // for, so the probe is now opt-in: NINFER_ARENA_PROBE=N turns it on, absent means a
                // host slot is always answered with "RAM copy".
                static const std::uint64_t probe_every = [] {
                    const char* value = std::getenv("NINFER_ARENA_PROBE");
                    return value != nullptr && *value != '\0'
                               ? std::strtoull(value, nullptr, 10)
                               : std::uint64_t{0};
                }();
                static std::uint64_t arena_hits_seen = 0;
                bool probe_cold = false;
                if (probe_every != 0 && arena_image != nullptr && arena_bytes != 0) {
                    probe_cold = (++arena_hits_seen % probe_every) == 0;
                }
                if (probe_cold) {
                    ++stat_arena_probes;
                    arena_image = nullptr;
                    arena_bytes = 0;
                }
                if (arena_image != nullptr && arena_bytes != 0) {
                    ++stat_arena_experts;
                    // Verification: does the arena actually hold this expert's image? Cheap to ask,
                    // and it separates "the pinned tier hands over the wrong bytes" from everything
                    // else that could make a run produce empty text.
                    static const bool verify = std::getenv("NINFER_ARENA_VERIFY") != nullptr;
                    bool usable = true;
                    if (verify && arena_bytes == file->image_bytes) {
                        static std::size_t checks = 0;
                        if (checks < 40) {
                            ++checks;
                            std::vector<std::byte> reference(
                                static_cast<std::size_t>(file->image_bytes));
                            file_reader->read_entry_cached(
                                *file, {reference.data(), reference.size()});
                            const auto same = std::memcmp(reference.data(), arena_image,
                                                          reference.size()) == 0;
                            if (!same) {
                                std::fprintf(stderr,
                                             "[arena] MISMATCH bank=%u expert=%u bytes=%llu\n",
                                             key.bank, key.expert,
                                             static_cast<unsigned long long>(arena_bytes));
                                usable = false;
                            } else if (checks <= 3) {
                                std::fprintf(stderr, "[arena] match bank=%u expert=%u bytes=%llu\n",
                                             key.bank, key.expert,
                                             static_cast<unsigned long long>(arena_bytes));
                            }
                        }
                    } else if (verify && arena_bytes != file->image_bytes) {
                        static std::size_t mismatched = 0;
                        if (mismatched++ < 5) {
                            std::fprintf(stderr,
                                         "[arena] SIZE bank=%u expert=%u arena=%llu file=%llu\n",
                                         key.bank, key.expert,
                                         static_cast<unsigned long long>(arena_bytes),
                                         static_cast<unsigned long long>(file->image_bytes));
                        }
                        usable = false;
                    }
                    if (usable && batch != nullptr) {
                        // The snapshot is already in the turn's pinned slab, so it can be named by
                        // the batch directly. note_staged() makes the slab's completion event cover
                        // the DMA that reads it, exactly as for an artifact read into the slab.
                        ++stat_push;
                        note_staged();
                        batch->push_back({base, arena_image, static_cast<std::size_t>(arena_bytes),
                                          staging_slot});
                        publish_here();
                        ++stat_arena;
                        // Keep the old diagnostic's meaning: it counted the pageable-tier reads
                        // that had to be staged. Every arena read is now a snapshot, but only those
                        // would have needed a CPU copy under the old split.
                        if (!arena_source->arena_image_dma_ready(key.bank, key.expert)) {
                            ++stat_staged;
                        }
                        // Ledger 110: the RAM leg. The source is the tier's own committed slot, so the
                        // SSD -> RAM -> VRAM order holds and no artifact read is on this path.
                        turn_ram_bytes += banks[key.bank].payload_bytes;
                        ++turn_uploads;
                        return;
                    }
                    // V10-12: every plain async copy in this file names its direction; the batch
                    // publication below is a different call. The sites that throw keep the driver's
                    // code by asking copy_bytes_status for it.
                    const auto status =
                        core::copy_bytes_status(base, arena_image,
                                                static_cast<std::size_t>(arena_bytes),
                                                core::TransferDirection::HostToDevice, stream);
                    if (status != cudaSuccess) {
                        throw std::runtime_error(cudaGetErrorString(status));
                    }
                    turn_ram_bytes += banks[key.bank].payload_bytes;
                    ++turn_uploads;
                    if (settle) { (void)cudaStreamSynchronize(stream); }
                }
            }
            // port (sm_89): the reader can name the slices, so each expert is read once from the
            // page cache into the pinned ring instead of through read_entry's chunk loop.
            std::vector<ExpertBlobSpan> direct;
            // Ledger 119: the RAM tier could not answer for this expert, so its bytes have to come
            // off the artifact. With the preparer owning the turn that read is NOT taken here: the
            // destination the DMA will leave from (this turn's slab) is recorded, and the preparer
            // reads it through the reader's deep queue - SSD -> slab, four lanes deep - off the layer
            // thread. That is the forced-small-window arm's leg; with the shipped window it is empty.
            if (reads != nullptr && cover_base == nullptr) {
                if (!staging || file->image_bytes > max_entry_bytes ||
                    staging_slot + max_entry_bytes > staging->size()) {
                    throw std::runtime_error("expert file image exceeds the staging buffer");
                }
                auto* host_base = static_cast<std::byte*>(staging->data()) + staging_slot;
                reads->push_back({file, host_base, static_cast<std::size_t>(file->image_bytes),
                                  key.bank, key.expert});
                // One read, one block: the preparer completes it when that entry's bytes land.
                if (read_blocks != nullptr) {
                    read_blocks->push_back(std::make_shared<StageBlock>());
                }
                turn_ssd_bytes += banks[key.bank].payload_bytes;
                ++turn_ondemand;
                ++turn_uploads;
                ++stat_file_experts;
                if (batch != nullptr) {
                    ++stat_push;
                    note_staged();
                    batch->push_back({base, host_base, static_cast<std::size_t>(file->image_bytes),
                                      staging_slot});
                    publish_here();
                    return;
                }
            }
            if (file_reader->spans(*file, direct) && !direct.empty()) {
                ++stat_direct;
                // Ledger 113: which upload took the artifact with a tier present, said per expert
                // rather than as a total, so a leg the counters cannot name is not left to guesswork.
                static const bool detail = std::getenv("NINFER_UPLOAD_SRC_DETAIL") != nullptr;
                if (detail) {
                    std::fprintf(stderr, "[upload-ssd] bank=%u expert=%u tier=%d\n", key.bank,
                                 key.expert, arena_source != nullptr ? 1 : 0);
                    std::fflush(stderr);
                }
                // Ledger 110: this branch memcpys out of the artifact's own mapping - a page-cache
                // read issued on the upload's critical path, which is the (ii) source B forbids. It is
                // counted here rather than changed: the fix is the next item's async SSD -> RAM leg.
                turn_ssd_bytes += banks[key.bank].payload_bytes;
                ++turn_ondemand;
                ++turn_uploads;
                // port (sm_89): a span names page-cache bytes in the artifact's file mapping, which
                // is not pinned memory. DMA-ing straight out of a file section is what raised
                // cudaErrorAlreadyMapped asynchronously on WDDM - the status only surfaced at the
                // next kernel launch, and only for experts whose file pages happened to collide with
                // an existing mapping. The spans are still the cheap source; the copy now lands in
                // the pinned staging ring first, which is the source the driver can map without
                // ambiguity. Same ring, same event wait, same one-DMA-per-expert shape as read_entry.
                if (!staging || file->image_bytes > max_entry_bytes ||
                    staging_slot + max_entry_bytes > staging->size()) {
                    throw std::runtime_error("expert file image exceeds the staging buffer");
                }
                auto* host_base = static_cast<std::byte*>(staging->data()) +
                                  staging_slot;
                // port (sm_89): the wait for the copy that used this memory moved to the start of the
                // turn - one turn owns one packed slab and one event now (see the cursor in the loop).
                for (const auto& span : direct) {
                    if (span.image_offset > file->image_bytes ||
                        span.bytes > file->image_bytes - span.image_offset) {
                        throw std::runtime_error("expert span lies outside its entry image");
                    }
                    // port (sm_89): recorded, not copied, when the caller hands a job list - the
                    // memcpy is the whole cost of this leg (see CopyPool) and it runs better over the
                    // turn's entries than per entry.
                    if (deferred != nullptr) {
                        deferred->push_back({host_base + span.image_offset, span.source,
                                             static_cast<std::size_t>(span.bytes)});
                    } else {
                        std::memcpy(host_base + span.image_offset, span.source,
                                    static_cast<std::size_t>(span.bytes));
                    }
                }
                if (deferred == nullptr) { dump_entry(key, *file, host_base); }
                if (batch != nullptr) {
                    ++stat_push;
                    // One expert image over the slab: one block for the whole set of span jobs.
                    if (copy_blocks != nullptr) {
                        copy_blocks->push_back(std::make_shared<StageBlock>());
                    }
                    note_staged();
                    batch->push_back({base, host_base, static_cast<std::size_t>(file->image_bytes),
                                      staging_slot});
                    publish_here();
                    return;
                }
                const auto copied =
                    core::copy_bytes_status(base, host_base,
                                            static_cast<std::size_t>(file->image_bytes),
                                            core::TransferDirection::HostToDevice, stream);
                if (copied != cudaSuccess) { throw std::runtime_error(cudaGetErrorString(copied)); }
                if (settle) {
                    const auto settled = cudaStreamSynchronize(stream);
                    if (settled != cudaSuccess) {
                        throw std::runtime_error(cudaGetErrorString(settled));
                    }
                }
            } else {
                // port (sm_89): Q60. If this turn's cover was read in one go, the expert's slices are
                // already in pinned memory: name them and let the batch copy from there. Every chunk
                // has to lie inside the cover, or the bytes would be someone else's - so the test is
                // per chunk, not per expert.
                if (cover_base != nullptr && batch != nullptr) {
                    bool covered = !file->chunks.empty();
                    for (const auto& chunk : file->chunks) {
                        if (chunk.file_offset < cover_lo ||
                            chunk.bytes > cover_end - chunk.file_offset) {
                            covered = false;
                            break;
                        }
                    }
                    if (covered) {
                        for (const auto& chunk : file->chunks) {
                            ++stat_push;
                            batch->push_back({base + chunk.image_offset,
                                              cover_base + (chunk.file_offset - cover_lo),
                                              chunk.bytes, staging_slot + chunk.image_offset});
                        }
                        publish_here();
                        ++stat_coalesced;
                        // Ledger 110: the cover is one read of the artifact into pinned memory, made
                        // inside this turn - an on-demand artifact read by definition.
                        turn_ssd_bytes += banks[key.bank].payload_bytes;
                        ++turn_ondemand;
                        ++turn_uploads;
                        return;
                    }
                }
                // The artifact is the source: one fetch into staging, one copy to the pool.
                if (!staging || file->image_bytes > max_entry_bytes ||
                    staging_slot + max_entry_bytes > staging->size()) {
                    throw std::runtime_error("expert file image exceeds the staging buffer");
                }
                auto* host_base = static_cast<std::byte*>(staging->data()) +
                                  staging_slot;
                // port (sm_89): `staging_slot` is now a byte offset into a packed slab and the wait
                // for the copy that used this memory moved to the start of the turn, because one turn
                // owns one slab and one event. See the cursor in the turn loop.
                {
                    const auto read_begin = std::chrono::steady_clock::now();
                    static const bool detail = std::getenv("NINFER_UPLOAD_SRC_DETAIL") != nullptr;
                    const bool joined =
                        join_prefetch(key, host_base, static_cast<std::size_t>(file->image_bytes));
                    if (detail) {
                        std::fprintf(stderr, "[upload-ssd] bank=%u expert=%u tier=%d joined=%d\n",
                                     key.bank, key.expert, arena_source != nullptr ? 1 : 0,
                                     joined ? 1 : 0);
                        std::fflush(stderr);
                    }
                    if (!joined) {
                        file_reader->read_entry(
                            *file, {host_base, static_cast<std::size_t>(file->image_bytes)});
                        // Ledger 110: a buffered read of the artifact, issued here and waited on before
                        // the copy leaves - the (ii) source B forbids. A join_prefetch hit above is
                        // NOT this: that read was issued by the read-ahead ring before this turn, so
                        // its bytes were already in RAM when the copy was collected.
                        turn_ssd_bytes += banks[key.bank].payload_bytes;
                        ++turn_ondemand;
                    } else {
                        turn_ram_bytes += banks[key.bank].payload_bytes;
                    }
                    ++turn_uploads;
                    stat_read_us += std::chrono::duration<double, std::micro>(
                                        std::chrono::steady_clock::now() - read_begin)
                                        .count();
                    ++stat_file_experts;
                }
                dump_entry(key, *file, host_base);
                if (batch != nullptr) {
                    ++stat_push;
                    // Ledger 119: this path read the entry into the slab on this thread, so its block
                    // is complete before the turn is even handed off - no promise is needed, and the
                    // submit waits only on blocks that can still be outstanding.
                    note_staged();
                    batch->push_back({base, host_base, static_cast<std::size_t>(file->image_bytes),
                                      staging_slot});
                    publish_here();
                    return;
                }
                const auto status =
                    core::copy_bytes_status(base, host_base,
                                            static_cast<std::size_t>(file->image_bytes),
                                            core::TransferDirection::HostToDevice, stream);
                if (status != cudaSuccess) { throw std::runtime_error(cudaGetErrorString(status)); }
                if (settle) { (void)cudaStreamSynchronize(stream); }
            }
        } else {
            const auto& view = views[key.bank];
            ++stat_views;
            if (!view.gate_up.valid() || !view.down.valid()) {
                throw std::runtime_error("expert has neither an artifact entry nor a Host replica");
            }
            const auto copy  = [&](ExpertPlaneKind kind, LayoutRegion region, bool down) {
                if (!region.bytes) { return; }
                const auto span = down ? view.down.plane(kind, key.expert)
                                       : view.gate_up.plane(kind, key.expert);
                if (span.device != Device::cpu() || span.bytes != region.bytes) {
                    throw std::runtime_error("expert cache source is not a matching Host plane");
                }
                if (batch != nullptr) {
                    ++stat_push;
                    batch->push_back({base + region.offset, span.data, region.bytes,
                                      staging_slot + region.offset});
                    return;
                }
                const auto status = core::copy_bytes_status(base + region.offset, span.data,
                                                            region.bytes,
                                                            core::TransferDirection::HostToDevice,
                                                            stream);
                if (status != cudaSuccess) { throw std::runtime_error(cudaGetErrorString(status)); }
            };
            copy(ExpertPlaneKind::Codes, bank.codes, false);
            copy(ExpertPlaneKind::High, bank.high, false);
            copy(ExpertPlaneKind::Scales, bank.scales, false);
            copy(ExpertPlaneKind::Codes, bank.down_codes, true);
            copy(ExpertPlaneKind::High, bank.down_high, true);
            copy(ExpertPlaneKind::Scales, bank.down_scales, true);
            if (batch == nullptr && settle) { (void)cudaStreamSynchronize(stream); }
        }
        publish_here();
    }

    // ---- Ledger 119: the preparer --------------------------------------------------------------
    //
    // One worker, FIFO over the turns the step thread hands it. It moves bytes into a turn's pinned
    // slab and nothing else: no slot is claimed, no table is written, no window moves. The step
    // thread is the only one that names destinations (`upload_one` ran before the hand-off) and the
    // only one that submits the DMA.
    void start_stager() {
        if (!stage_enabled || stage_thread.joinable()) { return; }
        stage_thread = std::thread([this] { stage_worker(); });
    }

    void stop_stager() {
        {
            std::lock_guard<std::mutex> guard(stage_mutex);
            stage_stop = true;
        }
        stage_cv.notify_all();
        if (stage_thread.joinable()) { stage_thread.join(); }
    }

    void stage_worker() {
        // Ledger 305: this thread records the read-done events, so it needs the device current. It is
        // bound once here, at start, rather than per turn: a `cudaSetDevice` in the middle of a run
        // waited behind the layer thread's own CUDA traffic and parked the preparer (that was the
        // hang the first asynchronous attempt showed).
        if (upload_async) { (void)cudaSetDevice(ordinal); }
        for (;;) {
            std::shared_ptr<StageTurn> turn;
            {
                std::unique_lock<std::mutex> lock(stage_mutex);
                stage_cv.wait(lock, [&] { return stage_stop || !stage_queue.empty(); });
                if (stage_queue.empty()) {
                    if (stage_stop) { return; }
                    continue;
                }
                turn = stage_queue.front();
                stage_queue.pop_front();
            }
            std::string failure;
            try {
                stage_turn(*turn);
            } catch (const std::exception& error) {
                failure = error.what();
            } catch (...) {
                failure = "unknown failure in the staging preparer";
            }
            // A turn that could not be filled must not be submitted: every block of it is failed, so
            // the submit's own wait throws with this message instead of issuing a DMA over a hole.
            if (!failure.empty()) { stage_fail_all(*turn, failure); note_async_failure(failure); }
            // Ledger 305: the slab holds this turn's bytes now (or the turn has failed and the layer
            // thread will throw before it enqueues anything), so the read-done signal goes out - the
            // DMA that was queued behind it can start. Recorded even on failure: a stream parked on an
            // event nobody records would hang instead of reporting the error.
            if (turn->async_turn && async_flags_host != nullptr) {
                // The plain host store is the whole signal: the copy stream is already polling this
                // word (see submit_upload_turn), so no CUDA call and no context bind is needed here.
                static const bool async_trace = std::getenv("NINFER_ASYNC_TRACE") != nullptr;
                std::atomic_thread_fence(std::memory_order_release);
                async_flags_host[turn->gate_index] = turn->gate_gen;
                std::atomic_thread_fence(std::memory_order_seq_cst);
                if (async_trace) {
                    std::fprintf(stderr, "[atr] flag-store idx=%zu gen=%u\n", turn->gate_index,
                                 static_cast<unsigned>(turn->gate_gen));
                    std::fflush(stderr);
                }
                ++stat_async_turns;
            }
            {
                std::lock_guard<std::mutex> guard(turn->mutex);
                turn->failure = std::move(failure);
                turn->done    = true;
            }
            turn->done_cv.notify_all();
        }
    }

    void stage_fail_all(StageTurn& turn, const std::string& failure) {
        for (const auto& block : turn.copy_blocks) { block->fail(failure); }
        for (const auto& block : turn.read_blocks) { block->fail(failure); }
    }

    // The bytes half. Both branches write into this turn's own slab, whose previous DMA the step
    // thread already waited on (slab reuse is decided there, where the events live).
    void stage_turn(StageTurn& turn) {
        if (!turn.copies.empty()) {
            const auto copy_begin = std::chrono::steady_clock::now();
            CopyPool::instance().run(turn.copies);
            std::size_t moved = 0;
            for (const auto& job : turn.copies) { moved += job.bytes; }
            const auto seconds =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - copy_begin)
                    .count();
            // The pool's barrier is the attestation for every job it was handed: it returns only
            // after the last byte of the last job is in the slab. Each job's block is completed here
            // - per block, not per turn.
            for (const auto& block : turn.copy_blocks) { block->complete(); }
            stat_stage_copy_bytes += moved;
            stat_stage_copy_seconds += seconds;
        }
        if (!turn.reads.empty()) { stage_reads(turn); }
        ++stat_stage_turns;
    }

    // Ledger 119: the SSD half. A key the RAM tier cannot answer for (the forced-small-window arm;
    // with the shipped 6582 MiB window this is empty) is read STRAIGHT INTO THE SLAB the DMA will
    // leave from - never SSD -> VRAM - and through the same deep queue item 113 built for the
    // tier fill: `fill_threads_` lanes, each with `fill_depth_` overlapped reads of its own. The
    // reader that cannot drive its own I/O answers 0 and the buffered read below keeps the bytes
    // correct; it is a slower lane, not a different destination.
    // V13-BF: the read side's write-back. The bytes the preparer just landed are offered back to the
    // RAM tier, so the next route to that expert is a hit instead of the same artifact read again.
    // Called AFTER the block is completed, so the layer thread is not held for the copy: the slab
    // region this turn wrote stays valid until the turn returns (the ring's depth bound is what makes
    // the pick wait for its region's event, and this call is inside the turn), and the preparer walks
    // turns on one thread, so no later turn can be writing here yet.
    void stage_backfill(const StageRead& read) {
        if (arena_source == nullptr) { return; }
        // The tier's own switch: a source that does not keep bytes answers false at once, so the
        // shipped arm pays one virtual call per read and nothing else.
        const_cast<ExpertArenaSource*>(arena_source)
            ->backfill_image(read.bank, read.expert, read.destination,
                             static_cast<std::uint64_t>(read.bytes));
    }
    void stage_reads(StageTurn& turn) {
        if (file_reader == nullptr) {
            throw std::runtime_error("staging preparer: no artifact reader for an SSD read");
        }
        const auto& reads  = turn.reads;
        auto&       blocks = turn.read_blocks;
        if (blocks.size() != reads.size()) {
            throw std::runtime_error("staging preparer: a read has no block");
        }
        const auto begin  = std::chrono::steady_clock::now();
        const std::size_t lanes = std::min<std::size_t>(stage_lanes_setting(), reads.size());
        std::mutex failure_mutex;
        std::string failure;
        std::atomic<std::size_t> filled_bytes{0};
        const auto lane = [&](std::size_t index) {
            const std::size_t at  = reads.size() * index / lanes;
            const std::size_t end = reads.size() * (index + 1) / lanes;
            if (at == end) { return; }
            std::vector<const ExpertFileEntry*> entries;
            std::vector<std::byte*> destinations;
            entries.reserve(end - at);
            destinations.reserve(end - at);
            for (std::size_t i = at; i < end; ++i) {
                entries.push_back(reads[i].entry);
                destinations.push_back(reads[i].destination);
            }
            std::size_t moved = 0;
            std::size_t done  = 0;
            try {
                done = file_reader->fill_entries_deep(entries.data(), destinations.data(),
                                                      entries.size(), static_cast<unsigned>(index),
                                                      kStageReadDepth);
            } catch (const std::exception& error) {
                std::lock_guard<std::mutex> guard(failure_mutex);
                if (failure.empty()) { failure = error.what(); }
                return;
            }
            // The entries the queue filled are attested by its return; each has its own block.
            for (std::size_t i = 0; i < done; ++i) {
                blocks[at + i]->complete();
                stage_backfill(reads[at + i]); // V13-BF: keep what was just paid for
                moved += reads[at + i].bytes;
            }
            for (std::size_t i = done; i < entries.size(); ++i) {
                try {
                    file_reader->read_entry(*entries[i], {destinations[i], reads[at + i].bytes});
                } catch (const std::exception& error) {
                    std::lock_guard<std::mutex> guard(failure_mutex);
                    if (failure.empty()) { failure = error.what(); }
                    return;
                }
                blocks[at + i]->complete();
                stage_backfill(reads[at + i]); // V13-BF
                moved += reads[at + i].bytes;
            }
            filled_bytes.fetch_add(moved);
        };
        if (lanes <= 1 || reads.size() < 2) {
            lane(0);
        } else {
            std::vector<std::thread> pool;
            pool.reserve(lanes);
            for (std::size_t i = 0; i < lanes; ++i) { pool.emplace_back(lane, i); }
            for (auto& thread : pool) { thread.join(); }
        }
        const auto seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
        stat_stage_ssd_bytes += filled_bytes.load();
        stat_stage_ssd_seconds += seconds;
        // The read leg's own counter, so `[fill] rate=` covers every byte the RAM tier could not
        // answer for, whether the tier fill or this preparer paid for it.
        ninfer::core::expert_stage_stats().read_bytes += filled_bytes.load();
        ninfer::core::expert_stage_stats().read_seconds += seconds;
        if (!failure.empty()) { throw std::runtime_error(failure); }
    }

    bool stage_head_done() {
        if (stage_inflight.empty()) { return false; }
        auto& head = stage_inflight.front();
        std::lock_guard<std::mutex> guard(head->mutex);
        return head->done;
    }

    // Ledger 119: the ordering rule. The step thread waits for exactly the blocks its own copy list
    // reads - nothing else, no layer, no step, no stream. Each block carries the promise its filler
    // completed; a block that failed throws here, so the DMA is never issued over a hole.
    void stage_wait_blocks(const StageTurn& turn) {
        const auto begin = std::chrono::steady_clock::now();
        for (const auto& block : turn.copy_blocks) { block->wait(); }
        for (const auto& block : turn.read_blocks) { block->wait(); }
        stat_stage_wait_seconds +=
            std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
    }

    void stage_submit(std::shared_ptr<StageTurn> turn) {
        {
            std::lock_guard<std::mutex> guard(stage_mutex);
            stage_queue.push_back(std::move(turn));
        }
        stage_cv.notify_one();
    }
};

// Ledger 291 gate 1: the two numbers that decide whether a rolling two-layer ring can be fed by bulk
// copies. Observation only, `NINFER_RING2_PROBE=1`.
//
// (a) How many artifact runs one (layer, bank)'s 512 expert images form. Every expert image is three
//     plane slices (codes/high/scales) at fixed offsets; a bank-wide object keeps them at a constant
//     stride, so consecutive experts continue each other and one plane is a single run.
// (b) What one whole-layer batch costs pageable -> VRAM: the driver's own bounce path, and the staged
//     path this cache already uses (a memcpy into the turn's slab, then the copy engine).
static void ring_probe(std::span<const ExpertFileBank> files, const ExpertCacheRequirements& req) {
    const char* env = std::getenv("NINFER_RING2_PROBE");
    if (env == nullptr || *env == '\0') { return; }
    std::uint64_t all_runs = 0, all_chunks = 0, all_bytes = 0, all_experts = 0;
    std::uint64_t layer_runs = 0, layer_bytes = 0;
    for (std::size_t bank = 0; bank < files.size(); ++bank) {
        std::uint64_t runs = 0, chunks = 0, bytes = 0;
        std::uint32_t prev_object = ~std::uint32_t{0};
        std::uint64_t prev_end = 0;
        for (const auto& entry : files[bank].experts) {
            for (const auto& chunk : entry.chunks) {
                ++chunks;
                bytes += chunk.bytes;
                if (chunk.file_index != prev_object || chunk.file_offset != prev_end) { ++runs; }
                prev_object = chunk.file_index;
                prev_end     = chunk.file_offset + chunk.bytes;
            }
        }
        all_runs += runs;
        all_chunks += chunks;
        all_bytes += bytes;
        all_experts += files[bank].experts.size();
        if (bank < 3) {
            layer_runs += runs;
            layer_bytes += bytes;
            std::fprintf(stderr,
                         "[ring-probe] bank %zu: experts=%zu chunks=%llu runs=%llu bytes=%llu "
                         "avg_run=%.1f KiB entry=%llu B\n",
                         bank, files[bank].experts.size(),
                         static_cast<unsigned long long>(chunks),
                         static_cast<unsigned long long>(runs),
                         static_cast<unsigned long long>(bytes),
                         runs == 0 ? 0.0 : double(bytes) / double(runs) / 1024.0,
                         static_cast<unsigned long long>(
                             files[bank].experts.empty() ? 0 : files[bank].experts.front().image_bytes));
        }
    }
    std::fprintf(stderr,
                 "[ring-probe] all banks: experts=%llu chunks=%llu runs=%llu bytes=%llu "
                 "(%.2f GiB) | one layer (3 banks): runs=%llu bytes=%llu (%.0f MiB)\n",
                 static_cast<unsigned long long>(all_experts),
                 static_cast<unsigned long long>(all_chunks),
                 static_cast<unsigned long long>(all_runs),
                 static_cast<unsigned long long>(all_bytes),
                 double(all_bytes) / 1073741824.0, static_cast<unsigned long long>(layer_runs),
                 static_cast<unsigned long long>(layer_bytes),
                 double(layer_bytes) / 1048576.0);
    std::fprintf(stderr,
                 "[ring-probe] requirements: entries=%zu max_entry=%zu offsets=%zu slots=%zu\n",
                 req.entry_count, req.max_entry_bytes, req.offset_bytes, req.banks.size());
    std::fprintf(stderr, "[ring-probe] entry_bytes(first bank)=%llu\n",
                 static_cast<unsigned long long>(
                     (files.empty() || files[0].experts.empty())
                         ? 0
                         : files[0].experts.front().image_bytes));
    std::fflush(stderr);

    // (b) one whole-layer batch, pageable -> VRAM.
    const std::size_t batch = std::size_t(layer_bytes != 0 ? layer_bytes : (834ull << 20));
    void* host_pageable    = std::malloc(batch);
    void* host_staged      = nullptr;
    void* device_buf       = nullptr;
    cudaStream_t stream    = nullptr;
    if (host_pageable == nullptr ||
        cudaHostAlloc(&host_staged, batch, cudaHostAllocDefault) != cudaSuccess ||
        cudaMalloc(&device_buf, batch) != cudaSuccess ||
        cudaStreamCreate(&stream) != cudaSuccess) {
        std::fprintf(stderr, "[ring-probe] copy test skipped (allocation failed at %zu MiB)\n",
                     batch >> 20);
        if (host_pageable != nullptr) { std::free(host_pageable); }
        if (host_staged != nullptr) { cudaFreeHost(host_staged); }
        if (device_buf != nullptr) { cudaFree(device_buf); }
        if (stream != nullptr) { cudaStreamDestroy(stream); }
        return;
    }
    std::memset(host_pageable, 1, batch);
    const auto timed = [&](const char* what, auto&& fn) {
        const auto begin = std::chrono::steady_clock::now();
        fn();
        const double ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - begin)
                              .count();
        std::fprintf(stderr, "[ring-probe] %s: %.1f MiB in %.2f ms = %.1f GB/s\n", what,
                     double(batch) / 1048576.0, ms, double(batch) / (ms * 1.0e6));
        std::fflush(stderr);
        return ms;
    };
    timed("pageable -> vram (driver bounce)", [&] {
        (void)cudaMemcpyAsync(device_buf, host_pageable, batch, cudaMemcpyHostToDevice, stream);
        (void)cudaStreamSynchronize(stream);
    });
    const double stage_ms = timed("pageable -> staged slab (memcpy)", [&] {
        std::memcpy(host_staged, host_pageable, batch);
    });
    const double dma_ms = timed("staged slab -> vram (copy engine)", [&] {
        (void)cudaMemcpyAsync(device_buf, host_staged, batch, cudaMemcpyHostToDevice, stream);
        (void)cudaStreamSynchronize(stream);
    });
    std::fprintf(stderr,
                 "[ring-probe] staged total: %.2f ms = %.1f GB/s (stage %.2f + dma %.2f)\n",
                 stage_ms + dma_ms, double(batch) / ((stage_ms + dma_ms) * 1.0e6), stage_ms,
                 dma_ms);
    std::fflush(stderr);

    // (c) the pipelined form at the complement's own volume (341 of 512 experts a bank = 608.4 MiB a
    // layer), through 3 pinned slabs, with the stage depth swept: this is the number the ring's
    // wall clock is built on (594-608 MiB a layer, needs >= 22 GB/s end to end).
    {
        constexpr int kParts = 8;
        constexpr int kSlabs = 3;
        const std::size_t seed = 341ull * 1870848ull;  // 341 experts x (474368 + 474368 + 922112)
        const std::size_t cbatch = seed < batch ? seed : batch;
        const std::size_t part   = cbatch / kParts;
        void* cpage = std::malloc(cbatch);
        std::array<void*, kSlabs> slabs{};
        std::array<cudaEvent_t, kSlabs> done{};
        bool ok = cpage != nullptr;
        for (int s = 0; s < kSlabs && ok; ++s) {
            ok = cudaHostAlloc(&slabs[s], part, cudaHostAllocDefault) == cudaSuccess &&
                 cudaEventCreateWithFlags(&done[s], cudaEventDisableTiming) == cudaSuccess;
        }
        if (ok) {
            std::memset(cpage, 1, cbatch);
            for (const int lanes : {8, 16, 24}) {
                const auto begin = std::chrono::steady_clock::now();
                for (int k = 0; k < kParts; ++k) {
                    if (k >= kSlabs) { (void)cudaEventSynchronize(done[k % kSlabs]); }
                    const std::size_t lane = part / std::size_t(lanes);
                    std::array<std::thread, 24> workers;
                    for (int w = 0; w < lanes; ++w) {
                        const std::size_t at = std::size_t(k) * part + std::size_t(w) * lane;
                        const std::size_t n =
                            (w == lanes - 1) ? part - std::size_t(lanes - 1) * lane : lane;
                        workers[w] = std::thread([&, at, n] {
                            std::memcpy(static_cast<std::byte*>(slabs[k % kSlabs]) +
                                            (at - std::size_t(k) * part),
                                        static_cast<const std::byte*>(cpage) + at, n);
                        });
                    }
                    for (int w = 0; w < lanes; ++w) { workers[w].join(); }
                    (void)cudaMemcpyAsync(static_cast<std::byte*>(device_buf) +
                                              std::size_t(k) * part,
                                          slabs[k % kSlabs], part, cudaMemcpyHostToDevice, stream);
                    (void)cudaEventRecord(done[k % kSlabs], stream);
                }
                (void)cudaStreamSynchronize(stream);
                const double ms = std::chrono::duration<double, std::milli>(
                                      std::chrono::steady_clock::now() - begin)
                                      .count();
                std::fprintf(stderr,
                             "[ring-probe] complement pipelined (%d parts x %d slabs, %d stage "
                             "threads): %.1f MiB in %.2f ms = %.1f GB/s -> %.1f ms a layer, "
                             "%.2f s over 48\n",
                             kParts, kSlabs, lanes, double(cbatch) / 1048576.0, ms,
                             double(cbatch) / (ms * 1.0e6), ms, ms * 48.0 / 1000.0);
                std::fflush(stderr);
            }
        }
        for (int s = 0; s < kSlabs; ++s) {
            if (slabs[s] != nullptr) { cudaFreeHost(slabs[s]); }
            if (done[s] != nullptr) { cudaEventDestroy(done[s]); }
        }
        if (cpage != nullptr) { std::free(cpage); }
    }

    // (d) the same pipeline at the whole-layer volume, kept for the record.
    {
        constexpr int kParts = 8;
        constexpr int kSlabs = 3;
        const std::size_t part = batch / kParts;
        std::array<void*, kSlabs> slabs{};
        std::array<cudaEvent_t, kSlabs> done{};
        bool ok = true;
        for (int s = 0; s < kSlabs && ok; ++s) {
            ok = cudaHostAlloc(&slabs[s], part, cudaHostAllocDefault) == cudaSuccess &&
                 cudaEventCreateWithFlags(&done[s], cudaEventDisableTiming) == cudaSuccess;
        }
        if (ok) {
            const auto begin = std::chrono::steady_clock::now();
            for (int k = 0; k < kParts; ++k) {
                if (k >= kSlabs) { (void)cudaEventSynchronize(done[k % kSlabs]); }
                // The engine's CopyPool stages with several threads (measured 29 GB/s); one thread
                // tops out at 19. Both forms are measured because the pair decides the wall clock.
                const std::size_t lane = part / 8;
                std::array<std::thread, 8> workers;
                for (int w = 0; w < 8; ++w) {
                    const std::size_t at = std::size_t(k) * part + std::size_t(w) * lane;
                    const std::size_t n  = (w == 7) ? part - 7 * lane : lane;
                    workers[w] = std::thread([&, at, n] {
                        std::memcpy(static_cast<std::byte*>(slabs[k % kSlabs]) +
                                        (at - std::size_t(k) * part),
                                    static_cast<const std::byte*>(host_pageable) + at, n);
                    });
                }
                for (auto& w : workers) { w.join(); }
                (void)cudaMemcpyAsync(static_cast<std::byte*>(device_buf) + std::size_t(k) * part,
                                      slabs[k % kSlabs], part, cudaMemcpyHostToDevice, stream);
                (void)cudaEventRecord(done[k % kSlabs], stream);
            }
            (void)cudaStreamSynchronize(stream);
            const double ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - begin)
                                  .count();
            std::fprintf(stderr,
                         "[ring-probe] pipelined (%d parts, %d slabs): %.1f MiB in %.2f ms = %.1f "
                         "GB/s -> %.1f ms a layer\n",
                         kParts, kSlabs, double(batch) / 1048576.0, ms,
                         double(batch) / (ms * 1.0e6), ms);
            std::fflush(stderr);
        } else {
            std::fprintf(stderr, "[ring-probe] pipelined test skipped (allocation failed)\n");
        }
        for (int s = 0; s < kSlabs; ++s) {
            if (slabs[s] != nullptr) { cudaFreeHost(slabs[s]); }
            if (done[s] != nullptr) { cudaEventDestroy(done[s]); }
        }
    }
    std::free(host_pageable);
    cudaFreeHost(host_staged);
    cudaFree(device_buf);
    cudaStreamDestroy(stream);
}

// V13-AC step A: the ring's storage, without the probe's pinned arena.
//
// Before this, NINFER_RING2 was only reachable through NINFER_EXPERT_PIN: the block that computes
// the geometry and does the two cudaMalloc calls lived inside expert_pin_probe, and the probe is what
// allocated the 27 GiB host arena the feed copied from. The ring's own geometry never needed that
// arena - it is a function of the artifact's chunk table (`files`) and the pool's entry widths
// (`banks[i].entry_bytes`) - so this builds it straight from them. The probe still owns the inside-
// out rate measurement; when it runs first, `ring` is non-null here and this returns immediately.
void ExpertCache::Impl::setup_ring() {
    if (!ninfer::prediction_ring2_selected()) { return; }
    if (ring != nullptr || files.empty()) { return; }
    auto& runs = ring_runs;
    runs.clear();
    for (const auto& bank : files) {
        if (bank.experts.empty()) { continue; }
        RingRun run;
        run.experts = static_cast<std::uint32_t>(bank.experts.size());
        std::uint32_t prev_object = ~std::uint32_t{0};
        std::uint64_t prev_end    = 0;
        for (const auto& entry : bank.experts) {
            for (const auto& chunk : entry.chunks) {
                if (run.bytes == 0) {
                    run.file_index  = chunk.file_index;
                    run.file_offset = chunk.file_offset;
                } else if (chunk.file_index != prev_object || chunk.file_offset != prev_end) {
                    run.contiguous = false;
                }
                prev_object = chunk.file_index;
                prev_end    = chunk.file_offset + chunk.bytes;
                run.bytes += chunk.bytes;
            }
        }
        if (!run.contiguous || run.bytes == 0) { continue; }
        run.stride = run.bytes / run.experts;
        runs.push_back(run);
    }
    if (runs.size() < 3 || runs.size() % 3 != 0) {
        std::fprintf(stderr, "[ring2] no geometry: %zu contiguous runs for %zu banks - ring off\n",
                     runs.size(), files.size());
        std::fflush(stderr);
        return;
    }
    ring_banks = 3;
    auto& entry_of = ring_entry_of;
    entry_of[0] = entry_of[1] = entry_of[2] = 0;
    for (std::size_t i = 0; i < runs.size(); ++i) {
        const std::uint64_t e = i < banks.size() ? banks[i].entry_bytes : runs[i].stride;
        if (e > entry_of[i % 3]) { entry_of[i % 3] = e; }
    }
    // Ledger 301: the ring starts where the pool stops, and the pool's seats differ per bank, so the
    // geometry is read from the pool rather than from the 171-expert constant. One half is as wide as
    // the widest layer's complement; the buffer is two halves (layer & 1).
    build_ring_first();
    ring_layer_bytes = ring_layer_bytes_of();
    const std::uint64_t ring_bytes = 2 * ring_layer_bytes;
    if (cudaMalloc(&ring, static_cast<std::size_t>(ring_bytes)) != cudaSuccess) {
        (void)cudaGetLastError();
        ring = nullptr;
        std::fprintf(stderr, "[ring2] vram ring allocation refused (%.1f MiB) - ring off\n",
                     double(ring_bytes) / 1048576.0);
        std::fflush(stderr);
        return;
    }
    constexpr std::size_t kRingTableWidth = std::size_t(kRingResident + kRingCompl);
    const std::size_t table_bytes = banks.size() * kRingTableWidth * sizeof(std::uint64_t);
    if (cudaMalloc(&ring_offset_table, table_bytes) != cudaSuccess) {
        (void)cudaGetLastError();
        ring_offset_table = nullptr;
        (void)cudaFree(ring);
        ring = nullptr;
        std::fprintf(stderr, "[ring2] ring offset table refused (%.1f MiB) - ring off\n",
                     double(table_bytes) / 1048576.0);
        std::fflush(stderr);
        return;
    }
    ring_offset_mirror.assign(banks.size() * kRingTableWidth, kExpertRingAbsent);
    // First touch is a one-time cost; pay it here so the first layer's feed is steady state.
    (void)cudaMemset(ring, 0, static_cast<std::size_t>(ring_bytes));
    (void)cudaDeviceSynchronize();
    // Ledger 301: make the start row visible - it is the number that decides whether the tier can
    // answer the feed, and a single differing bank is otherwise invisible until the artifact count
    // is non-zero.
    std::uint32_t seats_lo = ~std::uint32_t{0}, seats_hi = 0, seats_odd = 0;
    std::uint32_t rows_hi = 0;
    {
        const std::uint32_t layers = static_cast<std::uint32_t>(runs.size() / ring_banks);
        for (std::size_t b = 0; b < banks.size(); ++b) {
            seats_lo = std::min(seats_lo, ring_first_[b]);
            seats_hi = std::max(seats_hi, ring_first_[b]);
            if (ring_first_[b] != kRingResident) { ++seats_odd; }
        }
        for (std::uint32_t layer = 0; layer < layers; ++layer) {
            std::uint32_t rows = 0;
            for (std::uint32_t bank = 0; bank < ring_banks; ++bank) {
                rows += ring_rows(layer, bank);
            }
            rows_hi = std::max(rows_hi, rows);
        }
        std::fprintf(stderr,
                     "[ring2] ring start row: pool seats %u..%u a bank (%u of %zu banks differ from "
                     "%u), up to %u rows a layer\n",
                     seats_lo, seats_hi, seats_odd, banks.size(), kRingResident, rows_hi);
        std::fflush(stderr);
        if (std::getenv("NINFER_RING2_DUMP") != nullptr) {
            for (std::size_t b = 0; b < banks.size(); ++b) {
                std::fprintf(stderr, "[ring2] seats bank=%zu first=%u count=%u stride=%llu\n", b,
                             ring_first_[b], banks[b].count,
                             static_cast<unsigned long long>(
                                 b < bank_stride.size() ? bank_stride[b] : 0));
            }
            std::fflush(stderr);
        }
    }
    std::fprintf(stderr,
                 "[ring2] vram ring %.1f MiB (up to %u entries x 2 halves), offset tables %zu banks x "
                 "512 entries (%.1f MiB), geometry from the artifact (no PIN probe)\n",
                 double(ring_bytes) / 1048576.0, rows_hi, banks.size(),
                 double(table_bytes) / 1048576.0);
    std::fflush(stderr);
}

// Ledger 294 (NINFER_EXPERT_PIN=1): the foundation for a resident, pinned-prefix arena, measured and
// then released. Observation only - nothing below changes what the layer path does.
//
// Strata's shape (src/core/pinned.cu): the whole set is committed as ordinary system RAM
// (VirtualAlloc MEM_RESERVE|MEM_COMMIT), then cudaHostRegister(Portable|Mapped) is attempted on the
// WHOLE block first and, when that is refused, on the layer boundaries one slice at a time - only
// what neither form takes stays pageable. The point of the measurement here is how far that prefix
// gets on this box and what the DMA leg gains when it does.
void ExpertCache::Impl::expert_pin_probe(const ExpertBlobReader* reader,
                                        const ExpertCacheRequirements& req) {
    const char* env = std::getenv("NINFER_EXPERT_PIN");
    if (env == nullptr || *env == '\0') { return; }
    std::fprintf(stderr, "[expert-pin] probing (NINFER_EXPERT_PIN)\n");
    std::fflush(stderr);
    if (reader == nullptr) {
        std::fprintf(stderr, "[expert-pin] no artifact reader on this path; nothing assembled\n");
        std::fflush(stderr);
        return;
    }
    // One run a (layer, bank), exactly as measured: expert images are contiguous and their file
    // stride is what the first chunk's own bytes say. The runs now live on Impl (ring_runs) so the
    // ring's accessors address the same geometry the fill below produces; clear them per probe.
    auto& runs = ring_runs;
    runs.clear();
    std::uint64_t total = 0, experts_total = 0;
    for (const auto& bank : files) {
        if (bank.experts.empty()) { continue; }
        RingRun run;
        run.experts = static_cast<std::uint32_t>(bank.experts.size());
        std::uint32_t prev_object = ~std::uint32_t{0};
        std::uint64_t prev_end = 0;
        for (const auto& entry : bank.experts) {
            for (const auto& chunk : entry.chunks) {
                if (run.bytes == 0) {
                    run.file_index  = chunk.file_index;
                    run.file_offset = chunk.file_offset;
                } else if (chunk.file_index != prev_object || chunk.file_offset != prev_end) {
                    run.contiguous = false;
                }
                prev_object = chunk.file_index;
                prev_end    = chunk.file_offset + chunk.bytes;
                run.bytes += chunk.bytes;
            }
        }
        if (!run.contiguous || run.bytes == 0) { continue; }
        run.stride = run.bytes / run.experts;
        runs.push_back(run);
        total += run.bytes;
        experts_total += run.experts;
    }
    // Budget: a PREFIX, not the whole set (Strata's shape: about two thirds pinned, the rest served
    // pageable through the staging ring). NINFER_EXPERT_ARENA_GIB overrides it; the ask is capped at
    // half of physical memory so the probe can never drive the machine into the page file.
    std::uint64_t avail = 0, phys = 0;
#if defined(_WIN32)
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof(status);
    if (GlobalMemoryStatusEx(&status) != 0) {
        avail = status.ullAvailPhys;
        phys  = status.ullTotalPhys;
    }
#endif
    // Ledger 296: K, the number of layers to pin, is computed rather than written down. feed(K) =
    // K*P_pin + (N-K)*P_page must fit under the kernel total with 5% margin, where P_pin / P_page are
    // this machine's per-layer complement costs at the two measured rates (25.5 ms at 23.9 GB/s and
    // 33.8 ms at 18.0 GB/s). Both are re-calibrated here with one 2-D copy each, and the constants are
    // used (and said so) if a calibration cannot be taken.
    const double layer_mib = 912.4;  // whole layer: 512 x (474,368 + 474,368 + 922,112)
    double p_pin  = 25.5;            // ms a layer's complement at 23.9 GB/s (pinned source)
    double p_page = 33.8;            // ms a layer's complement at 18.0 GB/s (staged source)
    const double kernel_ms = [] {
        if (const char* v = std::getenv("NINFER_RING2_KERNEL_MS")) {
            const double parsed = std::atof(v);
            if (parsed > 1.0) { return parsed; }
        }
        return 1290.0;
    }();
    const int layers_total = 48;
    int want_layers = 0;
    if (const char* v = std::getenv("NINFER_RING2_PIN_LAYERS")) {
        const long parsed = std::strtol(v, nullptr, 10);
        if (parsed >= 0) { want_layers = static_cast<int>(parsed); }
    } else {
        const double need = (layers_total * p_page - kernel_ms * 0.95) / (p_page - p_pin);
        want_layers = static_cast<int>(std::ceil(need));
        if (want_layers < 0) { want_layers = 0; }
        if (want_layers > layers_total) { want_layers = layers_total; }
    }
    // Two budgets, deliberately separate. The premise of the design is that the WHOLE expert set is
    // in ordinary (non-locked) RAM - fill is a memory copy and the disk is touched only on a miss.
    // What is capped is not the fill but the PIN: the prefix registered for direct DMA.
    //
    // This probe used to cap the FILL at the same 27 GiB, which left the last layers only on the
    // artifact; every run then re-read them from disk at ~6 GB/s and the pageable leg looked like a
    // disk floor. It is not one: with the set resident those layers feed out of RAM.
    std::uint64_t pin_gib = 27;
    if (const char* gib = std::getenv("NINFER_EXPERT_ARENA_GIB")) {
        const long parsed = std::strtol(gib, nullptr, 10);
        if (parsed > 0) { pin_gib = static_cast<std::uint64_t>(parsed); }
    }
    std::fprintf(stderr,
                 "[ring2] K=%d layers pinned (%.1f GiB) : feed=%.3f s vs kernel=%.3f s | P_pin=%.1f ms "
                 "P_page=%.1f ms (constants; the measured pair follows from the feed below)\n",
                 want_layers, double(want_layers) * layer_mib / 1024.0,
                 (want_layers * p_pin + (layers_total - want_layers) * p_page) / 1000.0,
                 kernel_ms / 1000.0, p_pin, p_page);
    if (want_layers > 40) {
        std::fprintf(stderr,
                     "[ring2] covering the kernel on the constants needs K=%d layers (%.1f GiB); the "
                     "pin budget is %llu GiB - everything past it is still in RAM and feeds through "
                     "the driver's bounce copy\n",
                     want_layers, double(want_layers) * layer_mib / 1024.0,
                     static_cast<unsigned long long>(pin_gib));
    }
    std::fflush(stderr);
    // Fill: the whole set (the design's resident tier). Pin: the env's GiB, never more than filled.
    std::uint64_t fill_budget = total;
    const std::uint64_t headroom = 6ull << 30;
    if (avail > headroom && fill_budget > avail - headroom) { fill_budget = avail - headroom; }
    const std::uint64_t pin_budget = pin_gib << 30;
    std::fprintf(stderr,
                 "[expert-pin] fill=%llu MiB of a %llu MiB set | pin=%llu GiB (env "
                 "NINFER_EXPERT_ARENA_GIB), phys=%llu MiB, avail=%llu MiB\n",
                 static_cast<unsigned long long>(fill_budget >> 20),
                 static_cast<unsigned long long>(total >> 20),
                 static_cast<unsigned long long>(pin_gib),
                 static_cast<unsigned long long>(phys >> 20),
                 static_cast<unsigned long long>(avail >> 20));
    std::fflush(stderr);
    void* base = nullptr;
    bool host_alloc = false;
    // cudaHostAlloc rather than VirtualAlloc + cudaHostRegister: on Windows these allocations are
    // backed by large pages, and that is the difference the 26 GiB walk was showing. A register over
    // 4 KiB pages makes the copy engine miss the IOMMU TLB on every burst, which looks exactly like
    // "bandwidth is fine but 12-18% below the measured ceiling". Falls back to the old pair only if
    // the driver refuses the allocation itself.
    while (fill_budget >= (1ull << 30)) {
        if (cudaHostAlloc(&base, static_cast<std::size_t>(fill_budget), cudaHostAllocDefault) ==
            cudaSuccess) {
            host_alloc = true;
            break;
        }
        (void)cudaGetLastError();
        std::fprintf(stderr, "[expert-pin] cudaHostAlloc(%llu MiB) refused, halving\n",
                     static_cast<unsigned long long>(fill_budget >> 20));
        std::fflush(stderr);
        fill_budget /= 2;
    }
    if (base == nullptr) {
        std::fprintf(stderr, "[expert-pin] cudaHostAlloc gave nothing; falling back to "
                             "VirtualAlloc + register\n");
        std::fflush(stderr);
        fill_budget = total;
        if (avail > headroom && fill_budget > avail - headroom) { fill_budget = avail - headroom; }
        while (fill_budget >= (1ull << 30)) {
            base = VirtualAlloc(nullptr, static_cast<SIZE_T>(fill_budget),
                                MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
            if (base != nullptr) { break; }
            std::fprintf(stderr, "[expert-pin] VirtualAlloc(%llu MiB) refused (%lu), halving\n",
                         static_cast<unsigned long long>(fill_budget >> 20), GetLastError());
            std::fflush(stderr);
            fill_budget /= 2;
        }
    }
    if (base == nullptr) {
        std::fprintf(stderr, "[expert-pin] no arena: avail_phys=%llu MiB, last error=%lu\n",
                     static_cast<unsigned long long>(avail >> 20), GetLastError());
        std::fflush(stderr);
        return;
    }
    std::fprintf(stderr,
                 "[expert-pin] arena committed: %llu MiB (%s; avail_phys=%llu MiB, set=%llu MiB)\n",
                 static_cast<unsigned long long>(fill_budget >> 20),
                 host_alloc ? "cudaHostAlloc, large pages" : "VirtualAlloc + register",
                 static_cast<unsigned long long>(avail >> 20),
                 static_cast<unsigned long long>(total >> 20));
    std::fflush(stderr);
    // Fill: one read_range a run, tight stride (the artifact's own), while it fits.
    std::uint64_t cursor = 0, filled = 0, experts_filled = 0;
    std::size_t filled_runs = 0;
    // Whole layers only: a layer is three runs (gate, up, down) and the ring indexes them in that
    // order, so a partial layer would put a bank at the wrong place in the next layer's triple.
    for (std::size_t i = 0; i + 2 < runs.size(); i += 3) {
        const std::uint64_t layer_bytes = runs[i].bytes + runs[i + 1].bytes + runs[i + 2].bytes;
        if (cursor + layer_bytes > fill_budget) { break; }
        bool ok_layer = true;
        for (std::size_t j = i; j < i + 3; ++j) {
            auto& run        = runs[j];
            run.arena_offset = cursor;
            auto* dst        = static_cast<std::byte*>(base) + cursor;
            if (!reader->read_range(
                    run.file_index, run.file_offset,
                    std::span<std::byte>(dst, static_cast<std::size_t>(run.bytes)))) {
                std::fprintf(stderr, "[expert-pin] read_range refused at run offset %llu\n",
                             static_cast<unsigned long long>(run.file_offset));
                std::fflush(stderr);
                ok_layer = false;
                break;
            }
            cursor += run.bytes;
            filled += run.bytes;
            experts_filled += run.experts;
            ++filled_runs;
        }
        if (!ok_layer) { break; }
    }
    std::fprintf(stderr,
                 "[expert-pin] prefix assembled %llu MiB, %llu experts, %zu/%zu runs = %zu layers "
                 "of %zu (the rest stays artifact+staging, pageable)\n",
                 static_cast<unsigned long long>(filled >> 20),
                 static_cast<unsigned long long>(experts_filled), filled_runs, runs.size(),
                 filled_runs / 3, runs.size() / 3);
    std::fflush(stderr);
    // Pin: the largest WHOLE-LAYER prefix that fits the pin budget, in one cudaHostRegister. If the
    // driver refuses the block, the per-run ladder takes over and stops at the same budget. What
    // neither form takes is still in RAM (that is the fill above) - it simply pays the bounce copy
    // on the host -> device leg, or stages through the pinned slab.
    std::vector<std::uint64_t> pinned_off;
    std::uint64_t pinned_bytes = 0;
    std::uint64_t pin_target_bytes = 0;
    // Ring geometry, not a probe local: the ring indexes layers and needs the same boundary.
    std::size_t& pinned_runs = ring_pinned_runs;
    pinned_runs = 0;
    bool whole = false;
    {
        std::uint64_t pin_target = std::min<std::uint64_t>(pin_budget, filled);
        std::uint64_t acc = 0;
        for (std::size_t i = 0; i + 2 < filled_runs; i += 3) {
            const std::uint64_t layer_bytes = runs[i].bytes + runs[i + 1].bytes + runs[i + 2].bytes;
            if (acc + layer_bytes > pin_target) { break; }
            acc += layer_bytes;
            pinned_runs += 3;
        }
        pin_target = acc;
        pin_target_bytes = acc;
        if (host_alloc) {
            // cudaHostAlloc memory is pinned by construction, so there is nothing to register and no
            // pageable tier in this run: every layer takes the direct DMA path. The pin budget only
            // decides where the measured prefix ends, which is reported below.
            whole        = true;
            pinned_bytes = filled;
            pinned_runs  = filled_runs - (filled_runs % 3);
            pin_target_bytes = pinned_bytes;
        } else if (pin_target != 0) {
            const cudaError_t status = cudaHostRegister(
                base, static_cast<std::size_t>(pin_target),
                cudaHostRegisterPortable | cudaHostRegisterMapped);
            if (status == cudaSuccess) {
                whole        = true;
                pinned_bytes = pin_target;
            } else {
                std::fprintf(stderr, "[expert-pin] whole-block register of %llu MiB refused: %s\n",
                             static_cast<unsigned long long>(pin_target >> 20),
                             cudaGetErrorString(status));
                std::fflush(stderr);
                (void)cudaGetLastError();
                pinned_runs = 0;
                for (std::size_t i = 0; i < filled_runs; ++i) {
                    const auto& run = runs[i];
                    if (pinned_bytes + run.bytes > pin_target) { break; }
                    const cudaError_t slice = cudaHostRegister(
                        static_cast<std::byte*>(base) + run.arena_offset,
                        static_cast<std::size_t>(run.bytes),
                        cudaHostRegisterPortable | cudaHostRegisterMapped);
                    if (slice == cudaSuccess) {
                        pinned_off.push_back(run.arena_offset);
                        pinned_bytes += run.bytes;
                        ++pinned_runs;
                    } else {
                        static int said = 0;
                        if (said++ < 3) {
                            std::fprintf(stderr,
                                         "[expert-pin] slice register refused at %llu MiB: %s\n",
                                         static_cast<unsigned long long>(run.arena_offset >> 20),
                                         cudaGetErrorString(slice));
                            std::fflush(stderr);
                        }
                        (void)cudaGetLastError();
                        break;  // the budget is exhausted; everything after it stays pageable
                    }
                }
                // A pinned prefix is only useful as whole layers: the ring indexes gate/up/down as
                // one triple, so a partial layer cannot be addressed either way.
                pinned_runs -= pinned_runs % 3;
            }
        }
    }
    std::fprintf(stderr,
                 "[expert-pin] arena=%.1fGiB experts=%llu pinned=%.2fGiB (%.1f%%) whole=%s "
                 "slices=%zu pageable=%.2fGiB layers_pinned=%zu\n",
                 double(filled) / 1073741824.0, static_cast<unsigned long long>(experts_filled),
                 double(pinned_bytes) / 1073741824.0,
                 filled == 0 ? 0.0 : 100.0 * double(pinned_bytes) / double(filled),
                 whole ? "yes" : "no", pinned_off.size(),
                 double(filled - pinned_bytes) / 1073741824.0, pinned_runs / 3);
    std::fflush(stderr);
    // DMA: three pinned runs and one pageable run, 512 rows x artifact stride, destination pitch the
    // pool entry stride (the ring's own copy shape).
    void* device = nullptr;
    cudaStream_t stream = nullptr;
    const std::size_t rows_bytes = runs.empty() ? 0 : runs.front().bytes;
    const std::size_t entry = 474368;
    void* entry_buf = nullptr;
    if (filled != 0 && runs.size() > 1 && cudaMalloc(&entry_buf, entry * 512) == cudaSuccess &&
        cudaStreamCreate(&stream) == cudaSuccess) {
        (void)device;
        const auto dma = [&](std::uint64_t at, std::size_t bytes, std::size_t stride,
                             const char* what) {
            const std::size_t pitch = stride > entry ? stride : entry;
            const auto run = [&](bool one_d) {
                const auto begin = std::chrono::steady_clock::now();
                const cudaError_t status =
                    one_d ? cudaMemcpyAsync(entry_buf, static_cast<const std::byte*>(base) + at,
                                            stride * 512, cudaMemcpyHostToDevice, stream)
                          : cudaMemcpy2DAsync(entry_buf, pitch,
                                              static_cast<const std::byte*>(base) + at, stride,
                                              stride, 512, cudaMemcpyHostToDevice, stream);
                if (status == cudaSuccess) { (void)cudaStreamSynchronize(stream); }
                const double ms = std::chrono::duration<double, std::milli>(
                                      std::chrono::steady_clock::now() - begin)
                                      .count();
                if (status != cudaSuccess) {
                    std::fprintf(stderr, "[expert-pin] %s (%s) failed: %s\n", what,
                                 one_d ? "1d" : "2d", cudaGetErrorString(status));
                    (void)cudaGetLastError();
                    std::fflush(stderr);
                    return 0.0;
                }
                return ms;
            };
            (void)run(false);  // warm-up: first touch of a freshly registered range is not the rate
            const double ms2d = run(false);
            const double ms1d = run(true);
            const std::size_t moved = stride * 512;
            std::fprintf(stderr,
                         "[expert-pin] %s: %zu rows x %zu B (%.1f MiB) 2d %.2f ms = %.1f GB/s | "
                         "1d %.2f ms = %.1f GB/s\n",
                         what, std::size_t(512), stride, double(moved) / 1048576.0, ms2d,
                         ms2d > 0 ? double(moved) / (ms2d * 1.0e6) : 0.0, ms1d,
                         ms1d > 0 ? double(moved) / (ms1d * 1.0e6) : 0.0);
            std::fflush(stderr);
        };
        int done = 0;
        for (const auto& run : runs) {
            if (done >= 3) { break; }
            dma(run.arena_offset, run.bytes, run.stride, "dma from pinned run");
            ++done;
        }
        // The same bytes again with the registration dropped: the pair is the number this probe
        // exists for, so both halves are taken on the same block.
        if (whole) {
            (void)cudaHostUnregister(base);
            whole = false;
        } else {
            for (const auto off : pinned_off) {
                (void)cudaHostUnregister(static_cast<std::byte*>(base) + off);
            }
            pinned_off.clear();
        }
        (void)cudaGetLastError();
        std::fprintf(stderr, "[expert-pin] registration dropped; repeating on the same bytes\n");
        std::fflush(stderr);
        done = 0;
        for (const auto& run : runs) {
            if (done >= 3) { break; }
            dma(run.arena_offset, run.bytes, run.stride, "dma from pageable run");
            ++done;
        }
        (void)rows_bytes;
        if (stream != nullptr) { cudaStreamDestroy(stream); }
        cudaFree(entry_buf);
    } else {
        std::fprintf(stderr, "[expert-pin] dma test skipped (no runs / allocation failed)\n");
        std::fflush(stderr);
    }
    // ---------------------------------------------------------------------------------------------
    // NINFER_RING2: the complement ring, fed and self-checked. 1,023 entries a layer (341 a bank x 3
    // banks), two layers rolled, every entry the pool's own image stride (the widest of its kind).
    //
    // THIS IS THE ONE RING. The pool-side region API (configure_ring / set_prefetch_experts /
    // export_prefetch_slots) is a second place to put the same bytes, and two rings in one 24 GiB card
    // is one too many, so that region stays uncarved (tier_plan.h says so now) until the MoE entry
    // takes its expert bytes from here. What is missing for that is not another ring: it is the
    // source-selection bit in the expert view the GEMM is handed - resident experts from the pool,
    // complement experts from this buffer - which is also why this buffer lives in the probe today:
    // nothing downstream can name it yet.
    //
    // The whole expert set is resident in ordinary RAM (fill), the slot allocation is one
    // cudaHostAlloc (large pages), and both tiers copy from the arena with the entry's chunk table.
    // Nothing here touches the GEMM: the point of this block is that the bytes in the ring are the
    // bytes the pool holds, proved per layer while that layer's half is still live, and what each tier
    // costs.
    if (const char* ring_env = std::getenv("NINFER_RING2");
        ring_env != nullptr && *ring_env != '\0' && std::strcmp(ring_env, "0") != 0) {
        constexpr int kResident = static_cast<int>(kRingResident);
        constexpr int kCompl    = static_cast<int>(kRingCompl);
        // The DMA probe above deliberately dropped the registration to measure the pageable side;
        // the feed needs the PINNED PREFIX back - not the whole arena, or the pageable leg would be
        // measured as pinned.
        if (!whole && pin_target_bytes != 0) {
            if (cudaHostRegister(base, static_cast<std::size_t>(pin_target_bytes),
                                 cudaHostRegisterPortable | cudaHostRegisterMapped) == cudaSuccess) {
                whole        = true;
                pinned_bytes = pin_target_bytes;
                pinned_off.clear();
            } else {
                (void)cudaGetLastError();
            }
        }
        // Ledger 301: `setup_ring` owns the ring whenever NINFER_RING2 is on, and it allocates with
        // the per-bank start rows. This probe's block still measures the old [171, 512) complement, so
        // it only runs when that geometry was never built (the comment on setup_ring says the same).
        if (filled_runs >= 3 && ring_first_.empty()) {
            // Entry strides from the pool layout, one a bank kind (gate/up share theirs). The ring's
            // geometry is on Impl, so this fills ring_entry_of / ring_layer_bytes rather than
            // holding a second, probe-local copy of the same numbers.
            ring_banks = 3;
            auto& entry_of = ring_entry_of;
            entry_of[0] = entry_of[1] = entry_of[2] = 0;
            for (std::size_t i = 0; i < runs.size(); ++i) {
                const std::uint64_t e =
                    i < req.banks.size() ? req.banks[i].entry_bytes : runs[i].stride;
                if (e > entry_of[i % 3]) { entry_of[i % 3] = e; }
            }
            ring_layer_bytes =
                std::uint64_t(kCompl) * (entry_of[0] + entry_of[1] + entry_of[2]);
            const std::uint64_t ring_bytes = 2 * ring_layer_bytes;
            // One stream a bank. The three banks are independent slices of the layer, and a single
            // stream tops out at ~20-24 GB/s on this box (the probe's own 2-D and 1-D reference both
            // read 19.9 GB/s for 231 MiB); spreading them over the link's copy engines is what gets
            // the link itself saturated.
            cudaStream_t copy = nullptr;
            const cudaError_t alloc = cudaMalloc(&ring, static_cast<std::size_t>(ring_bytes));
            if (alloc == cudaSuccess &&
                cudaStreamCreateWithFlags(&copy, cudaStreamNonBlocking) == cudaSuccess) {
                std::fprintf(stderr,
                             "[ring2] vram ring %.1f MiB (%d entries x 2 halves), copy stream "
                             "non-blocking\n",
                             double(ring_bytes) / 1048576.0, 2 * kCompl * 3);
                std::fflush(stderr);
                // Ledger 294 (this step): the offset tables the kernels read are Device-resident and
                // allocated HERE, once with the ring - one 512-entry row a bank. The publisher only
                // rewrites a host mirror and queues 4 KiB H2D; it never allocates or frees a table
                // per layer. The rows are the ring's complement experts, so 512 is the geometry's
                // own width, not a guess.
                {
                    constexpr std::size_t kRingTableWidth =
                        std::size_t(kRingResident + kRingCompl);
                    const std::size_t table_bytes =
                        banks.size() * kRingTableWidth * sizeof(std::uint64_t);
                    if (cudaMalloc(&ring_offset_table, table_bytes) != cudaSuccess) {
                        (void)cudaGetLastError();
                        ring_offset_table = nullptr;
                        (void)cudaFree(ring);
                        ring = nullptr;
                        std::fprintf(stderr,
                                     "[ring2] ring offset table allocation failed; the ring leg is "
                                     "off\n");
                        std::fflush(stderr);
                    } else {
                        ring_offset_mirror.assign(banks.size() * kRingTableWidth,
                                                  kExpertRingAbsent);
                        std::fprintf(stderr,
                                     "[ring2] ring offset tables: %zu banks x 512 entries, %.1f "
                                     "MiB Device-resident\n",
                                     banks.size(),
                                     double(table_bytes) / 1048576.0);
                        std::fflush(stderr);
                    }
                }
                if (ring == nullptr) { return; }
                // First touch is paid once, not by layer 0: the ring is 1.5 GiB of fresh device
                // memory and its first write faults every page in. Measured separately so the feed
                // below is the steady-state cost it claims to be.
                {
                    const auto touch_begin = std::chrono::steady_clock::now();
                    (void)cudaMemset(ring, 0, static_cast<std::size_t>(ring_bytes));
                    (void)cudaDeviceSynchronize();
                    std::fprintf(stderr, "[ring2] ring first touch %.1f ms (one-time)\n",
                                 std::chrono::duration<double, std::milli>(
                                     std::chrono::steady_clock::now() - touch_begin)
                                     .count());
                    std::fflush(stderr);
                }
                constexpr int kChunk = 64;
                // Four slabs: block k+1 is memcpy'd while block k is in the copy engine, and a slab
                // is reused only once its event fired. Four is more than two blocks of slack, so the
                // host side never waits on the DMA it is trying to hide behind.
                constexpr int kSlabs = 8;
                std::vector<void*> slabs(kSlabs, nullptr);
                std::vector<cudaEvent_t> done(kSlabs, nullptr);
                bool staged_ok = true;
                for (int s = 0; s < kSlabs && staged_ok; ++s) {
                    staged_ok = cudaHostAlloc(&slabs[s], std::size_t(kChunk) * 922112ull,
                                              cudaHostAllocDefault) == cudaSuccess;
                }
                // One-time cross-check: the arena bytes the feed copies are the image read_entry
                // produces (i.e. exactly what the pool holds). The per-layer check below then only
                // has to prove the ring received them.
                if (reader != nullptr && !runs.empty() && runs[0].experts > kResident) {
                    const auto& en = files[0].experts[std::size_t(kResident)];
                    std::vector<std::byte> image(std::size_t(en.image_bytes));
                    reader->read_entry_cached(en, {image.data(), image.size()});
                    const auto& r0 = runs[0];
                    const auto* a0 = static_cast<const std::byte*>(base) + r0.arena_offset;
                    bool same = true;
                    for (const auto& chunk : en.chunks) {
                        if (chunk.bytes == 0) { continue; }
                        if (chunk.image_offset + chunk.bytes > image.size()) { same = false; break; }
                        // `chunk.file_offset - run.file_offset` is already the image's position
                        // inside the run (it includes expert kResident's own rows).
                        if (std::memcmp(image.data() + chunk.image_offset,
                                        a0 + (chunk.file_offset - r0.file_offset),
                                        std::size_t(chunk.bytes)) != 0) {
                            same = false;
                            break;
                        }
                    }
                    std::fprintf(stderr,
                                 "[ring2] arena image == read_entry at layer 0 expert %d: %s\n",
                                 kResident, same ? "yes" : "NO");
                    std::fflush(stderr);
                }
                const std::size_t layers = runs.size() / 3;
                bool feed_ok = true;
                double pinned_ms = 0.0, pageable_ms = 0.0;
                std::uint64_t pinned_bytes_moved = 0, pageable_bytes_moved = 0;
                std::size_t pinned_layers = 0, pageable_layers = 0;
                // Self-check: the ring is only two layers deep, so a sample is meaningful only while
                // its half is live. It therefore runs per layer, right after that layer's copies have
                // landed, and compares the ring against read_entry - the image the pool holds (the
                // chunk table applied) - not against the artifact's packed bytes.
                std::uint64_t seed = 0x9e3779b97f4a7c15ull;
                const auto next = [&seed] {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    return seed;
                };
                // The ring pitch a bank gets, and the rest of its address, are Impl members now
                // (ring_pitch / ring_prefix / ring_offset). A bank whose expert is ONE chunk covering
                // the whole packed image is copied as ONE contiguous block, so its pitch is the
                // artifact's own stride and the transfer is a plain 1-D copy; a plane-split bank uses
                // the padded image pitch. The 2-D form caps at 20-22 GB/s: with a gap between rows the
                // driver walks the copy a row at a time, and a row is 700 KiB.
                int good = 0, bad = 0;
                std::vector<std::byte> fetched;
                // The reference is the arena the copy reads, at the chunk table's own offsets - the
                // same packed -> pooled-image map read_entry applies. One expert is cross-checked
                // against read_entry once, so "the arena holds the pool image" is a printed fact and
                // not an assumption.
                const auto check_layer = [&](std::size_t layer) {
                    for (int sample = 0; sample < 4; ++sample) {
                        const int bank = int(next() % 3);
                        const int expert = kResident + int(next() % kCompl);
                        const auto& en =
                            files[layer * 3 + std::size_t(bank)].experts[std::size_t(expert)];
                        if (en.image_bytes == 0 || en.chunks.empty()) { continue; }
                        const auto& run = runs[layer * 3 + std::size_t(bank)];
                        // The reference is the run itself; `chunk.file_offset - run.file_offset`
                        // already names this expert's position inside it (the row term is in the
                        // difference, so adding expert*stride here would count it twice).
                        const auto* src = static_cast<const std::byte*>(base) + run.arena_offset;
                        const std::uint64_t pitch =
                            ring_pitch(std::uint32_t(layer), std::uint32_t(bank));
                        const std::uint64_t at = ring_offset(
                            std::uint32_t(layer), std::uint32_t(bank), std::uint32_t(expert));
                        fetched.assign(std::size_t(pitch), std::byte{0});
                        (void)cudaMemcpy(fetched.data(), static_cast<const std::byte*>(ring) + at,
                                         fetched.size(), cudaMemcpyDeviceToHost);
                        bool same = true;
                        std::uint64_t bad_off = 0, bad_delta = 0;
                        std::uint64_t bad_chunk = 0;
                        for (const auto& chunk : en.chunks) {
                            if (chunk.bytes == 0) { continue; }
                            if (chunk.image_offset + chunk.bytes > fetched.size()) {
                                same = false;
                                break;
                            }
                            const auto* want = src + (chunk.file_offset - run.file_offset);
                            if (std::memcmp(fetched.data() + chunk.image_offset, want,
                                            std::size_t(chunk.bytes)) != 0) {
                                same    = false;
                                bad_off = chunk.image_offset;
                                bad_chunk = chunk.bytes;
                                for (std::uint64_t k = 0; k < chunk.bytes; ++k) {
                                    if (fetched[std::size_t(chunk.image_offset + k)] !=
                                        want[std::size_t(k)]) {
                                        bad_delta = k;
                                        break;
                                    }
                                }
                                break;
                            }
                        }
                        if (same) {
                            ++good;
                        } else if (bad < 8) {
                            ++bad;
                            std::fprintf(stderr,
                                         "[ring2] self-check MISMATCH layer=%zu bank=%d expert=%d "
                                         "image_off=%llu chunk_bytes=%llu delta=%llu "
                                         "image_bytes=%llu chunks=%zu entry_pitch=%llu stride=%llu "
                                         "block=%d got=",
                                         layer, bank, expert,
                                         static_cast<unsigned long long>(bad_off),
                                         static_cast<unsigned long long>(bad_chunk),
                                         static_cast<unsigned long long>(bad_delta),
                                         static_cast<unsigned long long>(en.image_bytes),
                                         en.chunks.size(),
                                         static_cast<unsigned long long>(pitch),
                                         static_cast<unsigned long long>(run.stride),
                                         (expert - kResident) / kChunk);
                            for (int k = 0; k < 8 && std::uint64_t(k) < bad_chunk; ++k) {
                                std::fprintf(stderr, "%02x", unsigned(std::uint8_t(fetched[std::size_t(bad_off) + k])));
                            }
                            std::fprintf(stderr, " want=");
                            const auto* want_row = src + (en.chunks.front().file_offset - run.file_offset);
                            for (int k = 0; k < 8 && std::uint64_t(k) < bad_chunk; ++k) {
                                std::fprintf(stderr, "%02x", unsigned(std::uint8_t(want_row[k])));
                            }
                            // Third opinion: read_entry (the pool image). Tells apart "the arena is
                            // stale at this row" from "the ring was written from somewhere else".
                            if (reader != nullptr && bad == 1) {
                                std::vector<std::byte> img(std::size_t(en.image_bytes));
                                reader->read_entry_cached(en, {img.data(), img.size()});
                                std::fprintf(stderr, " entry=");
                                for (int k = 0; k < 8; ++k) {
                                    std::fprintf(stderr, "%02x", unsigned(std::uint8_t(img[std::size_t(k)])));
                                }
                                std::fprintf(stderr, " arena_vs_entry=%s ring_vs_entry=%s",
                                             std::memcmp(want_row, img.data(),
                                                         std::size_t(std::min<std::uint64_t>(
                                                             bad_chunk, en.image_bytes))) == 0
                                                 ? "same" : "DIFF",
                                             std::memcmp(fetched.data() + bad_off, img.data(),
                                                         std::size_t(std::min<std::uint64_t>(
                                                             bad_chunk, en.image_bytes))) == 0
                                                 ? "same" : "DIFF");
                            }
                            std::fprintf(stderr, "\n");
                            std::fflush(stderr);
                        } else {
                            ++bad;
                        }
                    }
                };
                const auto loop_begin = std::chrono::steady_clock::now();
                for (std::size_t layer = 0; layer < layers && feed_ok; ++layer) {
                    const bool is_pinned = layer < pinned_runs / 3;
                    const auto begin = std::chrono::steady_clock::now();
                    std::uint64_t moved_this = 0;
                    for (int bank = 0; bank < 3; ++bank) {
                        const auto& run = runs[layer * 3 + std::size_t(bank)];
                        const auto& chunks = files[layer * 3 + std::size_t(bank)].experts[kResident].chunks;
                        for (const auto& chunk : chunks) {
                            moved_this += chunk.bytes * std::uint64_t(kCompl);
                        }
                        const bool packed = chunks.size() == 1 && chunks[0].image_offset == 0 &&
                                            chunks[0].bytes == run.stride;
                        const std::uint64_t entry = packed ? run.stride : entry_of[bank];
                        auto* dst = static_cast<std::byte*>(ring) +
                                    ring_offset(std::uint32_t(layer), std::uint32_t(bank),
                                                std::uint32_t(kResident));
                        const std::byte* block = static_cast<const std::byte*>(base) +
                                                 run.arena_offset +
                                                 std::uint64_t(kResident) * run.stride;
                        if (is_pinned && packed) {
                            // One contiguous transfer a bank (a third of the layer), so the copy
                            // engine sees 240 MiB in one go instead of 341 rows with a gap.
                            const cudaError_t st = cudaMemcpyAsync(
                                dst, block, std::size_t(kCompl) * std::size_t(run.stride),
                                cudaMemcpyHostToDevice, copy);
                            if (st != cudaSuccess) {
                                std::fprintf(stderr,
                                             "[ring2] COPY FAILED layer=%zu bank=%d packed bytes=%llu: %s\n",
                                             layer, bank,
                                             static_cast<unsigned long long>(
                                                 std::uint64_t(kCompl) * run.stride),
                                             cudaGetErrorString(st));
                                std::fflush(stderr);
                                (void)cudaGetLastError();
                                feed_ok = false;
                            }
                            continue;
                        }
                        if (is_pinned) {
                            for (const auto& chunk : chunks) {
                                // chunk.file_offset is absolute; the arena holds the run from
                                // run.file_offset, so the in-arena position is the difference, and
                                // the block starts at expert kResident - the row term the first
                                // version of this loop dropped, which shifted every pinned layer by
                                // 171 experts.
                                const std::uint64_t src_off = chunk.file_offset - run.file_offset -
                                                              std::uint64_t(kResident) * run.stride;
                                const cudaError_t st = cudaMemcpy2DAsync(
                                    dst + chunk.image_offset, entry, block + src_off, run.stride,
                                    chunk.bytes, kCompl, cudaMemcpyHostToDevice, copy);
                                if (st != cudaSuccess) {
                                    std::fprintf(stderr,
                                                 "[ring2] COPY FAILED layer=%zu bank=%d image_off=%llu "
                                                 "bytes=%llu src_stride=%llu dst_pitch=%llu: %s\n",
                                                 layer, bank,
                                                 static_cast<unsigned long long>(chunk.image_offset),
                                                 static_cast<unsigned long long>(chunk.bytes),
                                                 static_cast<unsigned long long>(run.stride),
                                                 static_cast<unsigned long long>(entry),
                                                 cudaGetErrorString(st));
                                    std::fflush(stderr);
                                    (void)cudaGetLastError();
                                    feed_ok = false;
                                    break;
                                }
                            }
                        } else {
                            // Two levels, pipelined: pageable RAM -> pinned slab -> ring. A slab is
                            // refilled only after the event of the copy that read it has fired. That
                            // guard is the whole difference from the version that corrupted the ring:
                            // without it the block was overwritten while the copy engine was still
                            // reading it, and every pageable bank came back as another block's data.
                            //
                            // With the guard the host memcpy of block k+1 overlaps the DMA of block k,
                            // so a layer costs max(memcpy, DMA) instead of their sum - which is what
                            // the pageable tier pays when it hands pageable pages straight to the copy
                            // engine and the driver serialises its bounce copy on the calling thread.
                            for (int at = 0; at < kCompl; at += kChunk) {
                                const int n = std::min(kChunk, kCompl - at);
                                const int slot = (at / kChunk) % kSlabs;
                                auto* slab = static_cast<std::byte*>(slabs[slot]);
                                if (done[slot] != nullptr) { (void)cudaEventSynchronize(done[slot]); }
                                {
                                    // One job a few experts, each aligned to the artifact stride, so
                                    // the copy pool's workers share the block instead of one thread
                                    // walking it.
                                    constexpr int kJobs = 16;
                                    const int per = (n + kJobs - 1) / kJobs;
                                    std::vector<CopyJob> jobs;
                                    jobs.reserve(static_cast<std::size_t>(kJobs));
                                    for (int j = 0; j < n; j += per) {
                                        const int m = std::min(per, n - j);
                                        jobs.push_back({slab + std::size_t(j) * run.stride,
                                                        block + std::uint64_t(at + j) * run.stride,
                                                        std::size_t(m) * std::size_t(run.stride)});
                                    }
                                    CopyPool::instance().run(jobs);
                                }
                                if (packed) {
                                    const cudaError_t st = cudaMemcpyAsync(
                                        dst + std::uint64_t(at) * entry, slab,
                                        std::size_t(n) * std::size_t(run.stride),
                                        cudaMemcpyHostToDevice, copy);
                                    if (st != cudaSuccess) {
                                        std::fprintf(stderr,
                                                     "[ring2] COPY FAILED layer=%zu bank=%d kind=pageable "
                                                     "packed bytes=%llu: %s\n",
                                                     layer, bank,
                                                     static_cast<unsigned long long>(
                                                         std::size_t(n) * std::size_t(run.stride)),
                                                     cudaGetErrorString(st));
                                        std::fflush(stderr);
                                        (void)cudaGetLastError();
                                        feed_ok = false;
                                        break;
                                    }
                                }
                                for (const auto& chunk : chunks) {
                                    if (packed) { break; }
                                    const std::uint64_t src_off = chunk.file_offset - run.file_offset -
                                                                  std::uint64_t(kResident) * run.stride;
                                    const cudaError_t st = cudaMemcpy2DAsync(
                                        dst + std::uint64_t(at) * entry + chunk.image_offset, entry,
                                        slab + src_off, run.stride, chunk.bytes, n,
                                        cudaMemcpyHostToDevice, copy);
                                    if (st != cudaSuccess) {
                                        std::fprintf(stderr,
                                                     "[ring2] COPY FAILED layer=%zu bank=%d kind=pageable "
                                                     "image_off=%llu bytes=%llu src_stride=%llu "
                                                     "dst_pitch=%llu: %s\n",
                                                     layer, bank,
                                                     static_cast<unsigned long long>(
                                                         chunk.image_offset),
                                                     static_cast<unsigned long long>(chunk.bytes),
                                                     static_cast<unsigned long long>(run.stride),
                                                     static_cast<unsigned long long>(entry),
                                                     cudaGetErrorString(st));
                                        std::fflush(stderr);
                                        (void)cudaGetLastError();
                                        feed_ok = false;
                                        break;
                                    }
                                }
                                if (!feed_ok) { break; }
                                if (done[slot] == nullptr) {
                                    (void)cudaEventCreateWithFlags(&done[slot], cudaEventDisableTiming);
                                }
                                (void)cudaEventRecord(done[slot], copy);
                            }
                        }
                    }
                    (void)cudaStreamSynchronize(copy);
                    const double ms = std::chrono::duration<double, std::milli>(
                                          std::chrono::steady_clock::now() - begin)
                                          .count();
                    const double bytes = double(moved_this);
                    if (is_pinned) {
                        pinned_ms += ms;
                        pinned_bytes_moved += moved_this;
                        ++pinned_layers;
                    } else {
                        pageable_ms += ms;
                        pageable_bytes_moved += moved_this;
                        ++pageable_layers;
                    }
                    if (layer < 4 || layer + 1 == layers) {
                        std::fprintf(stderr,
                                     "[ring2] layer %zu (%s) feed %.2f ms = %.1f GB/s\n", layer,
                                     is_pinned ? "pinned" : "pageable", ms,
                                     bytes / (ms * 1.0e6));
                        std::fflush(stderr);
                    }
                    // After the timing: the check reads the ring back and the artifact's page cache,
                    // which is not part of the feed.
                    if (feed_ok) { check_layer(layer); }
                }
                if (pinned_layers != 0) {
                    std::fprintf(stderr, "[ring2] pinned layers: %zu x %.2f ms = %.1f GB/s avg\n",
                                 pinned_layers, pinned_ms / pinned_layers,
                                 double(pinned_bytes_moved) / (pinned_ms * 1.0e6));
                }
                if (pageable_layers != 0) {
                    std::fprintf(stderr, "[ring2] pageable layers: %zu x %.2f ms = %.1f GB/s avg\n",
                                 pageable_layers, pageable_ms / pageable_layers,
                                 double(pageable_bytes_moved) / (pageable_ms * 1.0e6));
                }
                const double total_s = (pinned_ms + pageable_ms) / 1000.0;
                const double wall_s = std::chrono::duration<double>(
                                          std::chrono::steady_clock::now() - loop_begin)
                                          .count();
                std::fprintf(stderr,
                             "[ring2] loop wall %.3f s vs sum of layers %.3f s -> inter-layer gap "
                             "%.1f ms of %.1f ms per layer\n",
                             wall_s, total_s, (wall_s - total_s) * 1000.0,
                             layers == 0 ? 0.0 : (wall_s - total_s) * 1000.0 / double(layers));
                std::fprintf(stderr,
                             "[ring2] whole feed %.2f s for %zu layers, %.2f GiB moved (weighted %.1f "
                             "GB/s) vs %.2f s of kernels\n",
                             total_s, layers,
                             double(pinned_bytes_moved + pageable_bytes_moved) / 1073741824.0,
                             double(pinned_bytes_moved + pageable_bytes_moved) /
                                 ((pinned_ms + pageable_ms) * 1.0e6),
                             kernel_ms / 1000.0);
                std::fflush(stderr);
                // Diagnostic table (NINFER_RING2_DUMP=1): the artifact's planes for one expert against
                // what the ring wrote and what the pool layout expects.
                if (std::getenv("NINFER_RING2_DUMP") != nullptr) {
                    const std::size_t dl = 7, db = 0;
                    const auto& dv = files[dl * 3 + db];
                    const auto& dr = runs[dl * 3 + db];
                    std::fprintf(stderr,
                                 "[ring2] dump layer=%zu bank=%zu experts=%zu run.file_offset=%llu "
                                 "run.bytes=%llu run.stride=%llu pitch=%llu\n",
                                 dl, db, dv.experts.size(),
                                 static_cast<unsigned long long>(dr.file_offset),
                                 static_cast<unsigned long long>(dr.bytes),
                                 static_cast<unsigned long long>(dr.stride),
                                 static_cast<unsigned long long>(entry_of[db]));
                    for (const int e : {171, 306}) {
                        const auto& en = dv.experts[std::size_t(e)];
                        std::fprintf(stderr, "[ring2] dump expert=%d image_bytes=%llu chunks=%zu",
                                     e, static_cast<unsigned long long>(en.image_bytes),
                                     en.chunks.size());
                        for (const auto& ch : en.chunks) {
                            std::fprintf(stderr, " {file_off=%llu bytes=%llu img_off=%llu rel=%lld}",
                                         static_cast<unsigned long long>(ch.file_offset),
                                         static_cast<unsigned long long>(ch.bytes),
                                         static_cast<unsigned long long>(ch.image_offset),
                                         static_cast<long long>(
                                             ch.file_offset - dr.file_offset -
                                             std::uint64_t(e) * dr.stride));
                        }
                        std::fprintf(stderr, "\n");
                    }
                    std::fflush(stderr);
                }
                std::fprintf(stderr, "[ring2] self-check %d/%d%s (per layer, while its half is live)\n",
                             good, good + bad, bad == 0 ? " PASS" : " FAIL");
                std::fflush(stderr);
                for (int s = 0; s < kSlabs; ++s) {
                    if (done[s] != nullptr) { (void)cudaEventDestroy(done[s]); }
                    if (slabs[s] != nullptr) { (void)cudaFreeHost(slabs[s]); }
                }
                (void)cudaStreamDestroy(copy);
                // The ring itself is owned by Impl now (freed in ~Impl), so it outlives the probe.
            } else {
                std::fprintf(stderr, "[ring2] ring allocation failed: %s\n",
                             cudaGetErrorString(alloc));
                std::fflush(stderr);
                (void)cudaGetLastError();
            }
        }
    }
    // Release: unregister what this probe registered, then the reservation itself.
    if (host_alloc) {
        (void)cudaFreeHost(base);
    } else if (whole) {
        (void)cudaHostUnregister(base);
    } else {
        for (const auto off : pinned_off) {
            (void)cudaHostUnregister(static_cast<std::byte*>(base) + off);
        }
    }
    (void)cudaGetLastError();
    if (!host_alloc) { VirtualFree(base, 0, MEM_RELEASE); }
    std::fprintf(stderr, "[expert-pin] released\n");
    std::fflush(stderr);
}

ExpertCache::ExpertCache(std::span<const ExpertBankSpec> specs,
                         const ExpertCacheRequirements& requirements, const DeviceContext& device,
                         std::span<const ExpertBankPair> views,
                         std::span<const ExpertFileBank> files, const ExpertBlobReader* reader)
    : impl_(std::make_unique<Impl>(specs, requirements, device, views, files, reader)) {
    // V13-AC step A: storage before any probe, so NINFER_RING2 no longer needs NINFER_EXPERT_PIN.
    impl_->setup_ring();
    ring_probe(files, requirements);
    impl_->expert_pin_probe(reader, requirements);
    // Ledger 294: after the probe, never from a model path. No-ops unless the ring was allocated.
    check_ring_view();
}

ExpertCache::~ExpertCache() = default;

void ExpertCache::prepare(std::span<const ExpertCacheKey> required, cudaStream_t stream,
                          bool same_stream_copies, bool device_gated_copies) {
    const auto begin = std::chrono::steady_clock::now();
    // Ledger 305: a preparer failure that landed after its turn was submitted surfaces here, before
    // this layer's GEMM reads a slab a failed turn was supposed to fill.
    impl_->throw_async_failure();
    // Experts the pool does not hold are dropped here: the caller masks them out of the GPU job and
    // serves them from the host tier, so uploading them would only evict a resident expert.
    impl_->upload_stream = stream;
    impl_->copies_on_caller_stream = same_stream_copies;
    impl_->device_gated_copies = device_gated_copies;
    // ledger 103: asked once a layer rather than once a turn. While the caller's stream is being
    // captured (a frozen expert table replayed as a graph) nothing may be submitted off it and no
    // wait may name an event recorded outside the capture, so the copies stay where they were.
    if (ninfer_upload_server_active()) {
        // The GPU upload server owns the copy leg while the merged round graph is in flight; the
        // uploading host thread must make no CUDA calls at all (a driver submission can park behind
        // the very graph it is feeding under WDDM). Capture is never active while it is running.
        impl_->capture_active = false;
    } else {
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &capture) != cudaSuccess) {
            capture = cudaStreamCaptureStatusNone;
        }
        impl_->capture_active = capture != cudaStreamCaptureStatusNone;
    }
    impl_->required.clear();
    for (const auto& key : required) {
        if (key.bank < impl_->slot_of.size() && key.expert < impl_->slot_of[key.bank].size() &&
            impl_->slot_of[key.bank][key.expert] != kAbsentSlot &&
            impl_->slot_of[key.bank][key.expert] < impl_->slots_live) {
            impl_->required.push_back(key);
            // A hit is an expert the pool already holds: the step costs no upload for it.
            if (impl_->entries[impl_->index(key)].ready) { ++impl_->hits; }
        }
    }
    if (std::getenv("NINFER_UPLOAD_TIMING") != nullptr) {
        static std::uint64_t calls = 0;
        static double ms            = 0.0;
        ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin)
                  .count();
        if (++calls % 40 == 0) {
            std::fprintf(stderr, "[prepare] %.3fms/layer\n", ms / 40.0);
            std::fflush(stderr);
            ms = 0.0;
        }
    }
    // V10-85: the submission half of the copy leg, counted whether or not the log above is on (see
    // wait_for_progress(), which counts the drain; together they are the layer's Host -> Device turn).
    ninfer::core::expert_stage_stats().copy_seconds +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
}

void ExpertCache::prefetch(std::span<const ExpertCacheKey> keys, cudaStream_t stream) {
    if (impl_ == nullptr || keys.empty()) { return; }
    // The live `required` belongs to the layer the step thread is still finishing: it is what
    // `progress()` compares against to answer `required_published`, and what the drain picks from.
    // Borrow the picker's view of it for exactly the length of this call, then hand the layer's own
    // list back untouched.
    auto saved = std::move(impl_->required);
    impl_->required.clear();
    for (const auto& key : keys) {
        if (key.bank < impl_->slot_of.size() && key.expert < impl_->slot_of[key.bank].size() &&
            impl_->slot_of[key.bank][key.expert] != kAbsentSlot &&
            impl_->slot_of[key.bank][key.expert] < impl_->slots_live) {
            impl_->required.push_back(key);
        }
    }
    impl_->upload_stream = stream;
    pump_uploads(stream);
    impl_->required = std::move(saved);
}

bool ExpertCache::set_resident_experts(std::uint32_t bank, std::span<const std::uint32_t> experts,
                                       std::uint32_t hot_count) {
    return impl_->set_resident(bank, experts, hot_count);
}

bool ExpertCache::preset_window(std::uint32_t bank, std::uint32_t experts) {
    // Ledger 129: place a bank's window for the NEXT layer before its bytes are pumped. `set_resident`
    // places the window from the step's own request, and `place_window` returns early when the window
    // already covers that many seats - so a window placed here survives the layer's install, and the
    // slot a pumped turn names is still the slot that layer reads.
    if (impl_ == nullptr || experts == 0) { return false; }
    return impl_->place_window(bank, experts);
}

void ExpertCache::begin_step(std::span<const std::uint32_t> runs) { impl_->begin_step(runs); }

void ExpertCache::set_decode_residency(bool on) noexcept {
    if (impl_ != nullptr) { impl_->decode_pinned = on; }
}

bool ExpertCache::settle_home_windows() { return impl_ != nullptr && impl_->settle_home_windows(); }

std::uint32_t ExpertCache::unready_count(std::uint32_t bank,
                                         std::span<const std::uint32_t> experts) const {
    auto& state = *impl_;
    if (bank >= state.first.size() || bank >= state.entries.size()) { return 0; }
    std::uint32_t unready = 0;
    for (const std::uint32_t expert : experts) {
        if (expert >= state.slot_of[bank].size()) { continue; }
        if (state.slot_of[bank][expert] == kAbsentSlot) { continue; } // not mapped: a host route
        const auto& entry = state.entries[state.first[bank] + expert];
        if (!entry.ready) { ++unready; }
    }
    return unready;
}

bool ExpertCache::adopt_resident_slot(std::uint32_t bank, std::uint32_t expert,
                                      std::uint32_t slot) {
    return impl_->adopt_slot(bank, expert, slot);
}

void ExpertCache::configure_ring(std::uint32_t bank, std::uint32_t slots) {
    impl_->configure_ring(bank, slots);
}

std::uint32_t ExpertCache::ring_slot_count(std::uint32_t bank) const noexcept {
    return bank < impl_->ring_slots.size()
               ? static_cast<std::uint32_t>(impl_->ring_slots[bank].size())
               : 0;
}

std::optional<std::uint32_t> ExpertCache::ring_slot(std::uint32_t bank,
                                                    std::uint32_t index) const noexcept {
    if (bank >= impl_->ring_slots.size() || index >= impl_->ring_slots[bank].size()) {
        return std::nullopt;
    }
    return impl_->ring_slots[bank][index];
}

// Ledger 294: the ring geometry, forwarded. The probe owns the numbers (`Impl::ring_pitch` etc.);
// these exist so a caller building an ExpertRingSource never has to reproduce the split form's
// three prefixes or the per-layer packed stride. `ring_require` is the single range check.
bool ExpertCache::ring_ready() const noexcept { return impl_->ring_ready(); }

void* ExpertCache::ring_base() const noexcept { return impl_->ring; }

std::uint64_t ExpertCache::ring_pitch(std::uint32_t layer_index,
                                      std::uint32_t bank_in_layer) const {
    impl_->ring_require(layer_index, bank_in_layer);
    return impl_->ring_pitch(layer_index, bank_in_layer);
}

std::uint64_t ExpertCache::ring_prefix(std::uint32_t layer_index,
                                       std::uint32_t bank_in_layer) const {
    impl_->ring_require(layer_index, bank_in_layer);
    return impl_->ring_prefix(layer_index, bank_in_layer);
}

std::uint64_t ExpertCache::ring_offset(std::uint32_t layer_index, std::uint32_t bank_in_layer,
                                       std::uint32_t expert) const {
    impl_->ring_require(layer_index, bank_in_layer);
    const auto& run =
        impl_->ring_runs[std::size_t(layer_index) * impl_->ring_banks + bank_in_layer];
    const std::uint32_t first = impl_->ring_first_at(layer_index, bank_in_layer);
    if (expert < first || expert >= run.experts) {
        throw std::out_of_range("expert " + std::to_string(expert) +
                                " is not in the ring of layer " + std::to_string(layer_index) +
                                " bank " + std::to_string(bank_in_layer) + " (ring holds " +
                                std::to_string(first) + ".." +
                                std::to_string(run.experts == 0 ? 0 : run.experts - 1) + ")");
    }
    return impl_->ring_offset(layer_index, bank_in_layer, expert);
}

const std::uint64_t* ExpertCache::fill_ring_offsets(std::uint32_t layer_index,
                                                    std::uint32_t bank_in_layer,
                                                    cudaStream_t compute_stream) {
    impl_->ring_require(layer_index, bank_in_layer);
    const std::size_t at = std::size_t(layer_index) * impl_->ring_banks + bank_in_layer;
    const auto& run = impl_->ring_runs[at];
    constexpr std::size_t width = std::size_t(kRingResident + kRingCompl); // 512 entries
    if (impl_->ring_offset_table == nullptr) {
        throw std::logic_error("expert ring has no offset table (the probe did not allocate it)");
    }
    auto* device_row = impl_->ring_table_row(static_cast<std::uint32_t>(at));
    if (impl_->ring_offset_mirror.size() < (at + 1) * width) {
        impl_->ring_offset_mirror.resize((at + 1) * width, kExpertRingAbsent);
    }
    auto* row = impl_->ring_offset_mirror.data() + at * width;
    std::fill(row, row + width, kExpertRingAbsent);
    // Ledger 301: the table starts at this bank's own resident capacity. The width stays 512 because
    // the entries are indexed by expert and a kernel names an expert, not a row.
    const std::size_t first = std::min<std::size_t>(impl_->ring_first_at(layer_index, bank_in_layer),
                                                    width);
    const std::size_t last = std::min<std::size_t>(run.experts, width);
    bool any_rows = false;
    // Ledger 295: only the rows THIS layer's feed wrote are named. The table keeps its size; a
    // layer that was missing 60 experts names 60 rows and the kernel's ring leg falls back to the
    // pool for the rest, which is what makes the table agree with the bytes the feed moved.
    for (std::size_t expert = first; expert < last; ++expert) {
        if (!impl_->ring_holds(layer_index, bank_in_layer, static_cast<std::uint32_t>(expert))) {
            continue;
        }
        row[expert] = impl_->ring_offset(layer_index, bank_in_layer,
                                         static_cast<std::uint32_t>(expert));
        any_rows = true;
    }
    // A layer whose feed moved nothing has no row for this bank. There is nothing to publish, and
    // the caller will clear its view instead - a table of 512 "absent" entries is not a table the
    // kernel needs, and uploading one every layer is pure overhead on the pool-only path.
    if (!any_rows) { return nullptr; }
    // The host mirror is authoritative; the Device table is the same image. One 4 KiB H2D on the
    // same copy stream the feed used - no allocation, no host wait. The consumer is ordered after
    // it by ring_wait_ready(), which records one event for the whole layer.
    cudaStream_t copies = impl_->copies_for(compute_stream);
    const cudaError_t status =
        cudaMemcpyAsync(device_row, row, width * sizeof(std::uint64_t), cudaMemcpyHostToDevice,
                        copies);
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string("expert ring table copy: ") +
                                 cudaGetErrorString(status));
    }
    impl_->ring_copy_queued = true;
    return device_row;
}

void ExpertCache::ring_wait_ready(std::uint32_t layer_index, cudaStream_t compute_stream) {
    if (!impl_->ring_ready() || !impl_->ring_copy_queued) { return; }
    // V13 P3: an async (ahead) feed is consumed here - join the pump (usually already done, it ran
    // under the previous layer's GEMM) and let the consumer stream wait on its completion event.
    impl_->ring_stager.wait_async();
    const std::size_t slot = std::size_t(layer_index) & 7U;
    auto& event = impl_->ring_ready_event[slot];
    const std::uint64_t feed_token =
        layer_index < impl_->ring_feed_token.size() ? impl_->ring_feed_token[layer_index] : 0;
    if (impl_->ring_stager.make_consumer_wait(compute_stream)) {
        // task-94: the ahead feed's completion also gets an event on the copy stream, after the
        // DMAs the pump queued. wait_for_progress() queries that event and releases this feed's
        // arena leases by token. Previously this branch returned without recording an event or
        // setting ring_pending_bits, so those leases were invisible to settle and the old
        // wholesale clear could free their slots while the direct DMA was still reading.
        cudaStream_t copies = impl_->copies_for(compute_stream);
        if (!Impl::event_at(event)) { return; }
        (void)cudaEventRecord(event, copies);
        impl_->ring_pending_bits |= (1U << slot);
        impl_->ring_ready_token[slot] = feed_token;
        if (layer_index < impl_->ring_feed_token.size()) {
            impl_->ring_feed_token[layer_index] = 0;
        }
        impl_->ring_copy_queued = false;
        return;
    }
    if (!Impl::event_at(event)) { return; }
    cudaStream_t copies = impl_->copies_for(compute_stream);
    (void)cudaEventRecord(event, copies);
    if (copies != compute_stream) { (void)cudaStreamWaitEvent(compute_stream, event, 0); }
    impl_->ring_pending_bits |= (1U << slot);
    impl_->ring_ready_token[slot] = feed_token;
    if (layer_index < impl_->ring_feed_token.size()) {
        impl_->ring_feed_token[layer_index] = 0;
    }
    impl_->ring_copy_queued = false;
}

std::uint64_t ExpertCache::ring_bytes() const noexcept {
    return impl_->ring_ready() ? 2 * impl_->ring_layer_bytes : 0;
}

std::uint32_t ExpertCache::ring_layers() const noexcept {
    if (!impl_->ring_ready() || impl_->ring_banks == 0) { return 0; }
    return static_cast<std::uint32_t>(impl_->ring_runs.size() / impl_->ring_banks);
}

bool ExpertCache::ring_layer_fed(std::uint32_t layer_index) const {
    return impl_->ring_layer_fed(layer_index);
}

void ExpertCache::mark_ring_layer_fed(std::uint32_t layer_index) {
    impl_->mark_ring_layer_fed(layer_index);
}

void ExpertCache::ring_feed_layer(std::uint32_t layer_index,
                                  std::span<const ExpertCacheKey> required,
                                  cudaStream_t stream, bool complement_only) {
    if (!impl_->ring_ready()) { return; }
    impl_->ring_feed_layer(layer_index, required, stream, complement_only, /*async=*/false);
}

void ExpertCache::ring_feed_layer_async(std::uint32_t layer_index, cudaStream_t stream) {
    if (!impl_->ring_ready()) { return; }
    impl_->ring_feed_layer(layer_index, {}, stream, /*complement_only=*/true, /*async=*/true);
}

// Ledger 294: the probe's self-check, on the consumer's side of the geometry. It builds the same
// ExpertRingSource a kernel-side caller would receive - plane bases from the bank's own entry image,
// the per-(layer, bank) pitch, and an offsets table that is kExpertRingAbsent outside the ring -
// using only the accessors above, then proves the one arithmetic fact the table has to satisfy:
// the last complement expert sits exactly (last - first) pitches past the first. A wrong plane
// prefix, a pool slot pitch used where the artifact's packed stride belongs, or a table that
// wrapped a resident expert would all fail here instead of inside a GEMM.
//
// Only reachable once the probe allocated the ring (NINFER_RING2); a no-op otherwise, and no model
// path calls it.
void ExpertCache::check_ring_view() const {
    if (!ring_ready()) { return; }
    const auto* base = static_cast<const std::byte*>(ring_base());
    for (std::uint32_t bank = 0; bank < 3; ++bank) {
        // Ledger 301: each bank's view starts at its own resident capacity; the span the check proves
        // is (rows - 1) pitches, so the start only has to be inside the run.
        const auto& run = impl_->ring_runs[bank];
        const std::uint32_t first = impl_->ring_first_at(0, bank);
        if (first >= run.experts) { continue; }
        const std::uint32_t last  = run.experts - 1;
        const auto& entry = impl_->banks[bank];
        const std::uint64_t pitch = ring_pitch(0, bank);
        std::vector<std::uint64_t> offsets(std::size_t(last) + 1, kExpertRingAbsent);
        for (std::uint32_t expert = first; expert <= last; ++expert) {
            offsets[expert] = ring_offset(0, bank, expert);
        }
        ExpertRingSource view;
        view.codes   = base + entry.codes.offset;
        view.high    = base + entry.high.offset;
        view.scales  = base + entry.scales.offset;
        view.offsets = offsets.data();
        view.pitch   = pitch;
        view.storage = ConstMemorySpan(ring_base(),
                                       std::size_t(2) * std::size_t(impl_->ring_layer_bytes),
                                       Device{});
        const std::uint64_t span = view.offsets[last] - view.offsets[first];
        const std::uint64_t want = std::uint64_t(last - first) * pitch;
        std::fprintf(stderr,
                     "[ring2] ring view: layer0 bank%u base=%p pitch=%llu first=%llu last=%llu "
                     "span=%llu want=%llu %s\n",
                     bank, static_cast<const void*>(view.codes),
                     static_cast<unsigned long long>(pitch),
                     static_cast<unsigned long long>(view.offsets[first]),
                     static_cast<unsigned long long>(view.offsets[last]),
                     static_cast<unsigned long long>(span),
                     static_cast<unsigned long long>(want), span == want ? "PASS" : "FAIL");
        std::fflush(stderr);
        if (span != want) {
            throw std::logic_error(
                "ring view self-check failed: layer 0 bank " + std::to_string(bank) +
                " offsets[" + std::to_string(last) + "] - offsets[" + std::to_string(first) +
                "] = " + std::to_string(span) + ", expected " + std::to_string(want) +
                " (" + std::to_string(last - first) + " x pitch)");
        }
    }
}

std::uint32_t ExpertCache::set_prefetch_experts(std::uint32_t bank,
                                                std::span<const std::uint32_t> experts,
                                                std::vector<ExpertCacheKey>& placed) {
    return impl_->set_prefetch(bank, experts, placed);
}

bool ExpertCache::prefetch_slot(std::uint32_t slot) const noexcept {
    return impl_->prefetch_slot(slot);
}

std::uint32_t ExpertCache::prefetch_slots_per_bank() const noexcept {
    return impl_->prefetch_per_bank;
}

std::uint32_t ExpertCache::reconfigure_prefetch_region(
    std::uint32_t slots_per_bank,
    const std::vector<std::vector<std::uint32_t>>* keep_per_bank) {
    return impl_->reconfigure_prefetch(slots_per_bank, keep_per_bank);
}

std::uint64_t ExpertCache::hot_generation(std::uint32_t bank) const noexcept {
    return bank < impl_->hot_gen.size() ? impl_->hot_gen[bank] : 0;
}

std::uint64_t ExpertCache::step_generation(std::uint32_t bank) const noexcept {
    return bank < impl_->step_gen.size() ? impl_->step_gen[bank] : 0;
}

std::uint64_t ExpertCache::prefetch_generation(std::uint32_t bank) const noexcept {
    return bank < impl_->prefetch_gen.size() ? impl_->prefetch_gen[bank] : 0;
}

const std::vector<std::uint32_t>& ExpertCache::prefetch_owners(std::uint32_t bank) const {
    static const std::vector<std::uint32_t> none;
    if (bank >= impl_->prefetch_owner.size()) { return none; }
    return impl_->prefetch_owner[bank];
}


std::optional<std::uint32_t> ExpertCache::expert_slot(std::uint32_t bank,
                                                      std::uint32_t expert) const noexcept {
    if (bank >= impl_->slot_of.size() || expert >= impl_->slot_of[bank].size()) {
        return std::nullopt;
    }
    const auto slot = impl_->slot_of[bank][expert];
    if (slot == kAbsentSlot) { return std::nullopt; }
    return slot;
}

void ExpertCache::snapshot_seat_state(std::uint32_t bank, std::span<std::int32_t> slots,
                                      std::vector<std::uint32_t>& free_list) const {
    std::fill(slots.begin(), slots.end(), std::int32_t{-1});
    free_list.clear();
    if (impl_ == nullptr || bank >= impl_->slot_of.size()) { return; }
    const auto& row = impl_->slot_of[bank];
    for (std::size_t expert = 0; expert < slots.size() && expert < row.size(); ++expert) {
        if (row[expert] != kAbsentSlot) { slots[expert] = static_cast<std::int32_t>(row[expert]); }
    }
    if (impl_->per_bank_layout) {
        if (bank < impl_->bank_free.size()) { free_list = impl_->bank_free[bank]; }
    } else {
        free_list = impl_->free_slots;
    }
}

void ExpertCache::invalidate_ready(std::uint32_t bank, std::uint32_t expert) noexcept {
    if (impl_ == nullptr || bank >= impl_->slot_of.size()) { return; }
    if (expert >= impl_->slot_of[bank].size()) { return; }
    impl_->entries[impl_->first[bank] + expert].ready = false;
}

bool ExpertCache::validate_slot_bytes(std::uint32_t bank, std::uint32_t expert,
                                      std::uint32_t slot, std::size_t* first_diff,
                                      std::uint8_t* got_byte, std::uint8_t* ref_byte) const {
    if (impl_ == nullptr || impl_->file_reader == nullptr || bank >= impl_->files.size()) {
        return false;
    }
    const auto& file = impl_->files[bank];
    if (expert >= file.experts.size()) { return false; }
    const auto& entry = file.experts[expert];
    const std::size_t bytes = static_cast<std::size_t>(entry.image_bytes);
    if (bytes == 0) { return false; }
    const auto span = pool();
    const std::uint64_t offset = slot_offset(slot);
    if (offset + bytes > span.bytes) { return false; }
    std::vector<std::byte> got(bytes), reference(bytes);
    if (cudaMemcpy(got.data(), static_cast<const std::byte*>(span.data) + offset, bytes,
                   cudaMemcpyDeviceToHost) != cudaSuccess) {
        return false;
    }
    impl_->file_reader->read_entry_cached(entry, {reference.data(), reference.size()});
    // The entry image is padded to 256 bytes between (and after) planes: read_entry_cached writes
    // ONLY the chunk ranges (the gaps keep whatever the destination/staging buffer held), and the
    // GEMMs address the planes by offset, never the padding. Comparing the whole image therefore
    // reports every trailing 1280-byte alignment gap as a mismatch (all-zero reference vs stale
    // staging bytes). Compare exactly the chunks the artifact and the uploader both define.
    bool same = true;
    std::size_t at = 0;
    if (entry.chunks.empty()) {
        same = std::memcmp(got.data(), reference.data(), bytes) == 0;
        if (!same) {
            while (at < bytes && got[at] == reference[at]) { ++at; }
        }
    } else {
        for (const auto& chunk : entry.chunks) {
            if (chunk.image_offset > bytes || chunk.bytes > bytes - chunk.image_offset) {
                same = false;
                at = 0;
                break;
            }
            if (std::memcmp(got.data() + chunk.image_offset, reference.data() + chunk.image_offset,
                            static_cast<std::size_t>(chunk.bytes)) != 0) {
                same = false;
                at = static_cast<std::size_t>(chunk.image_offset);
                const std::size_t end = at + static_cast<std::size_t>(chunk.bytes);
                while (at < end && got[at] == reference[at]) { ++at; }
                break;
            }
        }
    }
    if (!same && (first_diff != nullptr || got_byte != nullptr || ref_byte != nullptr)) {
        if (first_diff != nullptr) { *first_diff = at; }
        if (got_byte != nullptr) { *got_byte = at < bytes ? std::to_integer<std::uint8_t>(got[at]) : 0; }
        if (ref_byte != nullptr) { *ref_byte = at < bytes ? std::to_integer<std::uint8_t>(reference[at]) : 0; }
    }
    return same;
}

bool ExpertCache::entry_state(std::uint32_t bank, std::uint32_t expert,
                              std::uint64_t& offset, bool& ready, bool& queued) const noexcept {
    if (impl_ == nullptr || bank >= impl_->first.size() || bank >= impl_->slot_of.size() ||
        expert >= impl_->slot_of[bank].size()) {
        return false;
    }
    const auto& entry = impl_->entries[impl_->first[bank] + expert];
    offset = entry.offset;
    ready = entry.ready;
    queued = entry.queued;
    return true;
}

void ExpertCache::restore_seat_state(std::uint32_t bank, std::span<const std::int32_t> slots,
                                     std::span<const std::uint32_t> free_list) {
    if (impl_ == nullptr || bank >= impl_->slot_of.size()) { return; }
    auto& row = impl_->slot_of[bank];
    for (std::size_t expert = 0; expert < slots.size() && expert < row.size(); ++expert) {
        const std::uint32_t next =
            slots[expert] < 0 ? kAbsentSlot : static_cast<std::uint32_t>(slots[expert]);
        if (row[expert] == next) {
            // Same seat: keep the ready bit. The eager uploader leaves not-ready experts in place
            // on purpose (they are uploaded when routed); clearing it for every expert here would
            // either force a full re-upload or, with a delta-only key list, leave stale bytes.
            continue;
        }
        row[expert] = next;
        // The uploader copies to entries[].offset (set by set_resident when it assigns a slot);
        // a restored device slot must update it too, or prepare() writes the right bytes into the
        // old slot's offset (the bad slotverify).
        auto& entry = impl_->entries[impl_->first[bank] + expert];
        entry.offset = next == kAbsentSlot ? kAbsent : impl_->slot_address(next);
        entry.ready = false;
    }
    if (impl_->per_bank_layout) {
        if (bank < impl_->bank_free.size()) {
            impl_->bank_free[bank].assign(free_list.begin(), free_list.end());
        }
    } else {
        impl_->free_slots.assign(free_list.begin(), free_list.end());
    }
}

// NINFER_TIER_RESET: request-boundary reset of one bank's seat state to a first-request
// snapshot. See expert_cache.h for the contract. The prototype restore above trusts its input;
// this guarded form is what the request boundary calls: it refuses a snapshot whose slot ids are
// no longer mapped (the pool shrank / was re-laid out), that touches a prediction-region or
// fixed-ring slot, whose free list disagrees with the live mapping, or that covers only part of
// the bank's expert row - in every such case the table is left untouched and the caller rebases
// its snapshot to the state the new request actually starts from.
ExpertCache::SeatResetOutcome ExpertCache::reset_seat_state(
    std::uint32_t bank, std::span<const std::int32_t> slots,
    std::span<const std::uint32_t> free_list) {
    if (impl_ == nullptr || bank >= impl_->slot_of.size()) {
        return SeatResetOutcome::refused;
    }
    auto& row = impl_->slot_of[bank];
    // The snapshot must cover the whole expert row: restoring only a prefix would leave the
    // remaining experts and the restored free list describing the same slots twice.
    if (slots.size() != row.size() || row.empty()) { return SeatResetOutcome::refused; }
    if (impl_->per_bank_layout && (bank >= impl_->bank_slot_base.size() ||
                                   bank >= impl_->bank_slot_live.size())) {
        return SeatResetOutcome::refused;
    }
    const bool per_bank = impl_->per_bank_layout;
    // This bank's live window [lo, hi) of global slot ids: the equivalent of upstream's
    // [kvg.lo, kvg.top) guard. Ids outside it are unmapped or belong to another bank's run.
    std::uint64_t lo = 0;
    std::uint64_t hi = impl_->slots_live;
    if (per_bank) {
        if (bank < impl_->win_start.size() && bank < impl_->win_count.size() &&
            impl_->win_count[bank] != 0) {
            lo = impl_->win_start[bank];
            hi = lo + impl_->win_count[bank];
        } else {
            lo = impl_->bank_slot_base[bank];
            hi = lo + impl_->bank_slot_live[bank];
        }
        hi = std::min<std::uint64_t>(hi, impl_->slots_live);
    }
    // A slot is a legal refill target only while it is mapped (has an address) and is not
    // reserved for the prediction region or the fixed ring.
    const auto usable = [&](std::uint32_t slot) {
        if (slot < lo || slot >= hi) { return false; }
        if (slot >= impl_->slot_offset.size() && per_bank) { return false; }
        if (impl_->slot_address(slot) == kAbsent) { return false; }
        if (impl_->prefetch_slot(slot) || impl_->ring_slot(slot)) { return false; }
        return true;
    };
    std::vector<std::uint32_t> seats;
    seats.reserve(slots.size());
    bool changed = false;
    for (std::size_t expert = 0; expert < slots.size(); ++expert) {
        const std::int32_t target = slots[expert];
        const std::uint32_t want =
            target < 0 ? kAbsentSlot : static_cast<std::uint32_t>(target);
        if (want != kAbsentSlot) {
            if (!usable(want)) { return SeatResetOutcome::refused; }
            seats.push_back(want);
        }
        if (row[expert] != want) { changed = true; }
    }
    // One slot cannot be the seat of two experts, in the snapshot or in its free list.
    std::sort(seats.begin(), seats.end());
    if (std::adjacent_find(seats.begin(), seats.end()) != seats.end()) {
        return SeatResetOutcome::refused;
    }
    std::vector<std::uint32_t> free;
    free.reserve(free_list.size());
    for (const std::uint32_t slot : free_list) {
        if (!usable(slot)) { return SeatResetOutcome::refused; }
        free.push_back(slot);
    }
    std::sort(free.begin(), free.end());
    if (std::adjacent_find(free.begin(), free.end()) != free.end()) {
        return SeatResetOutcome::refused;
    }
    std::vector<std::uint32_t> overlap;
    overlap.reserve(std::min(seats.size(), free.size()));
    std::set_intersection(seats.begin(), seats.end(), free.begin(), free.end(),
                          std::back_inserter(overlap));
    if (!overlap.empty()) { return SeatResetOutcome::refused; }
    if (!changed) { return SeatResetOutcome::unchanged; }
    // Apply through the prototype restore: same seat keeps its ready bit, a moved seat rewrites
    // the entry offset and clears ready so the ordinary prepare() uploads the bytes again.
    restore_seat_state(bank, slots, free_list);
    // Publish: every consumer compares these generations before trusting its Device mirror.
    ++impl_->layout_generation;
    if (impl_->bank_generation.size() <= bank) { impl_->bank_generation.resize(bank + 1, 0); }
    ++impl_->bank_generation[bank];
    if (impl_->step_gen.size() <= bank) { impl_->step_gen.resize(bank + 1, 0); }
    ++impl_->step_gen[bank];
    if (impl_->hot_gen.size() <= bank) { impl_->hot_gen.resize(bank + 1, 0); }
    ++impl_->hot_gen[bank];
    return SeatResetOutcome::restored;
}

ExpertCacheProgress ExpertCache::progress(cudaStream_t stream) {
    if (stream == nullptr) { stream = impl_->upload_stream; }
    const auto timing_begin = std::chrono::steady_clock::now();
    // port (sm_89): one-shot ceiling probe for the leg that owns the layer. `CopyPool::run` moves the
    // turn's bytes from the artifact mapping into pinned staging and measures 0.22-0.29 ms for
    // 2.6-3.3 MiB, about ten gigabytes a second, even after the workers are handed equal chunks -
    // which is the rate of ONE core. Before looking for a better channel, this asks whether pinned
    // writes have any headroom on this box at all: the same 4 MiB, serial and through the pool.
    // `NINFER_UPLOAD_BENCH=1`, printed once per process.
    if (std::getenv("NINFER_UPLOAD_BENCH") != nullptr) {
        static bool measured = false;
        if (!measured && impl_->staging != nullptr && impl_->staging->size() >= (8U << 20)) {
            measured        = true;
            const std::size_t bytes = 4U << 20;
            std::vector<std::byte> source(bytes);
            std::memset(source.data(), 1, bytes);
            auto* dest = static_cast<std::byte*>(impl_->staging->data());
            const auto serial_begin = std::chrono::steady_clock::now();
            std::memcpy(dest, source.data(), bytes);
            const auto serial_end = std::chrono::steady_clock::now();
            std::vector<CopyJob> single{CopyJob{dest, source.data(), bytes}};
            CopyPool::instance().run(single);
            const auto pool_end = std::chrono::steady_clock::now();
            const auto rate     = [&](auto from, auto to) {
                const double seconds = std::chrono::duration<double>(to - from).count();
                return seconds > 0.0 ? static_cast<double>(bytes) / seconds / 1e9 : 0.0;
            };
            std::fprintf(stderr, "[bench] 4 MiB into pinned: serial %.2f GB/s | pool %.2f GB/s\n",
                         rate(serial_begin, serial_end), rate(serial_end, pool_end));
            std::fflush(stderr);
        }
    }
    // Ledger 119: the pipeline. `pick_upload_turn` names a turn and hands its bytes to the preparer;
    // `submit_upload_turn` issues the DMA of the OLDEST picked turn once its blocks are attested, and
    // it is the only place `stage_inflight` is popped - so a turn is submitted exactly once, in pick
    // order, and no picked turn can be overwritten by a later pick (the diff this item started from
    // lost the older turn's copy list that way and marked its experts ready without a DMA).
    for (;;) {
        if (!impl_->stage_inflight.empty()) {
            if (impl_->stage_head_done()) {
                return {submit_upload_turn(stream), false};
            }
            // The head is still being filled. The NEXT turn's slab is free (its own DMA is
            // `upload_turns` back and already submitted), so hand the preparer one more turn now -
            // that is the overlap: the memcpy of turn k+1 runs under the DMA of turn k.
            if (pick_upload_turn(stream) > 0) { continue; }
            // Nothing more to pick: wait on the blocks this DMA consumes, and only those.
            return {submit_upload_turn(stream), false};
        }
        if (pick_upload_turn(stream) > 0) { continue; }
        return {0, true};
    }
}

void ExpertCache::pump_uploads(cudaStream_t stream) {
    // Ledger 128: the pipeline without the wait. `progress()` is deliberately the blocking shape -
    // its callers are the layer's front, which cannot return before the bytes land - so the planner
    // (which must not stall the GEMM it is running under) uses this instead: pick and submit as long
    // as the next step is free, then return. `submit_upload_turn` still refuses to jump the queue,
    // so the turns are issued in pick order and each one is still popped exactly once.
    if (stream == nullptr) { stream = impl_->upload_stream; }
    if (impl_->capture_active) { return; }
    for (;;) {
        if (!impl_->stage_inflight.empty()) {
            if (impl_->stage_head_done()) {
                (void)submit_upload_turn(stream);
                continue;
            }
            if (pick_upload_turn(stream) > 0) { continue; }
            return;
        }
        if (pick_upload_turn(stream) > 0) { continue; }
        return;
    }
}

int ExpertCache::pick_upload_turn(cudaStream_t stream) {
    // Ledger 119: the naming half, and it is the ONLY half that reads a slot table. Everything below
    // until the hand-off decides what moves and to which address; the bytes are moved by the
    // preparer, which is why `place_window` / `begin_step` / `window_frozen` never see that thread.
    const auto timing_begin = std::chrono::steady_clock::now();
    // Ledger 119: the depth is a SLAB count. A pick may run at most `stage_depth - 1` turns ahead of
    // the submit, because the slab it is about to write belonged to the turn `upload_turns` back and
    // that turn has to have been submitted (its event recorded) for the reuse wait below to mean
    // anything. The old guard counted a pending turn plus a queued one - i.e. `upload_turns` in
    // flight - which let two picks name the same slab while the first was still being filled.
    if (impl_->stage_depth > 1 && impl_->stage_inflight.size() + 1 >= impl_->stage_depth) {
        return -1;
    }
    // port (sm_89): the collect leg is the whole upload cost (submit measures 0.025-0.030 ms for the
    // same turn), and "collect" was one number covering six different things. They are stamped
    // separately here so the next question is read off the panel instead of guessed: the pick, the
    // cover probe, the per-key upload, the prefetch drop, and the slice merge.
    auto turn = std::make_shared<Impl::StageTurn>();
    auto seg_pick  = timing_begin;
    auto seg_cover = timing_begin;
    auto seg_one   = timing_begin;
    auto seg_drop  = timing_begin;
    auto seg_run   = timing_begin;
    auto seg_merge = timing_begin;
    std::size_t staged = 0;
    auto& batch = turn->ops;
    batch.clear();
    // Ledger 110: the invariant's counters are per turn - one upload turn is one slab of copies - so
    // they start clean here and are folded into the cumulative totals at the end of the pick block.
    impl_->turn_ram_bytes = 0;
    impl_->turn_ssd_bytes = 0;
    impl_->turn_ondemand  = 0;
    impl_->turn_uploads   = 0;
    // port (sm_89): the slab this turn owns. `upload_turns` turns back used the same one, so its
    // copies have long landed and the wait below is a no-op - which is the point: the wait is still
    // taken, so the slab's lifetime stays one rule instead of a condition. The event it waits on is
    // recorded on the COPY stream (ledger 103), so what it covers is that copy and not the compute
    // stream's queue behind it. Ledger 119: the slab is numbered by the turn being PICKED, not by the
    // turns submitted (the pick runs up to `stage_depth-1` turns ahead of the submit), and the wait
    // stays on this thread because this is where the events are recorded - a preparer that waited on
    // them could hold the slab the step thread is about to submit.
    const std::size_t slab      = impl_->pick_turn_no % impl_->upload_turns;
    const std::size_t slab_base = impl_->staging_slab_bytes * slab;
    turn->turn      = impl_->pick_turn_no;
    turn->slab      = slab;
    turn->slab_base = slab_base;
    // Ledger 305: whether this turn takes a read-done slot is decided below, once it is known to
    // carry host work. A turn whose sources are already pinned has nothing to wait for, so marking it
    // asynchronous would park the copy engine on a word no thread ever stores - that is the hang.
    // Bytes this turn handed to the copy engine, published to the slab's trace for the watchdog.
    std::uint64_t turn_bytes = 0;
    {
        // port (sm_89): Q60. Which keys this turn takes is decided before anything is read, because
        // the coalesced form needs all of them: a range that covers four experts is one read, a range
        // that covers one is the read it always was.
        std::uint32_t pick_bank[Impl::kMaxUploadBatch];
        std::uint32_t pick_expert[Impl::kMaxUploadBatch];
        std::size_t pick_staging[Impl::kMaxUploadBatch];
        std::size_t picked = 0;
        static const bool group_by_bank = std::getenv("NINFER_UPLOAD_COALESCE") != nullptr;
        for (auto it = impl_->required.begin(); it != impl_->required.end(); ++it) {
            const auto& candidate = impl_->entries[impl_->index(*it)];
            // Ledger 119: `queued` is a key whose bytes are still in flight; picking it again would
            // hand the same expert to two turns, and the second turn's DMA would race the first.
            if (candidate.ready || candidate.queued) { continue; }
            if (picked == impl_->upload_batch) { break; }
            // A coalesced turn has to be one bank: the cover is a byte range of one object, so a
            // mixed turn cannot be covered. Grouping costs nothing when the switch is off, and when
            // it is on the turn simply takes what the first key's bank has pending.
            if (picked != 0 && group_by_bank && it->bank != pick_bank[0]) { continue; }
            pick_bank[picked]    = it->bank;
            pick_expert[picked]  = it->expert;
            // port (sm_89): the pick's staging address is a BYTE OFFSET into this turn's packed slab,
            // not a slot index. Packing is what makes the turn's slice of staging contiguous, which
            // is the precondition for merging the turn's copies into one (see the merge below). Each
            // entry is rounded to 64 KiB so every copy starts DMA-aligned.
            {
                const auto* entry_file = impl_->find_file(it->bank, it->expert);
                const std::size_t bytes = entry_file != nullptr
                                              ? static_cast<std::size_t>(entry_file->image_bytes)
                                              : impl_->max_entry_bytes;
                pick_staging[picked] = slab_base + impl_->staging_offset;
                impl_->staging_offset += (bytes + Impl::kStagingAlign - 1) / Impl::kStagingAlign *
                                         Impl::kStagingAlign;
            }
            ++picked;
        }
        seg_pick = std::chrono::steady_clock::now();
        std::uint64_t cover_lo = 0, cover_end = 0;
        const std::byte* cover_base =
            picked == 0 ? nullptr
                        : impl_->cover_for(pick_bank, pick_expert, picked, cover_lo, cover_end);
        seg_cover = std::chrono::steady_clock::now();
        const bool slab_armed = impl_->staging_slab_armed[slab] != 0 &&
                                !impl_->device_gated_copies;
        const auto slab_sync_begin          = std::chrono::steady_clock::now();
        if (slab_armed) {
            // ledger 104: this wait is on the copy stream event of the turn that used this slab
            // `upload_turns` turns ago, and it is now taken through the watchdog, so a slab whose
            // event never lands prints the ring instead of parking the host.
            impl_->slab_trace[slab].waiter = "host:slab";
            (void)impl_->wait_for_event(impl_->staging_slab_event[slab], "host:slab", slab);
            impl_->slab_trace[slab].waiter = "-";
            impl_->staging_slab_armed[slab] = 0;
        }
        // task93: a reused slab whose previous turn still carries a lease has just had its copy
        // event waited above; that event was recorded after the copies, so the source is no longer
        // being read. If the event never armed, only release when its turn event already completed.
        if (!ninfer_upload_server_active() && impl_->turn_lease_token[slab] != 0) {
            const auto event = impl_->turn_event[slab];
            const bool event_done =
                event != nullptr && cudaEventQuery(event) == cudaSuccess;
            if (slab_armed || event_done) { impl_->release_slab_lease(slab); }
        }
        // task93: one owner token per picked turn, not per slab: the slab is reused long before the
        // turn number is. Pool tokens set the high bit; the ring's tokens stay below it. A slab
        // whose previous owner could not be released yet falls back to the snapshot path.
        const bool can_lease =
            !ninfer_upload_server_active() && Impl::upload_arena_lease_enabled() &&
            impl_->arena_source != nullptr &&
            !impl_->capture_active && impl_->copies_for(stream) != stream &&
            impl_->turn_lease_token[slab] == 0;
        turn->arena_token =
            can_lease ? (Impl::kUploadLeaseTokenBit | turn->turn) : std::uint64_t{0};
        if (turn->arena_token != 0) {
            turn->arena_lease = std::make_shared<Impl::ArenaLeaseToken>();
            turn->arena_lease->source = impl_->arena_source;
            turn->arena_lease->token  = turn->arena_token;
        }
        impl_->slab_trace[slab].stage = "collecting";
        impl_->slab_trace[slab].turn  = impl_->staging_turn;
        if (std::getenv("NINFER_UPLOAD_TIMING") != nullptr) {
            static double sync_us        = 0.0;
            static std::uint64_t calls    = 0;
            sync_us += std::chrono::duration<double, std::micro>(
                           std::chrono::steady_clock::now() - slab_sync_begin)
                           .count();
            if (++calls % 40 == 0) {
                std::fprintf(stderr, "[slab] sync=%.0fus/call armed=%d picked=%zu\n", sync_us / 40.0,
                             slab_armed ? 1 : 0, picked);
                std::fflush(stderr);
                sync_us = 0.0;
            }
        }
        impl_->staging_offset = 0;
        // Ledger 119: the turn's bytes are RECORDED here and moved by the preparer. Nothing in this
        // loop copies or reads: `upload_one` decides the destination (this turn's slab) and hands the
        // source over as a copy job (RAM/artifact mapping) or a read job (SSD), so the layer thread
        // never memcpys while the copy engine drains the previous turn.
        turn->copies.clear();
        turn->reads.clear();
        // port (sm_89): issue the turn's artifact reads first so several are in flight (NINFER_READ_AHEAD=1).
        // Ledger 119: only without the preparer - with it the reads are its own deep lane queue.
        static const bool read_ahead = std::getenv("NINFER_READ_AHEAD") != nullptr && !impl_->stage_enabled;
        if (read_ahead && cover_base == nullptr && impl_->staging != nullptr) {
            for (std::size_t i = 0; i < picked; ++i) {
                if (pick_staging[i] + impl_->max_entry_bytes > impl_->staging->size()) { break; }
                auto* slot_base = static_cast<std::byte*>(impl_->staging->data()) +
                                  pick_staging[i];
                const auto* candidate = impl_->find_file(pick_bank[i], pick_expert[i]);
                if (candidate == nullptr) { continue; }
                (void)impl_->prefetch_read({pick_bank[i], pick_expert[i]}, slot_base,
                                           static_cast<std::size_t>(candidate->image_bytes));
            }
        }
        for (std::size_t i = 0; i < picked; ++i) {
            impl_->upload_one({pick_bank[i], pick_expert[i]}, stream, false, pick_staging[i], &batch,
                              cover_base, cover_lo, cover_end, &turn->copies, &turn->copy_blocks,
                              &turn->reads, &turn->read_blocks, &turn->slots, &turn->publish,
                              &turn->publish_slots, turn->arena_token);
            // The bytes this key actually copies: the bank's payload, not its slot stride.
            turn_bytes += impl_->banks[pick_bank[i]].payload_bytes;
            ++staged;
        }
        seg_one = std::chrono::steady_clock::now();
        impl_->drop_prefetches();
        seg_drop = std::chrono::steady_clock::now();
        seg_run  = seg_drop;
        // port (sm_89): merge the slices whose two sides run on contiguously. The packed slab advances
        // the source by the same rounded stride the pool uses for its slots, so a run of one bank's
        // experts collapses into a single copy - one 2 MB transfer instead of five 0.4 MB ones, which
        // is the difference between paying a round trip per slice and paying one per turn. A turn that
        // mixes banks simply merges less: the comparison is on the actual addresses.
        if (batch.size() > 1) {
            std::size_t out = 0;
            for (std::size_t i = 1; i < batch.size(); ++i) {
                const auto& previous = batch[out];
                const auto& current  = batch[i];
                const auto* dst_end =
                    static_cast<const std::byte*>(previous.destination) + previous.bytes;
                const auto* src_end = static_cast<const std::byte*>(previous.source) + previous.bytes;
                if (dst_end == static_cast<const void*>(current.destination) &&
                    src_end == static_cast<const void*>(current.source)) {
                    batch[out].bytes += current.bytes;
                } else {
                    ++out;
                    if (out != i) { batch[out] = current; }
                }
            }
            batch.resize(out + 1);
        }
        seg_merge = std::chrono::steady_clock::now();
        ninfer::core::expert_stage_stats().upload_bytes += turn_bytes;
        // Ledger 110 (item B): what this turn's bytes were made of. The invariant is "SSD -> RAM ->
        // VRAM".
        impl_->stat_ram_bytes += impl_->turn_ram_bytes;
        impl_->stat_ssd_bytes += impl_->turn_ssd_bytes;
        impl_->stat_ondemand += impl_->turn_ondemand;
        // Ledger 297: an SSD-served turn is NOT a violation on this box - the host tier holds 49,747
        // of 73,728 slots, so one tier miss a layer is the steady state, and printing every one of
        // them put a stderr write (fprintf + fflush, ~0.1 ms on the redirected handle) inside the
        // pick, i.e. between the layer's route read-back and its GEMM. The invariant is still
        // reported: the first turns, one turn in 512, and every turn when the switch asks for it.
        if (std::getenv("NINFER_UPLOAD_SRC") != nullptr || impl_->turn_ssd_bytes != 0) {
            static std::uint64_t src_reports = 0;
            ++src_reports;
            const bool verbose = std::getenv("NINFER_UPLOAD_SRC") != nullptr;
            const bool report  = verbose || src_reports <= 4 || (src_reports % 512) == 0;
            if (report) {
                std::fprintf(stderr,
                             "[upload-src] turn ram=%.3fMB ssd=%.3fMB uploads=%llu ondemand=%llu | "
                             "cum ram=%.3fMB ssd=%.3fMB ondemand=%llu staged=%llu\n",
                             static_cast<double>(impl_->turn_ram_bytes) / (1024.0 * 1024.0),
                             static_cast<double>(impl_->turn_ssd_bytes) / (1024.0 * 1024.0),
                             static_cast<unsigned long long>(impl_->turn_uploads),
                             static_cast<unsigned long long>(impl_->turn_ondemand),
                             static_cast<double>(impl_->stat_ram_bytes) / (1024.0 * 1024.0),
                             static_cast<double>(impl_->stat_ssd_bytes) / (1024.0 * 1024.0),
                             static_cast<unsigned long long>(impl_->stat_ondemand),
                             static_cast<unsigned long long>(impl_->stat_staged));
                std::fflush(stderr);
            }
        }
    }
    const auto collect_begin = std::chrono::steady_clock::now();
    if (staged == 0) { return 0; }
    turn->picked = staged;
    turn->bytes  = turn_bytes;
    ++impl_->pick_turn_no;
    // Ledger 119: the hand-off. A turn with no host work (every source already pinned: the driver's
    // bounce path, or a Host replica) is complete here; otherwise the preparer fills the slab, or this
    // thread does when the pipeline is off (NINFER_UPLOAD_PREPARE=0). Capture does NOT move the fill
    // back to this thread: the preparer names no stream, so a capture cannot see it - and an inline
    // fill here would run CopyPool at the same time as the worker, which is one pool, not two.
    if (turn->copies.empty() && turn->reads.empty()) {
        std::lock_guard<std::mutex> guard(turn->mutex);
        turn->done = true;
    } else if (impl_->stage_enabled) {
        // Ledger 305: only a turn the preparer actually fills is asynchronous. The gate word is
        // assigned here, after "has host work" is known, so a pinned turn never parks the copies.
        if (impl_->upload_async && !impl_->capture_active) {
            turn->gate_index = turn->slab;
            turn->gate_gen   = static_cast<std::uint32_t>(++impl_->async_gen);
            turn->async_turn = true;
        }
        impl_->stage_submit(turn);
    } else {
        impl_->stage_turn(*turn);
        std::lock_guard<std::mutex> guard(turn->mutex);
        turn->done = true;
    }
    if (std::getenv("NINFER_UPLOAD_TIMING") != nullptr) {
        static std::uint64_t calls = 0;
        static double seg_acc[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        static double collect_acc = 0.0, bytes_acc = 0.0;
        static std::uint64_t seen_push = 0;
        const auto ms = [](auto from, auto to) {
            return std::chrono::duration<double, std::milli>(to - from).count();
        };
        seg_acc[0] += ms(timing_begin, seg_pick);
        seg_acc[1] += ms(seg_pick, seg_cover);
        seg_acc[2] += ms(seg_cover, seg_one);
        seg_acc[3] += ms(seg_one, seg_drop);
        seg_acc[4] += ms(seg_drop, seg_run);
        seg_acc[5] += ms(seg_run, seg_merge);
        collect_acc += ms(timing_begin, collect_begin);
        bytes_acc += static_cast<double>(turn_bytes);
        const auto push_now = impl_->stat_push;
        const auto push_delta = push_now - seen_push;
        seen_push = push_now;
        if (++calls % 40 == 0) {
            // "per pick", not "per layer": `calls` only advances when a turn actually takes keys, so
            // dividing by 40 is the same normalisation the one-thread form used (`(of 40 layers)`).
            std::fprintf(stderr,
                         "[upload] collect=%.3fms/call (pick=%.3f cover=%.3f one=%.3f drop=%.3f "
                         "run=%.3f merge=%.3f) ops=%.1f mb=%.2f per uploading call (x40 window)\n",
                         collect_acc / 40.0, seg_acc[0] / 40.0, seg_acc[1] / 40.0, seg_acc[2] / 40.0,
                         seg_acc[3] / 40.0, seg_acc[4] / 40.0, seg_acc[5] / 40.0,
                         static_cast<double>(push_delta) / 40.0, bytes_acc / 40.0 / 1048576.0);
            std::fflush(stderr);
            for (double& value : seg_acc) { value = 0.0; }
            collect_acc = 0.0;
            bytes_acc   = 0.0;
        }
    }
    impl_->stage_inflight.push_back(std::move(turn));
    return 1;
}

std::uint32_t ExpertCache::submit_upload_turn(cudaStream_t stream) {
    if (impl_->stage_inflight.empty()) { return 0; }
    auto staged_turn = impl_->stage_inflight.front();
    impl_->stage_inflight.pop_front();
    if (!staged_turn || staged_turn->picked == 0) { return 0; }
    // Ledger 119: the ordering rule, and the only host wait this leg takes. It names exactly the
    // blocks the copy list below reads; a block the turn did not fill is not waited for, and nothing
    // outside this turn's slab can delay the DMA. A failed block throws here, so no op is issued over
    // a hole - the same class of defect as item 118's layer-10 invalid route id.
    // Ledger 268 probe: how much of the layer's host gap is this wait (the fill producer's blocks).
    // Off unless asked; three other candidates were already excluded by measurement.
    static const bool wait_split_probe = std::getenv("NINFER_WAIT_SPLIT") != nullptr;
    if (staged_turn->async_turn) {
        // Ledger 305: the slab may still be filling. Nothing is waited for here: the copy engine is
        // told to wait for the turn's read-done event below, and the host moves on to the next layer.
        // A turn that already failed is the one thing that must not be issued over - its ops would
        // read a hole - and a failure that lands after this point is sticky: the next prepare rethrows.
        std::lock_guard<std::mutex> guard(staged_turn->mutex);
        if (staged_turn->done && !staged_turn->failure.empty()) {
            const std::string failed = staged_turn->failure;
            impl_->note_async_failure(failed);
            throw std::runtime_error(failed);
        }
    } else if (wait_split_probe) {
        const auto wait_t0 = std::chrono::steady_clock::now();
        impl_->stage_wait_blocks(*staged_turn);
        static std::atomic<std::uint64_t> wait_us{0}, wait_n{0};
        wait_us.fetch_add(static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - wait_t0).count()));
        const auto count = wait_n.fetch_add(1, std::memory_order_relaxed) + 1;
        if (count % 128 == 0) {
            std::fprintf(stderr, "[wait-blocks] n=%llu us/call=%.1f total=%.1f ms\n",
                         static_cast<unsigned long long>(count),
                         double(wait_us.load()) / double(count),
                         double(wait_us.load()) / 1000.0);
            std::fflush(stderr);
        }
    } else {
        impl_->stage_wait_blocks(*staged_turn);
    }
    const std::size_t slab = staged_turn->slab;
    auto& batch = staged_turn->ops;
    const std::size_t staged = staged_turn->picked;
    const std::uint64_t turn_bytes = staged_turn->bytes;
    if (staged == 0) { return 0; }
    const bool server_upload = ninfer_upload_server_active();
    cudaStream_t copies = stream;
    const auto submit_begin = std::chrono::steady_clock::now();
    if (server_upload) {
        // The upload thread may only touch host memory while the graph is parked on its doorbells.
        // Wait out the staging preparer on the host, build the mapped descriptor list, and hand the
        // turn to the resident upload server kernel. No CUDA API call is made on this thread.
        for (;;) {
            bool done = false;
            {
                std::lock_guard<std::mutex> guard(staged_turn->mutex);
                done = staged_turn->done;
            }
            if (done) { break; }
            std::this_thread::yield();
        }
        {
            std::lock_guard<std::mutex> guard(staged_turn->mutex);
            if (!staged_turn->failure.empty()) {
                const std::string failed = staged_turn->failure;
                impl_->note_async_failure(failed);
                throw std::runtime_error(failed);
            }
        }
        if (batch.size() > impl_->upload_batch || slab >= impl_->upload_turns) {
            throw std::runtime_error("expert cache: upload-server descriptor capacity exceeded");
        }
        const auto stage_base = reinterpret_cast<std::uintptr_t>(impl_->staging->data());
        const auto stage_end  = stage_base + impl_->staging->size();
        const auto slab_end   = stage_base + (slab + 1) * impl_->staging_slab_bytes;
        auto* ops = impl_->upload_copy_ops_host + slab * impl_->upload_batch;
        for (std::size_t i = 0; i < batch.size(); ++i) {
            const auto& op     = batch[i];
            const auto source  = reinterpret_cast<std::uintptr_t>(op.source);
            std::uintptr_t device_source = 0;
            if (source >= stage_base && source <= stage_end &&
                op.bytes <= stage_end - source) {
                device_source = reinterpret_cast<std::uintptr_t>(impl_->staging_device) +
                                (source - stage_base);
            } else {
                const auto target = stage_base + op.staging_offset;
                if (op.staging_offset < slab * impl_->staging_slab_bytes ||
                    target < stage_base || target + op.bytes > slab_end) {
                    throw std::runtime_error(
                        "expert cache: upload-server staging slice does not hold the source");
                }
                std::memcpy(reinterpret_cast<void*>(target), op.source, op.bytes);
                device_source = reinterpret_cast<std::uintptr_t>(impl_->staging_device) +
                                op.staging_offset;
            }
            ops[i].destination =
                static_cast<unsigned long long>(reinterpret_cast<std::uintptr_t>(op.destination));
            ops[i].source = static_cast<unsigned long long>(device_source);
            ops[i].bytes  = static_cast<unsigned long long>(op.bytes);
        }
        const auto status = ninfer_upload_server_request(
            impl_->upload_copy_ops_device + slab * impl_->upload_batch,
            static_cast<int>(batch.size()));
        if (status != cudaSuccess) { throw std::runtime_error(cudaGetErrorString(status)); }
        ++impl_->stat_submits;
        if (staged_turn->arena_token != 0) {
            if (impl_->arena_source != nullptr) {
                const_cast<ExpertArenaSource*>(impl_->arena_source)
                    ->release_leases(staged_turn->arena_token);
            }
            staged_turn->arena_token = 0;
            if (staged_turn->arena_lease) { staged_turn->arena_lease->token = 0; }
        }
        staged_turn->slots.clear();
        impl_->slab_trace[slab].stage = "submitted";
        impl_->slab_trace[slab].bytes = static_cast<std::size_t>(turn_bytes);
    } else {
    // task93: take ownership of the picked turn's lease token from its StageTurn guard. From here
    // until the token is installed in the per-slab table below, any throw drains the copy stream and
    // releases the token (the StageTurn guard would release too early if copies had been issued).
    Impl::LeaseReleaseGuard lease_guard{impl_.get(), staged_turn->arena_token, nullptr,
                                        staged_turn->arena_token != 0};
    if (staged_turn->arena_lease) { staged_turn->arena_lease->token = 0; }
    // ledger 103: the copies leave the consumer stream here. `copies` is the uploader's own stream in
    // the normal case and the caller's stream when the caller is capturing a graph (see copies_for).
    //
    // The wait below is the one dependency the two streams need that the FIFO used to give for free:
    // these copies write into pool slots, and the compute stream may still be reading them (the
    // previous layer's routed GEMM reads exactly the slots this layer refills - the pool holds ~10%
    // of a layer's experts, so most destinations change hands every layer). It is a wait on the copy
    // stream and it names one event, so it costs the host nothing and it covers everything the
    // single stream covered: any compute work enqueued before this turn's copies.
    copies = impl_->copies_for(stream);
    lease_guard.copies = copies;
    if (copies != stream && !batch.empty()) {
        if (Impl::event_at(impl_->consumer_event)) {
            (void)cudaEventRecord(impl_->consumer_event, stream);
            (void)cudaStreamWaitEvent(copies, impl_->consumer_event, 0);
        }
    }
    // Ledger 305: the read-done gate. A turn the preparer is still filling has no bytes in its slab
    // yet, so the copies wait for its event instead of the host waiting for the fill.
    if (staged_turn->async_turn && impl_->async_flags_device != 0) {
        const CUresult gate_rc = cuStreamWaitValue32(
            reinterpret_cast<CUstream>(copies),
            impl_->async_flags_device +
                static_cast<CUdeviceptr>(staged_turn->gate_index * sizeof(std::uint32_t)),
            static_cast<cuuint32_t>(staged_turn->gate_gen), CU_STREAM_WAIT_VALUE_GEQ);
        if (gate_rc != CUDA_SUCCESS) {
            // A gate the driver refused would issue the copies against a slab nobody filled, which is
            // silent wrong expert bytes rather than a slow path - fail where it happens.
            throw std::runtime_error(std::string("expert cache: the async upload gate was refused (") +
                                     std::to_string(static_cast<int>(gate_rc)) + ")");
        }
        if (std::getenv("NINFER_ASYNC_TRACE") != nullptr) {
            std::fprintf(stderr, "[atr] gate idx=%zu gen=%u rc=%d\n", staged_turn->gate_index,
                         static_cast<unsigned>(staged_turn->gate_gen),
                         static_cast<int>(gate_rc));
            std::fflush(stderr);
        }
    }
    // port (sm_89): the batch these were collected into is one submission instead of one per
    // slice. The copies are independent by construction - a slot, a source and a direction each -
    // so the batch's unspecified internal order changes nothing, and the kernel that reads them is
    // ordered after the whole batch by the turn event recorded below.
    if (!batch.empty()) {
        bool submitted = false;
        // Q52: the batch form is one submission, but a submission is not free. At the shape the
        // split path actually has (2.8 slices a layer after the span merge), three interleaved
        // rounds at 8 GiB measured batch 0.158/0.161/0.159 ms ens against per-slice
        // 0.154/0.151/0.151 - the batch API costs 4-5% for copies this small. The criterion is
        // "ops per layer <= 3", and 2.8 already meets it; the batch is therefore opt-in for the
        // case where the slice count grows, not the default.
        // port (sm_89): the form is a decision about THIS turn's shape, not a build default, because
        // expert images differ per model: a 35B artifact packed 2.8 ops a turn measured the batch API
        // 4-5% worse, while this one carries 5.9 ops of 0.65 MB and measures 1.3-1.7 ms of ensure with
        // the batch against 2.0-2.8 per-op. The rule is the op count the turn actually has, so a model
        // with few large experts keeps the per-op form and a model with many small ones takes the
        // batch. NINFER_UPLOAD_SINGLE_SUBMIT=0/1 overrides either way for an A/B.
        const bool batch_submit = [&] {
            const char* value = std::getenv("NINFER_UPLOAD_SINGLE_SUBMIT");
            if (value != nullptr) { return value[0] != '0'; }
            return batch.size() >= 4;
        }();
        // port (sm_89): one submission a turn, on the uploader's own stream when it has one. The
        // batch form stays a decision about this turn's shape (see the rule below); what changed in
        // ledger 103 is only which stream carries it.
        if (batch.size() > 1 && batch_submit) {
            auto& destinations = impl_->upload_destinations;
            auto& sources      = impl_->upload_sources;
            auto& sizes        = impl_->upload_sizes;
            destinations.clear();
            sources.clear();
            sizes.clear();
            for (const auto& op : batch) {
                destinations.push_back(op.destination);
                sources.push_back(op.source);
                sizes.push_back(op.bytes);
            }
            cudaMemcpyAttributes attributes{};
            attributes.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
            attributes.flags          = cudaMemcpyFlagPreferOverlapWithCompute;
            std::size_t attribute_index = 0;
            const auto status           = cudaMemcpyBatchAsync(
                destinations.data(), sources.data(), sizes.data(), batch.size(), &attributes,
                &attribute_index, 1, copies);
            submitted = status == cudaSuccess;
            if (submitted) {
                ++impl_->stat_submits;
            } else if (status != cudaErrorNotSupported && status != cudaErrorInvalidValue) {
                throw std::runtime_error(cudaGetErrorString(status));
            }
        }
        if (!submitted) {
            for (const auto& op : batch) {
                const auto status =
                    core::copy_bytes_status(op.destination, op.source, op.bytes,
                                            core::TransferDirection::HostToDevice, copies);
                if (status != cudaSuccess) { throw std::runtime_error(cudaGetErrorString(status)); }
                ++impl_->stat_submits;
            }
        }
    }
    // port (sm_89): the whole turn shares one slab, so it needs one event rather than one per slot,
    // and the event belongs to the SLAB. The turn that waits on it is the one `upload_turns` later,
    // and what it covers is the copies that read this slab - they are on the copy stream, so the
    // event is recorded there (ledger 103; before this the event named the compute stream and
    // therefore also covered that stream's queued GEMM, which is the host wait this step removes).
    if (!staged_turn->slots.empty() && !impl_->device_gated_copies) {
        auto& event = impl_->staging_slab_event[slab];
        if (Impl::event_at(event)) {
            (void)cudaEventRecord(event, copies);
            impl_->staging_slab_armed[slab] = 1;
        }
    }
    staged_turn->slots.clear();
    // ledger 104: the slab is now carrying copies the host is not waiting for, so its state is what
    // the watchdog prints when something stops landing.
    impl_->slab_trace[slab].stage = "submitted";
    impl_->slab_trace[slab].bytes = static_cast<std::size_t>(turn_bytes);
    // ledger 103: the consumer's side of the turn. One event per turn in flight, recorded on the copy
    // stream; the caller's stream waits on it, so the GEMM that reads these bytes is ordered after
    // them without a host synchronise. NINFER_UPLOAD_TURNS events are enough because the host can be
    // at most that many turns ahead of the copies it has submitted (each turn takes the next slab).
    if (copies != stream && !batch.empty()) {
        auto& turn = impl_->turn_event[slab];
        if (Impl::event_at(turn)) {
            (void)cudaEventRecord(turn, copies);
            impl_->turn_event_armed[slab] = 1;
            (void)cudaStreamWaitEvent(stream, turn, 0);
            impl_->last_turn_event       = slab;
            impl_->last_turn_event_armed = true;
            // ledger 104: the arena's in-flight marks may only be cleared once this event lands; the
            // bit is what wait_for_progress() queries instead of blocking on the event.
            impl_->turn_pending_bits = static_cast<std::uint32_t>(impl_->turn_pending_bits |
                                                                  (1u << slab));
        }
    }
    // task93: hand the token to the per-slab owner table only once the turn event that covers the
    // DMA has been recorded and its pending bit is set. wait_for_progress() releases that token when
    // it queries the event complete; the pick path also releases it when the slab is reused after a
    // staging-event wait. If the pending bit is absent (defensive: capture/single-stream), the guard
    // stays active, drains the copies at scope exit and releases the token.
    if (staged_turn->arena_token != 0 && !batch.empty() &&
        impl_->turn_lease_token[slab] == 0 &&
        (impl_->turn_pending_bits & (1u << slab)) != 0) {
        impl_->turn_lease_token[slab] = staged_turn->arena_token;
        staged_turn->arena_token = 0;
        lease_guard.active = false;
    }
    }
    ++impl_->staging_turn;
    // Ledger 119: the publish. Only now - the copies are on the copy stream and the consumer stream
    // is ordered after them - does an expert count as resident. `offset()` and the Device tables are
    // read by the step thread immediately after this call, and every entry named here has its bytes
    // either DMA'd by an op issued above or already in the pool from an op issued here.
    for (std::size_t i = 0; i < staged_turn->publish.size(); ++i) {
        const auto& key = staged_turn->publish[i];
        // P3q: the pick addressed this key at `publish_slots[i]`. If the slot table moved since (the
        // next layer's install re-seats a set, and a seat that leaves frees its slot), the bytes this
        // turn copied are at the OLD address, so publishing ready would hand the layer a slot that
        // holds another expert's image - silent wrong weights. Leave the key unready instead: the
        // demand front re-picks it, and that pick is later in this same stream order, so its bytes are
        // the last ones to land.
        const auto slot_now = impl_->slot_of[key.bank][key.expert];
        if (slot_now == kAbsentSlot || slot_now != staged_turn->publish_slots[i]) {
            ++impl_->stat_stale_publishes;
            impl_->entries[impl_->index(key)].queued = false;
            continue;
        }
        auto& published        = impl_->entries[impl_->index(key)];
        published.ready        = true;
        published.queued       = false;
        published.last_use     = ++impl_->epoch;
        ++impl_->uploads;
    }
    staged_turn->publish.clear();
    staged_turn->publish_slots.clear();
    // P3q probe: a non-zero count here is the pumped arm's failure mode, refused instead of silent.
    if (impl_->stat_stale_publishes != 0 && std::getenv("NINFER_UPLOAD_TIMING") != nullptr) {
        static std::uint64_t seen_stale = 0;
        if (impl_->stat_stale_publishes - seen_stale >= 32) {
            seen_stale = impl_->stat_stale_publishes;
            std::fprintf(stderr, "[upload] stale_publishes=%llu (picked address moved before submit)\n",
                         static_cast<unsigned long long>(seen_stale));
            std::fflush(stderr);
        }
    }
    // A/B switch: NINFER_STAGING_SYNC=1 restores the per-turn barrier the ring replaces, so the two
    // can be measured in one session against the same binary. Across sessions this box's decode rate
    // moves by more than the difference being measured.
    if (!server_upload && std::getenv("NINFER_STAGING_SYNC") != nullptr) {
        const auto copy_settled = cudaStreamSynchronize(copies);
        const auto settled      = cudaStreamSynchronize(stream);
        if (copy_settled != cudaSuccess) { throw std::runtime_error(cudaGetErrorString(copy_settled)); }
        if (settled != cudaSuccess) { throw std::runtime_error(cudaGetErrorString(settled)); }
    }
    // Ledger 119: what the preparer took off this thread, and the SSD quarter of it. `wait` is the
    // promise the step thread actually blocked on; `copy` and `ssd` are the preparer's own rates, and
    // they are the numbers that say the two legs now overlap instead of adding up.
    if (std::getenv("NINFER_UPLOAD_TIMING") != nullptr) {
        const auto timing_end = std::chrono::steady_clock::now();
        static std::uint64_t calls     = 0;
        static std::uint64_t seen_copy = 0, seen_ssd = 0, seen_turns = 0;
        static double seen_copy_s = 0.0, seen_ssd_s = 0.0, seen_wait_s = 0.0;
        static double submit_acc = 0.0;
        submit_acc += std::chrono::duration<double, std::milli>(timing_end - submit_begin).count();
        const auto copy_b   = impl_->stat_stage_copy_bytes;
        const auto ssd_b    = impl_->stat_stage_ssd_bytes;
        const auto turns_n  = impl_->stat_stage_turns;
        const auto copy_s   = impl_->stat_stage_copy_seconds;
        const auto ssd_s    = impl_->stat_stage_ssd_seconds;
        const auto wait_s   = impl_->stat_stage_wait_seconds;
        const auto d_copy   = copy_b - seen_copy;
        const auto d_ssd    = ssd_b - seen_ssd;
        const auto d_turns  = turns_n - seen_turns;
        const auto d_copy_s = copy_s - seen_copy_s;
        const auto d_ssd_s  = ssd_s - seen_ssd_s;
        const auto d_wait_s = wait_s - seen_wait_s;
        seen_copy  = copy_b;
        seen_ssd   = ssd_b;
        seen_turns = turns_n;
        seen_copy_s = copy_s;
        seen_ssd_s  = ssd_s;
        seen_wait_s = wait_s;
        if (++calls % 40 == 0) {
            const double turns_d = static_cast<double>(d_turns > 0 ? d_turns : 0);
            std::fprintf(stderr,
                         "[upload] submit=%.3fms/call submits=%llu | preparer turns=%.0f "
                         "wait=%.3fms/turn copy=%.2fms/turn (%.2fGB/s) ssd=%.2fms/turn (%.2fGB/s, "
                         "%.2fMB/turn)\n",
                         submit_acc / 40.0,
                         static_cast<unsigned long long>(impl_->stat_submits),
                         turns_d, turns_d > 0.0 ? d_wait_s * 1000.0 / turns_d : 0.0,
                         turns_d > 0.0 ? d_copy_s * 1000.0 / turns_d : 0.0,
                         d_copy_s > 0.0 ? static_cast<double>(d_copy) / d_copy_s / 1e9 : 0.0,
                         turns_d > 0.0 ? d_ssd_s * 1000.0 / turns_d : 0.0,
                         d_ssd_s > 0.0 ? static_cast<double>(d_ssd) / d_ssd_s / 1e9 : 0.0,
                         turns_d > 0.0 ? static_cast<double>(d_ssd) / turns_d / 1048576.0 : 0.0);
            std::fprintf(stderr,
                         "[upload] raw this-call: batch=%zu push_total=%llu mb=%.2f staged=%zu "
                         "copy_jobs=%zu reads=%zu\n",
                         batch.size(), static_cast<unsigned long long>(impl_->stat_push),
                         static_cast<double>(turn_bytes) / 1048576.0, staged,
                         staged_turn->copies.size(), staged_turn->reads.size());
            std::fflush(stderr);
            submit_acc = 0.0;
        }
    }
    return staged;
}

void ExpertCache::wait_for_progress(cudaStream_t stream) {
    // port (sm_89): the caller's report says this is where a fully covered split layer spends its
    // time, and the body below says it should be a no-op when nothing is missing. Those two cannot
    // both be true, so the round count and the staged count are published: a layer that uploads
    // nothing must report rounds=1 staged=0, and a layer that does not is the answer.
    //
    // V10-85: this call is the streaming leg's Host -> Device half - everything between the layer's
    // prepare() and its GEMM - so it is timed unconditionally into the process-wide counter that the
    // capacity bet prices a per-layer fill with (core/expert_stage_stats.h). The two clocks are all it
    // costs; the NINFER_UPLOAD_TIMING block below is the old per-window log, unchanged.
    const bool timing    = std::getenv("NINFER_UPLOAD_TIMING") != nullptr;
    const auto begin     = std::chrono::steady_clock::now();
    const bool server_upload_now = ninfer_upload_server_active();
    std::uint64_t rounds = 0;
    std::uint64_t staged_total = 0;
    const std::uint64_t bytes_before = ninfer::core::expert_stage_stats().upload_bytes;
    while (true) {
        const auto state = progress(stream);
        ++rounds;
        staged_total += state.submitted_batches;
        if (state.required_published) { break; }
    }
    // Ledger 128: `submit_upload_turn` orders each turn's DMA on the stream it was handed. A turn the
    // planner pumped was handed the planner's stream, so this consumer would otherwise read the pool
    // without any ordering behind those bytes - which showed up as a different token, not as a crash.
    // Re-ordering every still-pending turn here costs one wait per turn and is free once it landed.
    if (!impl_->capture_active && !server_upload_now) {
        cudaStream_t consumer = stream != nullptr ? stream : impl_->upload_stream;
        for (std::size_t i = 0; i < impl_->upload_turns; ++i) {
            if ((impl_->turn_pending_bits & (1u << i)) == 0) { continue; }
            if (impl_->turn_event[i] == nullptr) { continue; }
            (void)cudaStreamWaitEvent(consumer, impl_->turn_event[i], 0);
        }
    }
    // ledger 103: the copies are on their own stream now, so the compute stream's queue no longer
    // implies they landed. ledger 104: the host no longer waits for the tail here either - the
    // consumer stream already carries a `cudaStreamWaitEvent` on every turn's completion event, so the
    // GEMM that reads the bytes is ordered after them without the host. What still needs "landed" is
    // each ring feed's arena lease: task-94 releases its token when the event covering that feed's
    // DMAs lands (the ring loop below), never by clearing a shared in-flight set. That is a QUERY,
    // not a wait: an event that has not landed keeps its leases for another layer.
    std::uint32_t pending = 0;
    if (server_upload_now) {
        // The uploading host thread must make no CUDA call at all while the upload server is
        // feeding the graph: on WDDM a driver submission can park behind the graph it is feeding.
        // Every server request acknowledged already means its copies landed, so the slab events
        // and leases from earlier turns are settled without querying or waiting.
        impl_->turn_pending_bits     = 0;
        impl_->last_turn_event_armed = false;
        impl_->release_all_slab_leases();
    } else {
    // A/B switch: NINFER_UPLOAD_TAIL_WAIT=1 restores the host tail wait this step removes, and settles
    // the arena right after it. The same binary then measures "the host follows the copies" against
    // "the consumer stream follows them", which is the one claim the ledger's table has to rest on.
    static const bool tail_wait = std::getenv("NINFER_UPLOAD_TAIL_WAIT") != nullptr;
    const std::size_t last_slab = impl_->last_turn_event;
    if (tail_wait) {
        if (impl_->last_turn_event_armed && last_slab < impl_->turn_event.size()) {
            impl_->slab_trace[last_slab].waiter = "host:tail";
            (void)impl_->wait_for_event(impl_->turn_event[last_slab], "host:tail", last_slab);
            impl_->slab_trace[last_slab].waiter = "-";
            impl_->slab_trace[last_slab].stage  = "landed";
            // task93: every earlier turn is on the same copy stream, so waiting the last one means
            // all upload leases have landed; release them per slab token, not by clearing a global.
            impl_->release_all_slab_leases();
        }
    } else {
        for (std::size_t i = 0; i < impl_->upload_turns; ++i) {
            if ((impl_->turn_pending_bits & (1u << i)) == 0) { continue; }
            if (impl_->turn_event[i] != nullptr &&
                cudaEventQuery(impl_->turn_event[i]) == cudaSuccess) {
                impl_->slab_trace[i].stage = "landed";
                impl_->release_slab_lease(i);
                continue;
            }
            pending = static_cast<std::uint32_t>(pending | (1u << i));
        }
        // Bounded deferral: the arena's marks are cleared wholesale, so they can only be released at a
        // layer boundary where nothing is outstanding. In a workload whose arena is churning that
        // moment may not come for many layers, and the marks would pile up until a bank's stripe is
        // all in flight (which the tier refuses with "every slot is in flight"). So the deferral is
        // capped: past kSettleDeferLayers the old blocking wait is taken once, and the marks go.
        if (pending != 0 && impl_->last_turn_event_armed && last_slab < impl_->turn_event.size() &&
            impl_->settle_deferred_layers >= kSettleDeferLayers) {
            impl_->slab_trace[last_slab].waiter = "host:settle-guard";
            (void)impl_->wait_for_event(impl_->turn_event[last_slab], "host:settle-guard", last_slab);
            impl_->slab_trace[last_slab].waiter = "-";
            impl_->slab_trace[last_slab].stage  = "landed";
            impl_->release_all_slab_leases();
            pending = 0;
        }
    }
    }
    impl_->turn_pending_bits      = pending;
    impl_->last_turn_event_armed  = false;
    // Ledger 294: the ring's own events. They are recorded on the same copy stream, after the feed
    // and before the pool's upload turns, so they land first; querying them here is what keeps the
    // arena's marks until the bytes really landed. No host wait.
    std::uint32_t ring_pending = impl_->ring_pending_bits;
    for (std::size_t bit = 0; !server_upload_now && bit < impl_->ring_ready_event.size(); ++bit) {
        const std::uint32_t mask = 1U << bit;
        if ((ring_pending & mask) == 0) { continue; }
        const auto event = impl_->ring_ready_event[bit];
        if (event != nullptr && cudaEventQuery(event) == cudaSuccess) {
            ring_pending &= ~mask;
            // task-94: the event covers every DMA of that ring feed, so its arena lease token can
            // now be released - exactly this token, never a wholesale in-flight clear.
            impl_->release_ring_slot_lease(bit);
        }
    }
    impl_->ring_pending_bits = ring_pending;
    bool ring_feed_pending = false;
    for (const auto token : impl_->ring_feed_token) {
        if (token != 0) { ring_feed_pending = true; break; }
    }
    const bool settled_now = impl_->turn_pending_bits == 0 && ring_pending == 0 &&
                             impl_->stage_inflight.empty() && !ring_feed_pending;
    // Counted as CONSECUTIVE layers: one release resets the deferral, so a run whose copies usually
    // land between layers never pays the guard at all.
    if (settled_now) {
        impl_->settle_deferred_layers = 0;
    } else {
        ++impl_->settle_deferred_layers;
    }
    auto& stage = ninfer::core::expert_stage_stats();
    stage.copy_seconds +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
    // A layer counts only when the drain actually staged something: a resident layer issues the same
    // wait, stages nothing, and must not dilute a per-layer figure it never paid.
    if (staged_total != 0) { ++stage.layers; }
    impl_->last_staged = static_cast<std::uint32_t>(staged_total);
    // task93: if every pool turn/ring feed settled, no submitted upload still reads the arena; drop
    // any pool token whose event query was skipped. This is per-slab pool bookkeeping, not a global
    // in-flight clear (ring tokens are released above).
    if (settled_now) { impl_->release_all_slab_leases(); }
    // task-94: there is no wholesale arena settle here. Each ring feed's lease token was released
    // above when its own completion event landed; upload turns release their tokens per event too
    // (task-93 lease arm), so an unrelated later settle can never clear a live slot's lease.
    if (timing) {
        static std::uint64_t calls       = 0;
        static double ms                 = 0.0;
        static std::uint64_t rounds_seen = 0;
        static std::uint64_t staged_seen = 0;
        static std::uint64_t bytes_seen  = 0;
        static std::uint64_t read_before = 0;
        static double read_s_before      = 0.0;
        static std::uint64_t deferred    = 0;
        if (!settled_now) { ++deferred; }
        bytes_seen += ninfer::core::expert_stage_stats().upload_bytes - bytes_before;
        ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin)
                  .count();
        rounds_seen += rounds;
        staged_seen += staged_total;
        if (++calls % 40 == 0) {
            // ledger 104: `tail=` was the host wait for the last turn's copies; it is gone, so the
            // window reports how many of its layers had to keep the arena's marks instead.
            std::fprintf(stderr,
                         "[wait] %.3fms/layer rounds=%.1f staged=%.1f bytes=%.2fMiB/layer "
                         "settle_deferred=%llu copies_on_own_stream=%d\n",
                         ms / 40.0, static_cast<double>(rounds_seen) / 40.0,
                         static_cast<double>(staged_seen) / 40.0,
                         static_cast<double>(bytes_seen) / (40.0 * 1048576.0),
                         static_cast<unsigned long long>(deferred),
                         impl_->copy_stream != nullptr ? 1 : 0);
            deferred = 0;
            // The fill leg, same window: what the artifact read moved and how fast, so "prefill is
            // host-bound" becomes two numbers - MiB a layer and GB/s.
            {
                auto& s        = ninfer::core::expert_stage_stats();
                const auto db  = s.read_bytes - read_before;
                const auto ds  = s.read_seconds - read_s_before;
                read_before    = s.read_bytes;
                read_s_before  = s.read_seconds;
                std::fprintf(stderr,
                             "[fill] read=%.2fMiB/layer fill_ms=%.2f rate=%.2fGB/s\n",
                             static_cast<double>(db) / (40.0 * 1048576.0),
                             ds * 1000.0 / 40.0,
                             ds > 0.0 ? static_cast<double>(db) / ds / 1e9 : 0.0);
                std::fflush(stderr);
            }
            bytes_seen = 0;
            std::fflush(stderr);
            ms          = 0.0;
            rounds_seen = 0;
            staged_seen = 0;
        }
    }
}

std::uint32_t ExpertCache::last_uploaded() const noexcept { return impl_->last_staged; }

std::uint64_t ExpertCache::layout_generation() const noexcept { return impl_->layout_generation; }

std::uint64_t ExpertCache::bank_generation(std::uint32_t bank) const noexcept {
    return bank < impl_->bank_generation.size() ? impl_->bank_generation[bank] : 0;
}

ExpertCache::UploadSourceStats ExpertCache::upload_sources() const {
    UploadSourceStats stats;
    stats.arena_experts = impl_->stat_arena_experts;
    stats.arena_probes  = impl_->stat_arena_probes;
    stats.file_experts  = impl_->stat_file_experts;
    stats.read_us       = impl_->stat_read_us;
    // Ledger 110: the invariant's side of the same call. Cumulative, so a caller can difference two
    // reads into "what the last layer moved and from where".
    stats.ram_bytes = impl_->stat_ram_bytes;
    stats.ssd_bytes = impl_->stat_ssd_bytes;
    stats.ondemand  = impl_->stat_ondemand;
    return stats;
}

void ExpertCache::attach_arena(const ExpertArenaSource* arena) noexcept {
    // port (sm_89): on by default. A bank addressed in place has no arena slot, and the arena is
    // empty until the host tier fills it, so a run that never enables the host arena is unaffected.
    // Verified byte-for-byte against the reader (NINFER_ARENA_VERIFY) and through the split gate:
    // with an 8 GiB arena the generated body is identical to the artifact path
    // (64239db9317155bc) and split float PPL stays 7.765921.
    const char* value = std::getenv("NINFER_ARENA_UPLOAD");
    if (value != nullptr && *value != '\0' && std::strtol(value, nullptr, 10) == 0) { return; }
    impl_->arena_source = arena;
}

std::optional<std::uint64_t> ExpertCache::offset(ExpertCacheKey key) const {
    if (key.bank >= impl_->banks.size() || impl_->banks[key.bank].resident ||
        key.expert >= impl_->banks[key.bank].count) {
        return std::nullopt;
    }
    if (impl_->slot_of[key.bank][key.expert] == kAbsentSlot) { return std::nullopt; }
    const auto& entry = impl_->entries[impl_->index(key)];
    if (!entry.ready) { return std::nullopt; }
    return entry.offset;
}

std::uint64_t ExpertCache::used_bytes() const noexcept {
    if (!impl_->per_bank_layout) {
        std::uint64_t ready = 0;
        for (const auto& entry : impl_->entries) {
            if (entry.ready) { ++ready; }
        }
        return ready * impl_->slot_bytes;
    }
    std::uint64_t bytes = 0;
    for (std::size_t b = 0; b < impl_->banks.size(); ++b) {
        if (impl_->banks[b].resident) { continue; }
        for (std::uint32_t e = 0; e < impl_->banks[b].count; ++e) {
            if (impl_->entries[impl_->first[b] + e].ready) {
                bytes += impl_->banks[b].entry_bytes;
            }
        }
    }
    return bytes;
}
std::uint64_t ExpertCache::capacity_bytes() const noexcept { return impl_->live_bytes(); }
std::uint64_t ExpertCache::slot_bytes() const { return impl_->slot_bytes; }

std::uint32_t ExpertCache::export_slots(std::uint32_t bank, std::span<std::uint32_t> out) const {
    if (bank >= impl_->slot_of.size()) { return 0; }
    const auto& table = impl_->slot_of[bank];
    const auto count  = std::min<std::size_t>(table.size(), out.size());
    for (std::size_t i = 0; i < count; ++i) { out[i] = table[i]; }
    return static_cast<std::uint32_t>(count);
}

// C1: the region's own table. It is exactly prefetch_owners(bank) - the ring's slot -> expert word,
// kAbsentSlot for a hole - so the mirror that the fill path resolves against cannot drift from the
// table the pool places into. The placement table above is a different space (expert -> pool slot) and
// a different generation (step_generation); nothing shares either.
std::uint32_t ExpertCache::export_prefetch_owners(std::uint32_t bank,
                                                  std::span<std::uint32_t> out) const {
    const auto& owners = prefetch_owners(bank);
    const auto count   = std::min<std::size_t>(owners.size(), out.size());
    for (std::size_t i = 0; i < count; ++i) { out[i] = owners[i]; }
    return static_cast<std::uint32_t>(count);
}

// P2.2: the region's pool slots, one word per region index. The fill computes a destination from this
// table and never from the index itself: a region index and a pool slot are different spaces, and the
// only thing that may convert one into the other is the pool that reserved the slots.
std::uint32_t ExpertCache::export_prefetch_slots(std::uint32_t bank,
                                                 std::span<std::uint32_t> out) const {
    if (bank >= impl_->prefetch_slots.size()) { return 0; }
    const auto& slots = impl_->prefetch_slots[bank];
    const auto count  = std::min<std::size_t>(slots.size(), out.size());
    for (std::size_t i = 0; i < count; ++i) { out[i] = slots[i]; }
    return static_cast<std::uint32_t>(count);
}

// P2.2: apply what the Device decided. This is the host half of the fill and it takes no decision of
// its own - the expert and the region index are the caller's, in the region's space.
std::uint32_t ExpertCache::adopt_prefetch_placements(
    std::uint32_t bank, std::span<const PrefetchPlacement> placements,
    std::vector<ExpertCacheKey>& placed) {
    return impl_->adopt_prefetch(bank, placements, placed);
}

std::optional<std::uint32_t> ExpertCache::prefetch_region_slot(std::uint32_t bank,
                                                               std::uint32_t index) const noexcept {
    if (bank >= impl_->prefetch_slots.size() || index >= impl_->prefetch_slots[bank].size()) {
        return std::nullopt;
    }
    return impl_->prefetch_slots[bank][index];
}

std::optional<std::uint32_t> ExpertCache::prefetch_region_index(std::uint32_t bank,
                                                                std::uint32_t expert) const {
    const auto& owners = prefetch_owners(bank);
    for (std::size_t index = 0; index < owners.size(); ++index) {
        if (owners[index] == expert) { return static_cast<std::uint32_t>(index); }
    }
    return std::nullopt;
}

std::uint32_t ExpertCache::bank_count() const noexcept {
    return static_cast<std::uint32_t>(impl_->banks.size());
}

std::uint32_t ExpertCache::slots_per_bank() const noexcept {
    if (!impl_->per_bank_layout) {
        // One shared slot space: every bank draws from the same list and the hint was already
        // clamped to the per-bank share when the pool was built. `bank_slot_live` is only populated
        // for the per-bank layout, so the old loop returned 0 here and the runtime prefetch plan
        // read "no slots" even when a region had been carved.
        return static_cast<std::uint32_t>(
            std::min<std::uint64_t>(impl_->slot_capacity(), impl_->slots_live));
    }
    std::uint32_t widest = 0;
    for (const auto live : impl_->bank_slot_live) { widest = std::max(widest, live); }
    return widest;
}
std::uint64_t ExpertCache::resize(std::uint64_t target_bytes) { return impl_->resize(target_bytes); }
std::uint64_t ExpertCache::window_origin(std::uint32_t bank) const {
    // port (sm_89): the pool is a flat slot space, so a bank's plane bases are already absolute and
    // nothing is offset per bank. Kept so a caller that rebases a strided view keeps compiling.
    if (bank >= impl_->banks.size()) { throw std::out_of_range("expert cache bank"); }
    return 0;
}
ConstMemorySpan ExpertCache::pool() const {
    // The whole reserved range: a caller may address any slot the pool can still provide, and an
    // offset is only ever valid while resize() keeps that slot mapped.
    return {impl_->pool->data(), impl_->pool->size(), Device::cuda(impl_->ordinal)};
}
std::uint64_t ExpertCache::uploads() const noexcept { return impl_->uploads; }
std::uint64_t ExpertCache::evictions() const noexcept { return impl_->evictions; }
std::uint64_t ExpertCache::hits() const noexcept { return impl_->hits; }
std::uint64_t ExpertCache::windows() const noexcept {
    // How many whole layers the pool holds. Per-bank pricing means each bank has its own run, so
    // the answer is the number of banks that are fully backed, not a ratio of two totals.
    if (impl_->per_bank_layout) {
        std::uint64_t whole = 0;
        for (std::size_t b = 0; b < impl_->banks.size(); ++b) {
            if (impl_->banks[b].resident) { continue; }
            if (impl_->bank_slot_live[b] == impl_->banks[b].count) { ++whole; }
        }
        return whole;
    }
    return impl_->slot_capacity() != 0 ? impl_->slots_live / impl_->slot_capacity() : 0;
}
std::uint32_t ExpertCache::resident_capacity() const noexcept {
    // One conservative answer for the whole pool, so a caller that budgets every bank alike cannot
    // over-commit the narrowest one. Seats owned by the prediction region are not the hot set's:
    // the region was carved out of each bank's run, so the resident capacity is the remainder.
    if (impl_->per_bank_layout) {
        std::uint32_t narrowest = std::numeric_limits<std::uint32_t>::max();
        for (std::size_t b = 0; b < impl_->banks.size(); ++b) {
            if (impl_->banks[b].resident) { continue; }
            const auto live = impl_->bank_slot_live[b];
            const auto usable =
                live > impl_->prefetch_per_bank ? live - impl_->prefetch_per_bank : 0U;
            narrowest = std::min(narrowest, usable);
        }
        return narrowest == std::numeric_limits<std::uint32_t>::max() ? 0 : narrowest;
    }
    const auto live = static_cast<std::uint32_t>(
        std::min<std::uint64_t>(impl_->slots_live, impl_->slot_capacity()));
    return live > impl_->prefetch_per_bank ? live - impl_->prefetch_per_bank : 0U;
}

std::uint32_t ExpertCache::resident_capacity(std::uint32_t bank) const noexcept {
    // The bank's own run, not the narrowest run: per-bank pricing means one bank can be much wider
    // than the rest, and a cap meant for this bank must be read off this bank.
    if (!impl_->per_bank_layout) {
        // One shared slot space: every bank draws from the same list, and the hint was already
        // clamped to the per-bank share when the pool was built, so the live floor is a guard only.
        const auto live = static_cast<std::uint32_t>(
            std::min<std::uint64_t>(impl_->slot_capacity(), impl_->slots_live));
        return live > impl_->prefetch_per_bank ? live - impl_->prefetch_per_bank : 0U;
    }
    if (bank >= impl_->bank_slot_live.size()) { return 0; }
    const auto live = impl_->bank_slot_live[bank];
    return live > impl_->prefetch_per_bank ? live - impl_->prefetch_per_bank : 0U;
}

std::uint32_t ExpertCache::seat_count(std::uint32_t bank) const noexcept {
    // What the bank holds right now. With the window armed this moves as the step's demand does;
    // without it, it is the static run. `resident_capacity` stays the request hint, which is why the
    // two are separate numbers.
    if (impl_->layer_window && bank < impl_->win_count.size()) { return impl_->win_count[bank]; }
    if (bank >= impl_->bank_slot_live.size()) { return 0; }
    return impl_->bank_slot_live[bank];
}

std::uint64_t ExpertCache::slot_offset(std::uint32_t slot) const noexcept {
    // Address of one slot id. The ring admission path copies into `pool().data + this`, and with
    // per-bank pricing that is no longer `slot * slot_bytes`.
    return impl_->slot_address(slot);
}

std::uint64_t ExpertCache::slot_stride(std::uint32_t bank) const noexcept {
    if (!impl_->per_bank_layout || bank >= impl_->banks.size()) { return impl_->slot_bytes; }
    return impl_->bank_stride[bank];
}

std::uint64_t ExpertCache::slot_bias(std::uint32_t bank) const noexcept {
    if (!impl_->per_bank_layout || bank >= impl_->banks.size()) { return 0; }
    // Ledger 111: a windowed bank's bias follows its window, not the static run: the Device's
    // `slot*stride + bias` has to name the bytes the window actually owns.
    const auto base = impl_->layer_window && bank < impl_->win_start.size()
                          ? impl_->win_start[bank]
                          : impl_->bank_slot_base[bank];
    return impl_->slot_offset[base] - std::uint64_t{base} * impl_->bank_stride[bank];
}

std::uint64_t ExpertCache::resident_experts() const noexcept {
    std::uint64_t count = 0;
    for (std::size_t b = 0; b < impl_->banks.size(); ++b) {
        count += impl_->banks[b].resident ? impl_->banks[b].count : impl_->resident_count[b];
    }
    return count;
}

bool ExpertCache::can_hold_every_layer() const noexcept { return impl_->holds_every_layer(); }

bool ExpertCache::all_experts_resident() const noexcept {
    std::uint64_t total = 0;
    for (const auto& bank : impl_->banks) { total += bank.count; }
    return total != 0 && resident_experts() == total;
}

bool ExpertCache::window_resident(std::uint32_t bank) const noexcept {
    return bank < impl_->resident_count.size() &&
           impl_->resident_count[bank] == impl_->banks[bank].count;
}

void ExpertCache::preload_all() { impl_->preload_every_layer(); }

} // namespace ninfer
