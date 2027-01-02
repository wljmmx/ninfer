#pragma once

#include "core/expert_bank.h"
#include "core/expert_file.h"
#include "core/device.h"
#include "core/layout.h"
#include "core/weight_view.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace ninfer {

// The pool's "this expert holds no slot" marker. export_slots() writes it wherever a bank does not
// hold an expert, and anything that turns an expert id into a slot has to produce the same word, so
// the value is stated once, here, instead of in a second constant that could drift from this one.
inline constexpr std::uint32_t kAbsentSlot = std::numeric_limits<std::uint32_t>::max();

// port (sm_89): the expert cache planned on the bench line, expressed against master's
// "one 2D parent per expert" bank shape.
//
// A bank keeps `fixed` experts resident in the pool and serves the rest through a streaming
// window; uploads are batched per slot and observed without blocking the caller.
struct ExpertCacheConfig {
    std::uint64_t capacity_bytes = 0; // pool bytes, 256-aligned
    // Address-space reservation ceiling for runtime growth. 0 means "same as capacity_bytes"
    // (the historical behaviour: the pool could only shrink). When set higher, the VMM range is
    // reserved to this size at construction and only the capacity_bytes slots are mapped, so
    // resize() can grow up to the ceiling by mapping segments from the driver on demand.
    std::uint64_t capacity_limit_bytes = 0;
    std::size_t max_batch_bytes   = 32U * 1024U * 1024U;
    std::uint32_t upload_slots    = 2;
    // Q30/P6, C4: slots per bank the controller's decision asked the prediction region to carve.
    // Zero means "no region" (the default: nothing on this path stages a prediction, and a region
    // carved out of the routed working set with no consumer is a measured 30% residency loss with no
    // gain). NINFER_PREFETCH_SLOTS overrides it for an experiment; the value is still clamped by the
    // pool's own geometry below, so a caller cannot ask for more than a bank's window can hold.
    std::uint32_t prefetch_slots_per_bank = 0;

    friend bool operator==(const ExpertCacheConfig&, const ExpertCacheConfig&) = default;
};

struct ExpertMatrixSpec {
    WeightGeometry geometry;
};

struct ExpertBankSpec {
    ExpertMatrixSpec gate_up;
    ExpertMatrixSpec down;
    std::uint32_t count = 0; // experts in this bank (master stores one 2D parent each)
    bool resident       = true; // every expert already lives in the pool
};

struct ExpertBankLayout {
    std::uint32_t count          = 0;
    bool resident                = true;
    std::uint64_t payload_bytes  = 0; // codes + high + scales, no padding
    std::uint64_t entry_bytes    = 0; // 256-aligned image of one expert
    LayoutRegion codes, high, scales;
    LayoutRegion down_codes, down_high, down_scales;

    friend bool operator==(const ExpertBankLayout&, const ExpertBankLayout&) = default;
};

struct ExpertCacheRequirements {
    ExpertCacheConfig config;
    std::vector<ExpertBankLayout> banks;
    std::size_t entry_count     = 0;
    std::size_t offset_bytes    = 0;
    std::size_t max_entry_bytes = 0;

    friend bool operator==(const ExpertCacheRequirements& a, const ExpertCacheRequirements& b) {
        return a.config == b.config && a.entry_count == b.entry_count &&
               a.offset_bytes == b.offset_bytes && a.banks.size() == b.banks.size() &&
               a.max_entry_bytes == b.max_entry_bytes;
    }
};

[[nodiscard]] ExpertCacheRequirements describe_expert_cache(std::span<const ExpertBankSpec>,
                                                           const ExpertCacheConfig&);

struct ExpertCacheKey {
    std::uint32_t bank   = 0;
    std::uint32_t expert = 0;

    friend bool operator==(const ExpertCacheKey&, const ExpertCacheKey&) = default;
};

// P2.2: one placement of the prediction region, as the DEVICE decided it.
//
// `region` is an index into this bank's region (0..prefetch_slots_per_bank-1), not a pool slot: the
// device picks the ring position (its own cursor), the pool answers which bytes that position is
// (`prefetch_region_slot`). Keeping the pair in the region's space is what makes a mixed-up caller
// detectable at the adoption below instead of silently addressing another expert's slot.
struct PrefetchPlacement {
    std::uint32_t expert = 0;
    std::uint32_t region = 0;
};

// Where one expert currently lives in the pool.
struct ExpertSlot {
    ExpertCacheKey key;
    std::uint64_t offset = 0;
    bool ready           = false;
};

struct ExpertCacheProgress {
    std::size_t submitted_batches = 0;
    bool required_published       = true;
};

class ExpertCache {
public:
    // port (sm_89): when a file source is given, streaming experts are fetched from the
    // artifact into pinned staging instead of being read from a resident Host replica.
    ExpertCache(std::span<const ExpertBankSpec>, const ExpertCacheRequirements&,
                const DeviceContext&, std::span<const ExpertBankPair> views,
                std::span<const ExpertFileBank> files = {},
                const ExpertBlobReader* reader        = nullptr);
    ~ExpertCache();
    ExpertCache(const ExpertCache&)            = delete;
    ExpertCache& operator=(const ExpertCache&) = delete;

// Declares the experts the next layer needs; they are uploaded by progress(). `stream` is the
// stream the consumer runs on: uploads queued there are ordered before the kernels that read them,
// so no device-wide synchronisation is needed.
// `same_stream_copies` keeps each turn's DMAs on `stream` instead of handing them to the shared
// copy stream. It is for callers whose stream is already a dedicated transfer stream (the seat
// upload service): there is no compute FIFO to bypass, and avoiding the consumer/turn event pair
// keeps the upload thread from blocking on cross-stream ordering while a captured graph spins on
// its doorbell. Ordinary layers keep the default copy stream for compute/transfer overlap.
void prepare(std::span<const ExpertCacheKey> required, cudaStream_t stream = nullptr,
             bool same_stream_copies = false, bool device_gated_copies = false);
    // P3p: the prediction hook's own upload. Same picks/staging/submission as `prepare`, but it never
    // rewrites the live `required` vector - that vector is what `progress()` answers
    // `required_published` from, so a prefetch replacing it would let the layer still in flight
    // return from its wait before its own bytes landed (the pumped arm's wrong token).
    void prefetch(std::span<const ExpertCacheKey> keys, cudaStream_t stream = nullptr);

    // Names the experts of one bank the pool should hold. Experts not listed are treated as
    // absent: prepare() skips them and offset() reports nullopt, which lets the caller mask them
    // out of the GPU job and hand them to the host tier. At most resident_capacity() experts are
    // honoured; the rest are dropped from the end of the list.
    // port (sm_89): restricts a bank to `experts` and returns whether that changed the set. Experts
    // that stay resident keep their slot, so a caller only republishes its offset table when this
    // returns true. The rest of the bank streams in again on their next use.
    // port (sm_89): A1. `hot_count` is how many of the leading entries are the hot set; the rest are
    // the spill ring and are reported separately, because the two segments have different lifetimes:
    // the hot segment may only move at an epoch boundary, the ring moves every step. With the default
    // (all entries hot) the two counters move together, i.e. exactly the previous behaviour.
    bool set_resident_experts(std::uint32_t bank, std::span<const std::uint32_t> experts,
                              std::uint32_t hot_count = UINT32_MAX);

    // Ledger 111: the runs one step is about to install. With NINFER_EXPERT_LAYER_WINDOW a bank's
    // seats are a window inside its stride class, and growing a window takes ids from class-mates -
    // which evicts them. The banks named here are never taken from, because their tables are live on
    // the stream while this step installs the next run. A no-op without the switch.
    void begin_step(std::span<const std::uint32_t> runs);

    // Q20: the Device chose an expert and a ring slot; the host has already copied the bytes. This
    // adopts that pair as residency without assigning a slot of its own and without queueing an
    // upload. A slot previously owned by another expert is released to the shared free list, so a
    // ring that rotates every layer does not leak. Returns false when the pair cannot be represented
    // (out of range, or the slot belongs to the prediction region).
    bool adopt_resident_slot(std::uint32_t bank, std::uint32_t expert, std::uint32_t slot);

    // Q20: a fixed-S ring per bank, taken out of the shared free list once. The ring slots have
    // stable ids, which is what lets the Device name a destination without the host choosing it.
    // Without this reservation, "ring slot 3" is just a position in a list and its address belongs
    // to whichever expert the allocator put there.
    void configure_ring(std::uint32_t bank, std::uint32_t slots);
    [[nodiscard]] std::uint32_t ring_slot_count(std::uint32_t bank) const noexcept;
    [[nodiscard]] std::optional<std::uint32_t> ring_slot(std::uint32_t bank,
                                                         std::uint32_t index) const noexcept;

    // Ledger 294: the independent VRAM ring's geometry (NINFER_RING2). This is a *second* byte space
    // with the pool's shape, not the pool: `ring_base() + ring_offset(layer, bank, expert)` names one
    // expert's entry image, and the three plane bases inside that image are `ring_base()` plus the
    // bank's own codes/high/scales offsets (`ExpertRingSource`). These accessors are what a caller
    // needs to build that view; they forward to the geometry the probe filled and copy no logic.
    //
    // `bank_in_layer` is 0/1/2 (gate, up, down), so the pool's bank id is `layer_index * 3 +
    // bank_in_layer`. A pair with no run in the ring (including any call while the ring is not
    // allocated) throws std::out_of_range: the ring holds a complement, never a resident expert, and
    // `ring_offset` refuses an expert the ring does not hold rather than wrap to another row.
    [[nodiscard]] bool ring_ready() const noexcept;
    [[nodiscard]] void* ring_base() const noexcept;
    [[nodiscard]] std::uint64_t ring_pitch(std::uint32_t layer_index,
                                           std::uint32_t bank_in_layer) const;
    [[nodiscard]] std::uint64_t ring_prefix(std::uint32_t layer_index,
                                            std::uint32_t bank_in_layer) const;
    [[nodiscard]] std::uint64_t ring_offset(std::uint32_t layer_index, std::uint32_t bank_in_layer,
                                            std::uint32_t expert) const;
    // Ledger 294/295: one consumer-side table, filled from the same geometry as `ring_offset`: the
    // ring's byte offset for every expert the last feed of this (layer, bank) actually wrote,
    // `kExpertRingAbsent` for the rest. The table is OWNED BY THE CACHE: it is allocated once when
    // the ring is (512 entries a bank) and this call only rewrites its host mirror and queues the
    // 4 KiB H2D on the ring's copy stream. It neither allocates nor frees, and it never waits.
    // The returned pointer is stable for the cache's life.
    [[nodiscard]] const std::uint64_t* fill_ring_offsets(std::uint32_t layer_index,
                                                        std::uint32_t bank_in_layer,
                                                        cudaStream_t compute_stream);
    // Bytes of the whole two-layer ring (0 when it was never allocated). Diagnostics/storage span.
    [[nodiscard]] std::uint64_t ring_bytes() const noexcept;

    // Ledger 294/295: fill one layer's ring half `layer_index & 1` with the experts the layer is
    // MISSING. `required` is the caller's own upload list for this layer (the keys it hands
    // prepare()), and a key is moved only when the pool does not already hold it and it lies above
    // the resident prefix. The feed is ASYNCHRONOUS: the copies are queued on the ring's copy
    // stream (which first waits for `compute_stream`'s tail, so the half a layer is about to
    // overwrite is no longer being read), an event orders the consumer after them, and the host
    // returns without a cudaStreamSynchronize. The rows it wrote are the only ones
    // fill_ring_offsets() publishes for this layer.
    void ring_feed_layer(std::uint32_t layer_index, std::span<const ExpertCacheKey> required, cudaStream_t compute_stream, bool complement_only);
    // V13 P3: the Strata shape - feed `layer_index`'s complement ahead of it (during the previous
    // layer's GEMM) and let the pump queue the DMAs off the layer thread. `ring_wait_ready` consumes
    // the pending layer; `ring_layers()` bounds the ahead index.
    void ring_feed_layer_async(std::uint32_t layer_index, cudaStream_t compute_stream);
    [[nodiscard]] std::uint32_t ring_layers() const noexcept;
    // V13 P3f: which layers this generation's complement feed already covered, and the mark the
    // model's layer pass leaves. Kept on the cache, not on ExpertStream: the model owns several
    // streams, each kept its own bitmap, so every layer was fed twice (2 x 26.9 GiB at 4K).
    [[nodiscard]] bool ring_layer_fed(std::uint32_t layer_index) const;
    void mark_ring_layer_fed(std::uint32_t layer_index);
    // Ledger 294: close one layer's ring update. Records one event after every feed/table copy of
    // this layer on the copy stream and makes `compute_stream` wait on it once, at the layer's
    // batch boundary. No host wait. A no-op when this layer queued no ring work.
    void ring_wait_ready(std::uint32_t layer_index, cudaStream_t compute_stream);

    // A1: the two generations, split. `hot_generation` moves only when the hot segment's membership
    // does; `step_generation` moves whenever the whole set does. A publisher that keeps its Device
    // tables in two segments compares each against its own counter, which is what lets an
    // epoch-boundary hot re-placement coexist with a per-step ring delta.
    [[nodiscard]] std::uint64_t hot_generation(std::uint32_t bank) const noexcept;
    [[nodiscard]] std::uint64_t step_generation(std::uint32_t bank) const noexcept;
    // A1: the third segment - the prediction region, if one was carved. It moves on a placement, not
    // on a residency decision, and it must not invalidate either of the other two.
    [[nodiscard]] std::uint64_t prefetch_generation(std::uint32_t bank) const noexcept;
    // The region's experts in ring order, with holes (kAbsentSlot) where a slot has been reused but
    // the publisher has not rewritten it. The publisher walks this and skips the holes.
    [[nodiscard]] const std::vector<std::uint32_t>& prefetch_owners(std::uint32_t bank) const;

    // port (sm_89): Q30/P6. Places experts the pool does NOT already hold into a per-bank ring of
    // reserved slots and returns the keys that need an upload. Experts already resident are ignored:
    // a prediction that is already there is not a prediction, and the delta is what sizes the region.
    std::uint32_t set_prefetch_experts(std::uint32_t bank, std::span<const std::uint32_t> experts,
                                       std::vector<ExpertCacheKey>& placed);
    // P2.2: the same placement, with the two decisions the host used to take - WHICH experts and
    // WHICH region slot - already made on the Device (ops::moe_prefetch_select). The host only
    // applies: it records the pair the Device names and returns the keys whose bytes still have to
    // move, because the pool's tables stay host-authoritative and every publication reads them.
    //
    // The region index is validated here, against this bank's own region: an index outside
    // `prefetch_slots_per_bank`, or one that does not name a region slot of THIS bank, throws with
    // both numbers. That is the fail-loud rule for the two slot spaces - a Device that handed back a
    // pool slot where a region index was expected must stop the run, not address another expert.
    //
    // Experts the pool already holds are skipped (a prediction that is already resident is not a
    // prediction), and the region slot's previous owner loses its row exactly as set_prefetch does.
    std::uint32_t adopt_prefetch_placements(std::uint32_t bank,
                                            std::span<const PrefetchPlacement> placements,
                                            std::vector<ExpertCacheKey>& placed);
    // P2.2: the region's POOL slots, one word per region index. This is the table the Device fill
    // computes its destination from: a second slot space (a second numbering of the ring) is what the
    // two-space rule forbids, so the Device is handed this bank's own reserved slots instead of
    // deriving addresses from an index.
    std::uint32_t export_prefetch_slots(std::uint32_t bank, std::span<std::uint32_t> out) const;
    [[nodiscard]] bool prefetch_slot(std::uint32_t slot) const noexcept;
    [[nodiscard]] std::uint32_t prefetch_slots_per_bank() const noexcept;
    // Idle-boundary resize of the prediction region. Unlike the construction-time carve, the
    // controller may grow or shrink the region after seeing the live hot set change. Growth first
    // takes free seats and, when `keep_per_bank` is supplied, evicts resident experts outside that
    // keep set; shrink drops region-placed experts and returns the trailing region slots to each
    // bank's free list. Region indices 0..new_size-1 stay stable across a resize; generations move
    // so the Device mirrors and placement tables are republished. Only per-bank layouts can resize;
    // other layouts return their current size. Call only at an idle boundary with no layer in flight.
    std::uint32_t reconfigure_prefetch_region(
        std::uint32_t slots_per_bank,
        const std::vector<std::vector<std::uint32_t>>* keep_per_bank = nullptr);
    // The pool's own geometry, for a caller that has to clamp a region against the real window
    // instead of a guessed one: how many banks the cache was built with, and the widest live slot
    // run any of them backs. Read-only.
    [[nodiscard]] std::uint32_t bank_count() const noexcept;
    // Copy one bank's expert->slot table (kAbsentSlot where an expert has no slot) into out, and
    // return how many entries were written. The device-side placement needs exactly this table; it
    // cannot be uploaded before it can be extracted, which is why the export comes first.
    [[nodiscard]] std::uint32_t export_slots(std::uint32_t bank, std::span<std::uint32_t> out) const;
    // C1: the PREDICTION REGION's own table, in its own space. `out[region]` is the expert occupying
    // region slot `region` (kAbsentSlot where the ring has never been written or was recycled), and
    // the return value is the number of entries written. It is the forward form of
    // prefetch_owners(bank) - deliberately not the placement table: a region index is not a pool slot,
    // and the two spaces have different sizes on every bank that has a region at all.
    [[nodiscard]] std::uint32_t export_prefetch_owners(std::uint32_t bank,
                                                       std::span<std::uint32_t> out) const;
    // The pool slot a region index names. A region index is an index into this bank's region, not an
    // address; anything that needs bytes asks here. Nullopt for an index outside the region, so a
    // caller that mixed the two spaces is refused rather than handed a plausible slot number.
    [[nodiscard]] std::optional<std::uint32_t> prefetch_region_slot(std::uint32_t bank,
                                                                    std::uint32_t index) const noexcept;
    // The region index an expert currently occupies, or nullopt. The inverse of the table above, and
    // the number that makes the two spaces comparable: a check that compares this against
    // expert_slot() can tell a mixed-up caller from a correct one.
    [[nodiscard]] std::optional<std::uint32_t> prefetch_region_index(std::uint32_t bank,
                                                                     std::uint32_t expert) const;
    [[nodiscard]] std::uint32_t slots_per_bank() const noexcept;

    // port (sm_89): the pinned RAM tier the host half keeps its working set in. When set, an upload
    // of an expert that tier already holds copies from locked memory instead of the pageable artifact
    // mapping, which is worth ~0.34 ms a layer: the driver can DMA straight out of a pinned buffer
    // but has to bounce through its own staging for a mapped one. Attach after both exist; before
    // that, uploads fall back to the artifact reader.
    void attach_arena(const ExpertArenaSource* arena) noexcept;

    // Uploads one batch if a slot is free. Never blocks.
    [[nodiscard]] ExpertCacheProgress progress(cudaStream_t stream = nullptr);

    // Waits for every in-flight batch. Used at startup and before a required miss.
    // port (sm_89): when a stream is given the uploads are ordered on it, so the caller does
    // not need a device-wide sync between a layer's copies and its kernel.
    void wait_for_progress(cudaStream_t stream = nullptr);

    // Ledger 129: reserve a bank's window for the next step before its turns are pumped. Returns
    // whether a window of that many seats is in place; a false leaves the layout alone.
    [[nodiscard]] bool preset_window(std::uint32_t bank, std::uint32_t experts);

    // P0.6b (NINFER_EXPERT_RESIDENCY=hot|lru): pin the seat windows while a decode token runs.
    // Prefill grows a bank's window into its class-mates' ids (one layer needs twice the equal
    // share), which evicts their whole sets on purpose - the pass is over. A decode visits every
    // bank on every token, so a window move there evicts a hot set the next token has to upload
    // again; the equal share is already one home run a bank. While this is on, an install whose
    // window is on the bank's home run never asks for seats elsewhere. Off restores ledger 111.
    void set_decode_residency(bool on) noexcept;

    // P0.6b: one pass that puts every bank's seat window back on its static home run. Called at
    // the top of the first decode step, after a prefill moved the windows. Home runs tile each
    // stride class exactly and are disjoint, so the pass terminates at the static partition.
    // Returns true when any bank moved. A no-op unless the residency knob armed it and the pool
    // uses the per-bank layout.
    bool settle_home_windows();

    // Ledger 128: the non-blocking twin of `wait_for_progress`. It walks the same pipeline - pick,
    // hand to the preparer, submit every turn whose blocks are already attested - and returns as soon
    // as the next step would have to WAIT, either because the depth is full or because the head turn
    // is still staging. A caller can therefore start a layer's copies from a point where the GPU is
    // already busy (the L+1 planner) instead of paying the whole drain at the next layer's front.
    // Publishing stays on this thread: `submit_upload_turn` writes the step thread's entries.
    void pump_uploads(cudaStream_t stream = nullptr);

    // Pool offset of a published expert, or nullopt when it is not resident.
    [[nodiscard]] std::optional<std::uint64_t> offset(ExpertCacheKey key) const;

    [[nodiscard]] std::uint64_t used_bytes() const noexcept;
    [[nodiscard]] std::uint64_t capacity_bytes() const noexcept;
    // port (sm_89): hands device memory back to (or takes it from) the driver without moving a
    // published offset. The reservation stays where it is, so bank views and offset tables stay
    // valid; only the backing segments of the highest slots come and go. Experts of a dropped slot
    // run report nullopt again and stream in on their next use, which is why the caller must be at
    // a layer boundary. Returns the capacity in effect afterwards.
    [[nodiscard]] std::uint64_t resize(std::uint64_t target_bytes);
    // port (sm_89): the Device pool every published entry lives in. An indexed expert bank points
    // its plane bases into this span and adds `offset(key)` per expert.
    [[nodiscard]] ConstMemorySpan pool() const;
    // port (sm_89): bytes between two experts of the same bank inside the pool. Banks address
    // through a per-expert offset table, so this is only the slot alignment unit.
    [[nodiscard]] std::uint64_t slot_bytes() const;
    // Byte offset of a pool slot id inside `pool()`. Equal to `slot * slot_bytes()` on every
    // artifact whose banks share an expert width; a heterogeneous artifact (40 narrow banks plus
    // the wider MTP layer) charges each bank its own stride, so a caller must ask rather than
    // multiply.
    [[nodiscard]] std::uint64_t slot_offset(std::uint32_t slot) const noexcept;
    // The stride and the byte bias of one bank's run. A caller that reproduces the address on the
    // Device (the MoE placement table) multiplies the slot id by the stride and adds the bias;
    // bias is zero whenever every bank shares one stride.
    [[nodiscard]] std::uint64_t slot_stride(std::uint32_t bank) const noexcept;
    [[nodiscard]] std::uint64_t slot_bias(std::uint32_t bank) const noexcept;
    // Experts the pool actually holds, summed over every bank. `capacity_bytes() / slot_bytes()`
    // undercounts a per-bank layout, because the banks are not one width.
    [[nodiscard]] std::uint64_t resident_experts() const noexcept;
    // True only when every expert of every bank owns a slot right now. This is the exact form of
    // "no layer can take the host-fetch path", which is what a whole-step capture requires; the
    // share-based `can_hold_every_layer()` answers a weaker question and said yes for a 48-bank
    // pool whose per-bank share could not hold a layer (measured on the Qwen4Exp artifact).
    [[nodiscard]] bool all_experts_resident() const noexcept;
    // port (sm_89): byte origin of a bank window, so a strided bank view can rebase onto it. The
    // pool is a flat slot space, so this is always 0; it stays so such a view keeps compiling.
    [[nodiscard]] std::uint64_t window_origin(std::uint32_t bank) const;
    [[nodiscard]] std::uint64_t uploads() const noexcept;
    [[nodiscard]] std::uint64_t evictions() const noexcept;
    [[nodiscard]] std::uint64_t hits() const noexcept;
    // port (sm_89): how many experts this stream actually moved into the pool on the last turn.
    // It is the only honest miss count - the residency mask is published from the same decision that
    // places the routes, so asking it "was this a miss?" always answers no.
    [[nodiscard]] std::uint32_t last_uploaded() const noexcept;
    // Diagnostic: how many of these experts are mapped into the pool but their bytes have not landed.
    // A route the mask calls resident whose slot is not ready reads whatever the slot held before, and
    // that is silent - the arithmetic is right, the weights are not. Counted by name rather than by
    // hashing the payload, because the payload's address is the thing under test.
    [[nodiscard]] std::uint32_t unready_count(std::uint32_t bank,
                                              std::span<const std::uint32_t> experts) const;
    // Bumped whenever a bank's resident set actually changes. The publisher uses it to prove a skipped
    // publication was skipped for the right reason: "the table did not move" is a claim about the
    // cache, so it is the cache that has to say so (A3).
    [[nodiscard]] std::uint64_t layout_generation() const noexcept;
    // port (sm_89): the same fact per bank. `layout_generation()` is one counter for the whole pool, so
    // a bank that published at generation 1 looks stale the moment any of the other 39 banks places an
    // expert - which is 39 times out of 40. A validity check has to compare like with like: what this
    // bank's Device tables hold against what this bank's set now is. Measured the hard way: a per-bank
    // table generation checked against the global counter fired on the default path with `1 vs 40`.
    [[nodiscard]] std::uint64_t bank_generation(std::uint32_t bank) const noexcept;
    // Where the images came from, and what the cold path cost to read. The warm-tier decision (1y.7
    // step 3f) needs both sides: an arena hit skips the read entirely, so "is a managed copy worth
    // its admission cost" is a ratio between read_us and the copy that filling it costs.
    struct UploadSourceStats {
        std::uint64_t arena_experts = 0; // served from the pinned warm copy
        std::uint64_t arena_probes  = 0; // arena hits deliberately served cold, to keep that side measured
        std::uint64_t file_experts  = 0; // read out of the artifact mapping
        double read_us              = 0.0; // host time spent in read_entry, cumulative
        // Ledger 110 (item B): the bytes of the same uploads, by source. `ram_bytes` is the
        // SSD -> RAM -> VRAM leg the data path requires; `ssd_bytes` is bytes that reached VRAM from an
        // on-demand artifact read, which the invariant forbids, and `ondemand` counts those uploads.
        std::uint64_t ram_bytes = 0;
        std::uint64_t ssd_bytes = 0;
        std::uint64_t ondemand  = 0;
    };
    [[nodiscard]] UploadSourceStats upload_sources() const;
    // port (sm_89): how many banks' worth of slots the pool currently backs. Kept as the reported
    // pool size unit; the pool itself is one flat slot space.
    [[nodiscard]] std::uint64_t windows() const noexcept;

    // One conservative number for the whole pool: the narrowest bank's capacity. Answers "how large
    // a resident set can every bank afford", which is what a pool-wide budget check wants.
    [[nodiscard]] std::uint32_t resident_capacity() const noexcept;
    // Experts of THIS bank the pool can hold at once. Answers "how many may this bank keep", which
    // is what a per-bank cap wants: per-bank pricing gives each bank its own run, so the narrowest
    // bank's number would cap the other 40 at the MTP layer's share. Returns 0 for an unknown bank.
    [[nodiscard]]     std::uint32_t resident_capacity(std::uint32_t bank) const noexcept;
    // Ledger 111: what this bank holds RIGHT NOW. With NINFER_EXPERT_LAYER_WINDOW the window moves
    // with the step's demand, so this is 0 for a bank whose layer is not resident and larger than the
    // static share for one that is - it is the answer the panel wants, not a request hint.
    [[nodiscard]] std::uint32_t seat_count(std::uint32_t bank) const noexcept;

    // port (sm_89): global slot of an expert, or nullopt when the pool does not hold it. The slot
    // is stable across set_resident_experts() calls for experts that stay, which is what lets a
    // caller rebuild its offset table without reuploading anything.
    [[nodiscard]] std::optional<std::uint32_t> expert_slot(std::uint32_t bank,
                                                           std::uint32_t expert) const noexcept;

    // Graph-native pool-seat prototype (NINFER_POOL_SEAT): snapshot / restore one bank's seat
    // state for a device-side shadow: expert -> slot (-1 absent) and the per-bank free list in
    // its LIFO order (back() is popped first by set_resident_experts). Read-only host helpers;
    // the restore is for re-seeding a shadow, not for production.
    void snapshot_seat_state(std::uint32_t bank, std::span<std::int32_t> slots,
                             std::vector<std::uint32_t>& free_list) const;
    void restore_seat_state(std::uint32_t bank, std::span<const std::int32_t> slots,
                            std::span<const std::uint32_t> free_list);
    // NINFER_TIER_RESET (Strata v0.2.49 b08e6074c + f4fdadaa3): request-boundary reset of one
    // bank's seat state back to a snapshot taken by snapshot_seat_state(). Unlike the prototype
    // restore above this one is guarded and published:
    //   * the snapshot must cover the bank's whole expert row (a partial restore would desync
    //     the free list) and every slot id it names must still be mapped: inside the bank's live
    //     run [bank_slot_base, bank_slot_base + bank_slot_live) (the shared pool: < slots_live),
    //     with a valid slot address, and not reserved by the prediction region or the fixed ring;
    //   * the free list must name only mapped slots of this bank and stay disjoint from the seats;
    //   * a refused snapshot (stale after an elastic resize, or touching a region/ring slot)
    //     leaves the table untouched and returns SeatResetOutcome::refused, so the caller rebases
    //     to a fresh snapshot of the state it actually starts from;
    //   * a changed table moves layout_generation and this bank's bank/step/hot generations, so
    //     every publisher republishes its Device mirrors, and experts whose seat moved are marked
    //     not-ready so the ordinary prepare() uploads their bytes again (no staging-ring bypass).
    enum class SeatResetOutcome : std::uint8_t { unchanged = 0, restored = 1, refused = 2 };
    [[nodiscard]] SeatResetOutcome reset_seat_state(std::uint32_t bank,
                                                   std::span<const std::int32_t> slots,
                                                   std::span<const std::uint32_t> free_list);
    // Prototype helper for the graph-native pool upload: clear the host ready bit of one seat so
    // the next prepare() re-uploads that expert's bytes.
    void invalidate_ready(std::uint32_t bank, std::uint32_t expert) noexcept;
    // Prototype proof (NINFER_POOL_VERIFY): compare a pool slot's device bytes with the artifact
    // entry image of `expert` (file_reader->read_entry_cached). True when byte-identical.
    // Optional diagnostics name the first differing byte and both sides' values.
    [[nodiscard]] bool validate_slot_bytes(std::uint32_t bank, std::uint32_t expert,
                                            std::uint32_t slot, std::size_t* first_diff = nullptr,
                                            std::uint8_t* got_byte = nullptr,
                                            std::uint8_t* ref_byte = nullptr) const;
    // Debug accessor for the slotverify probe: the host upload entry's offset/ready/queued flags.
    [[nodiscard]] bool entry_state(std::uint32_t bank, std::uint32_t expert,
                                   std::uint64_t& offset, bool& ready, bool& queued) const noexcept;

    // port (sm_89): true when the pool can hold every bank's whole layer at the same time, so no
    // layer ever evicts another and the resident set is fixed for the pool's lifetime. That is the
    // only configuration a captured decode graph can use: replay does not run the host code that
    // would otherwise pick and upload experts.
    [[nodiscard]] bool can_hold_every_layer() const noexcept;

    // port (sm_89): true when every slot of this bank's run is backed by device memory. A resize
    // can drop the highest runs, so a pinned stream checks this before trusting a cached offset.
    [[nodiscard]] bool window_resident(std::uint32_t bank) const noexcept;

    // port (sm_89): uploads every expert of every bank so a capture never records an upload.
    // Requires can_hold_every_layer(); does nothing otherwise.
    void preload_all();

private:
    struct Impl;
    // Ledger 119: the two halves of an upload turn, split so a preparer thread can fill the staging
    // slab while the step thread submits the previous turn's DMA. `pick_upload_turn` names what moves
    // (and is the only place a slot is read), `submit_upload_turn` issues the copies. 1 = a turn was
    // picked, 0 = nothing left to pick, -1 = the staging pipeline is already `upload_turns` deep.
    int pick_upload_turn(cudaStream_t stream);
    std::uint32_t submit_upload_turn(cudaStream_t stream);
    // Ledger 294: the probe's self-check of the ring view. It builds the same ExpertRingSource a
    // consumer would from the accessors above and proves one arithmetic fact about its table
    // (offsets[last] - offsets[first] == (last - first) * pitch). Only reachable once the probe has
    // allocated the ring, so it is a no-op on every default run; no model path calls it.
    void check_ring_view() const;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer
