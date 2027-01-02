#include <algorithm>
#pragma once

#include "core/arena.h"
#include "core/expert_cache.h"
#include "core/expert_file.h"
#include "core/ring_admission.h"
#include "core/weight_bank.h"
#include "models/common/text_arch/execution/cpu_path_policy.h"
#include "ninfer/ops/moe.h"

#include <array>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <memory>
#include <span>
#include <vector>

namespace ninfer::models::text_arch::execution {

class HostExpertResidency;

// task-85: opt-in wide-verification form. When truthy, a verification rectangle with columns>1
// may use the permanent host-leg partition (pool core in VRAM, complement experts read through
// the mapped pinned host alias by the GPU kernel) instead of the device-only admit/seat/upload
// path that re-seats and uploads changed experts every layer. The static partition tables are
// published by the host pre-stage before the graph launch and read as UVA pointers inside the
// captured body, so no ensure()/D2H/host doorbell runs inside capture.
// Round 20: on by default (opt-out). The old task-57 P0 refusal of wide verification cost the
// speculative paths 94-104 ms host/round on Flash-Next IQ3; the mapped host-alias form measured
// faster and admits the Finish capture. Only an explicit off value restores the refusal.
//   NINFER_VERIFY_HOST_LEG: unset/empty -> on; 0/false/off/no -> off; any other value -> on.
[[nodiscard]] bool verify_host_leg_enabled() noexcept;

// task-108: adaptive route-note weight for ensure_split's single host-side count loop. The split
// form's ffn caller used to note the same host_ids once itself and once in ensure_split (two
// notes/route) on the normal path, while a host-leg/pinned early return only had the caller's one
// note because ensure_split returned before its loop. The caller now passes caller_weight=2 and
// stops counting; ensure_split applies 2 on the normal path and 1 on early returns, preserving
// the exact total sample counts (heat table and adaptive thresholds). caller_weight=0 keeps the
// old ensure-side weight 1 for every other caller and never adds an early-return count.
[[nodiscard]] constexpr std::uint32_t ensure_split_adaptive_note_weight(
    bool early_return_path, std::uint32_t caller_weight) noexcept {
    if (caller_weight == 0U) { return early_return_path ? 0U : 1U; }
    return early_return_path ? 1U : caller_weight;
}

// port (sm_89): one routed-expert matrix stored as its own artifact bank, with one object per
// expert. Qwen4Exp keeps gate, up and down in three objects per expert (q4, q4, q6, RowSplit), so
// the fused [2I,H] bank cannot describe it: row I of the gate object is the next expert's first
// gate row. Three of these describe the split form (see the constructor below); the fused form
// keeps describing gate_up [2I,H] plus down [H,I] through the existing constructors.
struct ExpertMatrixBankDesc {
    WeightBankLayout layout;
    WeightGeometry parent;
    std::vector<std::uint64_t> objects; // one object handle per expert
};

// The three runs of the split form. Deliberately a stream-local enum: parameters.h already names
// four artifact banks (GateUp/Gate/Up/Down) for the parameter model, and this stream only ever owns
// the three of them - a caller maps Gate/Up/Down by name. Gates are 0..2, so `split_[index]` is the
// run and no lookup table can disagree with itself.
enum class ExpertMatrixRole : std::uint32_t { Gate = 0, Up = 1, Down = 2 };

// port (sm_89): one routed-expert bank whose weights stay in the artifact and stream into a
// shared Device pool. The bank description is fixed at startup; only the per-expert offset table
// is republished as the resident set changes.
class ExpertStream {
public:
    ExpertStream(std::uint32_t count, WeightBankLayout gate_up, WeightBankLayout down,
                 WeightGeometry gate_up_parent, WeightGeometry down_parent,
                 std::uint64_t gate_up_object, std::uint64_t down_object);
    // port (sm_89): an artifact may store one object per expert instead of one object per bank. The
    // loader then needs a handle per expert, not just the bank's first. Both forms are described by
    // the same per-bank layout, so nothing below changes shape - only how many objects it spans.
    ExpertStream(std::uint32_t count, WeightBankLayout gate_up, WeightBankLayout down,
                 WeightGeometry gate_up_parent, WeightGeometry down_parent,
                 std::vector<std::uint64_t> gate_up_objects, std::vector<std::uint64_t> down_objects);

    // port (sm_89): the split form. Qwen4Exp stores an expert's gate, up and down as three
    // independent objects, so a layer owns three pool runs instead of two views into one entry
    // image. Each bank is described by its own layout, parent and per-expert object handles, and
    // each is priced at its own stride by the cache (`slot_stride(bank)`), because the q6 down
    // matrix is wider than the q4 gate/up pair.
    //
    // This form carries the same layering as the fused one, one run at a time:
    //
    //   * ensure() places the experts this layer routes to into all three runs (as many as fit),
    //     with the decayed ranking filling the rest of each run's seats;
    //   * the pinned host tier serves the routes a run could not hold - three entry images, three
    //     slot tables, and three Q20 host legs, so the GEMM reads a host-resident expert from the
    //     mapped tier exactly as it does in the fused form;
    //   * a route neither leg can hold goes to the CPU half (`CpuSwiGLUExperts` with gate/up/down),
    //     and ffn folds it into the same FP32 term the Device half writes;
    //   * the freeze holds the pool placement; the prediction region (prefetch) stages per run.
    ExpertStream(std::uint32_t count, ExpertMatrixBankDesc gate, ExpertMatrixBankDesc up,
                 ExpertMatrixBankDesc down);


    // Unregisters this stream from the process-wide request-boundary and profile registries. Both
    // hold raw pointers into this object, so a stream that dies without unregistering leaves them
    // dangling - and a second Engine built in the same process then walks freed memory on its first
    // request (see ~ExpertStream in the .cpp).
    ~ExpertStream();

    // Startup-only. `entry` is the cache's per-entry plane layout for this bank.
    void attach(ExpertCache& cache, std::uint32_t bank, const ExpertBankLayout& entry);
    // port (sm_89): attach the split form. One cache bank per matrix, one entry image per bank.
    // `bank_` becomes the gate bank: it is the layer's identity (diagnostics, graph keys, the
    // score registry), and the three runs are reachable through split_bank(role).
    //
    // The switches that describe one run per layer are applied per run instead of refused:
    // NINFER_HOST_TIER / NINFER_HOST_DIRECT / NINFER_HOST_FREEZE / NINFER_WARM_STATIC (a tier bank
    // and a GH3 placement word per run), NINFER_PREFETCH{,_MODE} (a prediction region per run) and
    // NINFER_EXPERT_RING_SLOTS (a fixed seat ring per run). NINFER_RING_DEVICE_ADMIT stays
    // host-side on this form - see the note in ensure_split(): a device-admitted ring copies one
    // whole pool slot out of one whole tier slot, and the three runs do not share a slot image.
    void attach_split(ExpertCache& cache, std::uint32_t gate_bank, const ExpertBankLayout& gate_entry,
                      std::uint32_t up_bank, const ExpertBankLayout& up_entry,
                      std::uint32_t down_bank, const ExpertBankLayout& down_entry);

    // V10-14 (upstream c996baa8): the model's cold-start prior for THIS layer - a permutation of every
    // logical expert id, highest cache priority first, as the artifact's calibration (or an explicit
    // override) states it. Empty clears it and reproduces the id order exactly.
    //
    // It is a prior, not a policy: the seat ranking reads it only to break a tie in the observed
    // decayed score, so an expert the router has actually used always outranks a table entry, and the
    // measured hot order still decides every placement once heat exists. The single field it writes
    // (`cold_rank_`) is what "turn it off" means: clear it, or never set it.
    void set_cold_expert_priority(std::span<const std::uint32_t> order);
    [[nodiscard]] std::span<const std::uint32_t> cold_expert_priority() const noexcept {
        return cold_rank_;
    }

    // Publishes the experts the next call routes to, then republishes the offset table. Returns
    // false when the pool cannot hold one whole layer at all; the caller then owns the decision
    // (today it raises, later it can fall back to the host tier).
    //
    // `assume_covered` is O1's arm: the caller has decided, from a verdict it already read, that
    // every route of this layer is resident, so the one thing ensure() needs the ids for - the
    // placement - has nothing to do. The layer then pays neither the copy nor the stream
    // synchronise that waits for it (measured at 0.06 ms a layer, 2.4 ms a token).
    //
    // Measured at 12 GiB and NOT usable as a prediction: the pool there holds 47 of a bank's 256
    // experts and its set moves, so "the previous step was covered" is false for 3-44 routes of the
    // next step. Every armed step came back dirty, every token was replayed, and decode fell from
    // 6.4/7.5 to 12.0/11.6 ms a token (155/133 -> 84/86 tok/s). Without this claim the same skip is
    // clean and gains nothing (1x.4u), so the arm is kept for the machinery, defaulted off, and the
    // work that would make it pay is a device-side residency decision, not a step-level guess.
    bool ensure(const void* device_ids, std::int32_t top_k, std::int32_t tokens,
                cudaStream_t stream, const std::int32_t* host_ids = nullptr,
                bool assume_covered = false, std::uint32_t adaptive_count_weight = 0U);

    // Graph-doorbell: re-run the split-form publication (the placement_mode block of ensure_split,
    // per run) from the current host-tier snapshot and pool WITHOUT route ids. The captured body
    // reads the device `mask`/`offsets` tables through and3/grouped kernels; eager ensure_split()
    // rebuilds them every step because host-placed experts (CPU fallback fills) move in and out of
    // the addressable set. A replay must therefore re-publish them outside the capture right before
    // the launch, or it computes a different GPU/CPU partition than the eager step.
    void refresh_split_placement(cudaStream_t stream);

    // port (sm_89): stage 1 of device-side routing (NINFER_DEVROUTE). The split layer is placed from a
    // PREDICTION - this bank's ids from the previous decode step - instead of this step's ids, so the
    // placement needs no read-back and ensure_split() takes no synchronise. The caller then asks the
    // published tables whether the prediction covered the layer (`devroute_launch_miss`, one kernel,
    // mapped verdict word) and either keeps the speculative GEMM it issued or falls back to the exact
    // baseline: fetch the ids, place again from them, and redo the layer. The two calls are one arm
    // because the prediction and the verdict are two halves of the same claim; both are no-ops on the
    // fused form and on a layer without a prediction.
    [[nodiscard]] bool devroute_prediction_ready(std::int32_t values) const noexcept {
        return devroute_ready_ && static_cast<std::int32_t>(devroute_prediction_.size()) >= values;
    }
    bool ensure_predicted(const void* device_ids, std::int32_t top_k, std::int32_t tokens,
                          cudaStream_t stream);
    // Zero the verdict word, launch the miss kernel on the split's three masks, and record the layer's
    // event. The host may issue the GEMM right after this call and read the verdict once it reaches
    // devroute_wait_verdict(), so the wait covers only the kernel, never the GEMM.
    void devroute_launch_miss(const void* device_ids, std::int32_t values, cudaStream_t stream);
    std::uint32_t devroute_wait_verdict();
    [[nodiscard]] std::span<const std::int32_t> devroute_miss_keys() const noexcept;
    [[nodiscard]] std::uint64_t devroute_layers() const noexcept { return devroute_layers_; }
    [[nodiscard]] std::uint64_t devroute_misses() const noexcept { return devroute_misses_; }

    // P1-C (ledger 144/145): the issue hook. Set by the layer's caller before ensure(); the upload
    // leg invokes it once a segment's bytes have landed, so the GEMM is issued per segment instead
    // of waiting for the whole layer. Empty by default - the one-shot form, every caller.
    void set_issue_hook(std::function<void(std::span<const std::int32_t>)> hook) {
        issue_hook_ = std::move(hook);
    }
    std::function<void(std::span<const std::int32_t>)> issue_hook_;

    // P1-C: the device-side ready bitmap. The upload leg sets one bit per expert whose matrices
    // have landed (after each segment's wait, ordered on the stream before the GEMM the hook
    // issues); the item kernels read it instead of the placement tables. The mirror is the host-side
    // copy the leg keeps and publishes.
    void set_ring_bitmap(std::int32_t* device_bitmap, std::span<const std::int32_t> mirror) {
        ring_bitmap_dev_ = device_bitmap;
        ring_bitmap_.clear();
        for (const auto value : mirror) { ring_bitmap_.push_back(value); }
    }
    void ring_publish(cudaStream_t stream, std::span<const std::int32_t> ready) {
        for (const auto e : ready) {
            if (e >= 0 && e < static_cast<std::int32_t>(ring_bitmap_.size())) {
                ring_bitmap_[static_cast<std::size_t>(e)] = 1;
            }
        }
        if (ring_bitmap_dev_ != nullptr) {
            (void)cudaMemcpyAsync(ring_bitmap_dev_, ring_bitmap_.data(),
                                  ring_bitmap_.size() * sizeof(std::int32_t),
                                  cudaMemcpyHostToDevice, stream);
        }
    }
    std::int32_t* ring_bitmap_dev_ = nullptr;
    std::vector<std::int32_t> ring_bitmap_;

    // P1 route-sync (ledger 153): the upload leg's device copies ride their own stream, off the
    // compute stream, so the ids read-back's event (recorded after the router on the compute
    // stream) no longer covers the previous layer's DMA and the D2H overlaps it. The cache's
    // turn events order the compute stream after the copies (expert_cache.cpp:3396-3408).
    cudaStream_t upload_stream_ = nullptr;

    // port (sm_89): O1's device verdict word (see ops::route_coverage). Mapped host memory written by
    // the coverage kernel on the stream, so the host reads a layer's answer at its next synchronise
    // without a read-back of the ids. Allocated on first use and only when a caller asks for it.
    [[nodiscard]] std::uint32_t* route_coverage_device();
    // Valid once the stream has synchronised past the layer that wrote it.
    [[nodiscard]] std::uint32_t route_coverage_read();

    [[nodiscard]] const ops::CudaSwiGLUExperts& experts() const noexcept { return experts_; }
    // For the split form this is the gate run: it identifies the layer, and the three runs are
    // reachable through split_bank(role). The fused form has exactly one bank.
    [[nodiscard]] std::uint32_t bank_index() const noexcept { return bank_; }
    // Layer key for the lightweight task-11 route counter (split runs share one layer row).
    [[nodiscard]] std::uint32_t adaptive_layer_index() const noexcept {
        return split_.empty() ? bank_ : bank_ / static_cast<std::uint32_t>(split_.size());
    }
    // Task-11 state machine: the host tier can enter/leave static-seat mode at runtime. Refresh
    // the stream's cached predicate and drop the previous pivot/static sets; the next prefill/
    // repivot rebuilds them under the new mode.
    void refresh_host_static_mode() noexcept;
    // How many matrix runs this layer's split has: 3 for a gate/up/down artifact, 1 for a fused one.
    // Reported rather than assumed, because a prediction set has to be handed to every run the layer
    // actually has - a hard-coded 3 would feed a fused artifact two runs that do not exist, and a
    // hard-coded 1 would leave two thirds of a split layer cold.
    [[nodiscard]] std::uint32_t runs() const noexcept {
        return static_cast<std::uint32_t>(split_.empty() ? 1 : split_.size());
    }
    // NINFER_PREFILL_SEGMENTED=1 (default off): for a prefill layer whose wanted set is partly
    // already resident in the pool, split the layer's single routed GEMM into two masked passes:
    // mask_a = wanted experts every run already holds before this layer's install (no upload
    // needed), mask_b = the rest (the uploads). The caller launches mask_a's masked GEMM before
    // ensure() and mask_b's after it, so the upload overlaps the first GEMM. Returns false when
    // the split cannot be made (no alias, first call, all or nothing resident, or the pool
    // window would have to grow - then place_window could move a slot segment A is reading).
    bool prefill_segment_masks(const void* host_ids, std::int32_t top_k, std::int32_t tokens,
                               std::vector<std::int32_t>& mask_a,
                               std::vector<std::int32_t>& mask_b);
    // The pool's geometry, forwarded from the cache the layer is attached to, so a caller sizing a
    // prediction region reads the model's actual numbers instead of a constant. Both are 0 when no
    // cache is attached (a resident-only path), which the sizing decision treats as "no region".
    [[nodiscard]] std::uint32_t pool_banks() const noexcept {
        return cache_ != nullptr ? cache_->bank_count() : 0;
    }
    [[nodiscard]] std::uint32_t pool_slots_per_bank() const noexcept {
        return cache_ != nullptr ? cache_->slots_per_bank() : 0;
    }
    // S2/C1: the Device mirrors of the pool's tables. There are TWO, because the two tables are in
    // different spaces and move on different events:
    //
    //   * the PLACEMENT mirror is expert -> pool slot (export_slots), versioned by step_generation -
    //     the id->address table the demand path resolves through. It legitimately moves whenever the
    //     resident set does;
    //   * the PREDICTION REGION mirror is region slot -> expert (export_prefetch_owners), versioned by
    //     prefetch_generation - the table the FILL path resolves through. It moves only when a
    //     prediction is placed, which is the point: with nothing staging, it never re-uploads.
    //
    // One image, banks in pool order, each segment `host[bank].size()` entries long. Only the banks
    // this stream serves are kept current: copying all of them from every layer would repeat the same
    // bytes once per layer per step for tables nothing here reads.
    [[nodiscard]] const std::uint32_t* slot_mirror_device() const noexcept {
        return placement_mirror_.dev;
    }
    [[nodiscard]] const std::uint32_t* prefetch_mirror_device() const noexcept {
        return prefetch_mirror_.dev;
    }
    [[nodiscard]] const std::uint32_t* slot_mirror_segment(std::uint32_t bank,
                                                          std::uint32_t* entries,
                                                          ops::RouteTableKind kind) const noexcept;
    // Read-only, for the controller's prefetch port: the two rates the sizing decision is a function
    // of, plus the stream's own frozen state. -1.0 means "no sample yet", never 0 by default - a
    // decision must be able to tell "measured zero" from "nothing measured".
    [[nodiscard]] double residency_rate() const noexcept {
        return residency_routes_ == 0
                   ? -1.0
                   : 1.0 - static_cast<double>(residency_inside_) /
                               static_cast<double>(residency_routes_);
    }
    [[nodiscard]] double prefetch_rate() const noexcept {
        return prefetch_calls_ == 0 ? -1.0
                                    : static_cast<double>(prefetch_hits_) /
                                          static_cast<double>(prefetch_calls_);
    }
    // Slots the pool carved for predictions on this stream's banks (0 when no region exists). Exposed
    // because the caller that drains the ring has to decide whether a fill has anywhere to go without
    // reaching into the cache itself.
    [[nodiscard]] std::uint32_t prefetch_region_slots() const noexcept {
        return cache_ != nullptr ? cache_->prefetch_slots_per_bank() : 0;
    }
    // Cumulative region counters for the control plane. `take_prefetch_hits()` resets the
    // usefulness counter the read-ahead queue consumes, so the console reads this separate total
    // that never resets. Both are the same layer loops' numerators/denominators.
    [[nodiscard]] std::uint64_t prefetch_route_samples_total() const noexcept {
        return prefetch_route_samples_;
    }
    [[nodiscard]] std::uint64_t prefetch_hits_total() const noexcept {
        return prefetch_hits_cumulative_;
    }
    // Ring geometry/state used by the R1/R2 promotion path (observation only).
    [[nodiscard]] std::uint32_t device_ring_slots() const noexcept { return device_ring_slots_; }
    [[nodiscard]] std::uint32_t cache_ring_slots() const noexcept {
        return cache_ != nullptr ? cache_->ring_slot_count(bank_) : 0;
    }
    [[nodiscard]] bool upload_stream_created() const noexcept { return upload_stream_ != nullptr; }
    [[nodiscard]] std::uint64_t host_fill_ahead_outstanding() const noexcept;
    // Device-side int32 array, one entry per expert: 1 when the route resolves to an address.
    //
    // port (sm_89): in the split form this is the GATE run's mask. Three runs can hold different
    // sets (their seats differ), so a caller that needs another run's mask asks
    // split_mask_device(). The mask means exactly what GH3 writes it as - "pool OR pinned tier" -
    // so the CPU half's complement (MaskZeros) is "neither leg has it", not "the pool lacks it".
    [[nodiscard]] const void* resident_mask() const noexcept {
        if (split_banks_) {
            const auto& run = split_[split_index(ExpertMatrixRole::Gate)];
            return run.mask_device ? run.mask_device->p : nullptr;
        }
        return mask_device_ ? mask_device_->p : nullptr;
    }
    // Host copy of the same mask, for the CPU half of a split layer.
    [[nodiscard]] std::span<const std::int32_t> resident_mask_host() const noexcept {
        if (split_banks_) { return split_[split_index(ExpertMatrixRole::Gate)].mask; }
        return mask_host_;
    }
    // port (sm_89): false for nothing - both forms now carry a host tier. Kept as the question the
    // engine asks before building one, so a future form that cannot be backed can answer for itself.
    [[nodiscard]] bool host_tier_supported() const noexcept { return true; }
    // True when every run of this stream could hold the whole layer at once (the fused form has one
    // run). In the split form all three have to answer yes: a single narrow run makes the layer a
    // split layer.
    [[nodiscard]] bool fully_resident() const noexcept;
    // P4.2: true when this step should take the flat host-leg form - decode width only, startup-fixed
    // pool placement, and a host tier the Device can address (NINFER_TIER_ALIAS=1 published). Every
    // expert then has exactly one fixed address: a pool seat for the run's fixed core, a host slot for
    // the complement. The placement table is a constant, so the step needs no route ids on the host:
    // the miss the split path would upload is an address read instead, and no per-layer ranking,
    // residency decision or set update happens. Prefill (columns > kSplitSetUpdateTokens) is false by
    // form, which keeps the upload-turn prefill exactly on today's path.
    [[nodiscard]] bool host_leg_decode(int columns) const noexcept;
    // task-85 fallback gate: number of routed experts the permanent host-leg partition holds in
    // the mapped host tier (set by pivot_partition; 0 before the pivot or when the pool holds
    // every expert). Graphs uses this to decline T=1 Finish capture while host-complement experts
    // would force the slow device seat/upload path unless NINFER_VERIFY_HOST_LEG is enabled.
    [[nodiscard]] std::uint64_t host_leg_host_experts() const noexcept { return host_leg_host_; }
    // The first host-leg ensure() of a round validates the permanent partition for EVERY registered
    // stream (pivot_partition walks the whole registry). Later streams in the same
    // spec_verify_device_prepare loop only need the cheap view rebase, not another O(all streams)
    // integrity walk.
    void rebase_host_leg_partition() noexcept;
    // task-57: the fused MTP draft block is a real routed MoE stream but not one of the text
    // layers. It does not participate in the permanent host-leg partition/pivot; its FFN stays
    // on the split path (see ffn.cpp's MtpDraftBlockScope) until device-only verify placement.
    void mark_draft_block() noexcept { draft_block_ = true; }
    [[nodiscard]] bool draft_block() const noexcept { return draft_block_; }
    [[nodiscard]] bool attached() const noexcept { return cache_ != nullptr; }
    // Host half of a split tier; null when the Device pool holds every expert.
    //
    // Taken as a shared_ptr, and kept both ways: the raw pointer is what the layer's own fill uses
    // (it is called with the model alive, by construction), while the weak one is what a job
    // enqueued on the process-wide read-ahead worker carries. A queue job outlives the call that
    // issued it, so it has to be able to find the residency gone rather than assume it is there.
    // Q53: the tier needs this bank's ranking for second-chance admission, so the attachment also registers
    // the score vector. Defined in the .cpp, where HostExpertResidency is complete.
    void attach_host(std::shared_ptr<HostExpertResidency> host) noexcept;
    [[nodiscard]] HostExpertResidency* host() const noexcept { return host_; }
    // V13 P3m: the host half of a cross-layer upload.
    //
    // The layer that just finished has its residual final, so the NEXT layer's router can be scored
    // against it (predict_next_layer) and its route list handed here one layer early. `prepare` is
    // the same call ensure() makes; queuing it now puts the tier read and the link transfer under the
    // next layer's attention and router, which is the only host work left between the two layers.
    // `ids` is the flat top_k x tokens route list, exactly as the router writes it.
    void plan_next_layer(std::span<const std::int32_t> ids, std::uint32_t tokens);

    [[nodiscard]] std::uint32_t count() const noexcept { return count_; }
    [[nodiscard]] std::uint64_t gate_up_object() const noexcept { return gate_up_objects_.front(); }
    [[nodiscard]] std::uint64_t down_object() const noexcept { return down_objects_.front(); }
    // True when the artifact gives every expert its own object. The bank is then described expert
    // by expert; the fused form describes one object and addresses experts by row range.
    [[nodiscard]] bool per_expert_objects() const noexcept { return per_expert_objects_; }
    [[nodiscard]] std::span<const std::uint64_t> gate_up_objects() const noexcept {
        return gate_up_objects_;
    }
    [[nodiscard]] std::span<const std::uint64_t> down_objects() const noexcept {
        return down_objects_;
    }

    // port (sm_89): the split form (gate/up/down as three banks). `split_banks()` is the single
    // question the rest of the model asks; everything below is only meaningful when it answers true
    // and throws otherwise, so a mixed-up call cannot read a table that was never built.
    [[nodiscard]] bool split_banks() const noexcept { return split_banks_; }
    [[nodiscard]] const ExpertMatrixBankDesc& split_bank_desc(ExpertMatrixRole role) const {
        return split_desc(role);
    }
    // Cache bank index of one run (set by attach_split()).
    [[nodiscard]] std::uint32_t split_bank(ExpertMatrixRole role) const {
        return split_[split_index(role)].bank;
    }
    // The kernel-side view of one run. `down` is the same object experts_.bank.down points at;
    // experts_.bank.gate_up stays empty, which is what the operator requires of this form.
    [[nodiscard]] const ExpertMatrixDeviceView& split_view(ExpertMatrixRole role) const {
        return view_for(split_index(role));
    }
    // Per-run tables, one entry per expert, published by ensure().
    [[nodiscard]] const void* split_mask_device(ExpertMatrixRole role) const {
        const auto& bank = split_[split_index(role)];
        return bank.mask_device ? bank.mask_device->p : nullptr;
    }
    [[nodiscard]] std::span<const std::int32_t> split_mask_host(ExpertMatrixRole role) const {
        return split_[split_index(role)].mask;
    }
    // Diagnostic: the host-tier slot snapshot of one run as of the last publish_split_run().
    // kAbsentSlot (0xffffffff) = the tier does not hold that expert.
    [[nodiscard]] std::span<const std::uint32_t> host_slot_snapshot(ExpertMatrixRole role) const {
        return split_[split_index(role)].host_slots;
    }
    // Graph-native pool-admission prototype: the host's current fixed/admitted pool set of one run
    // (static_set_, maintained by ensure_split's static_placement admission loop). Read-only view
    // used to seed the device-side admission state after an eager ensure.
    [[nodiscard]] std::span<const std::uint32_t> split_set_host(ExpertMatrixRole role) const {
        return static_set_[split_index(role)];
    }
    // Diagnostic: current pool slot of an expert (nullopt when absent). Used to evaluate whether
    // the static_placement seat assignment is a fixed function of the set order.
    [[nodiscard]] std::optional<std::uint32_t> split_expert_slot(ExpertMatrixRole role,
                                                                 std::uint32_t expert) const;
    // Graph-native pool-seat prototype (NINFER_POOL_SEAT): one run's seat state for seeding a
    // device shadow: expert -> slot (-1 absent, count_ entries) and the per-bank free list (LIFO).
    bool split_seat_snapshot(ExpertMatrixRole role, std::vector<std::int32_t>& slots,
                             std::vector<std::uint32_t>& free_list) const;
    // task-57 P2: rebuild the host static_set_ of all three runs from the slot table the pool really
    // holds (every expert with a seat, ascending). The device admission/seat kernels move the seats
    // without going through ensure_split, so the cached set must be re-derived from the seat state
    // before it is used to seed the device mirror again (or by a later ensure()).
    void resync_split_set_from_seats();
    // Upload this stream's host slot-offset table for the current host-tier layout generation.
    // The publish path calls it lazily with a synchronous host->device copy; graph recapture calls
    // this first, outside any capture, so that copy can never land in a capture dry run.
    void prepare_host_slot_offsets();
    // task-57 P2u: drop the cached planned-tier static set so the next ensure() rebuilds it from
    // the installed seat plan's complement (the build path taken when static_set_ is empty). The
    // speculation capture's device seat kernels leave the MTP draft banks (120-122) on a churned
    // seat list, which resync_split_set_from_seats() copies into static_set_; the eager planned-tier
    // ensure would then use that list instead of the plan complement and leave routes unaddressable
    // (measured missing=3/8 on the AR step -> CPU doorbell path -> merge crash). Called after the
    // spec capture/warm to put the draft banks back on their startup seat state.
    void reset_split_planned_set() noexcept {
        for (auto& set : static_set_) { set.clear(); }
    }
    // After a device seat kernel wrote this run's placement word, regenerate its offsets/mask
    // tables on the device (same call publish_split_run's changed branch makes).
    void expand_split_from_device(ExpertMatrixRole role, const std::uint32_t* placement_device,
                                  cudaStream_t stream);
    // task131 P1: the three runs of one layer in ONE launch, through the same
    // moe_expand_expert_placements_batch the eager path already uses (expert_table.cu:149-160).
    // Semantics and per-run tables are identical to three calls of the single-run form.
    void expand_split_from_device_batch(const std::uint32_t* const placement_device[3],
                                        cudaStream_t stream);
    // task-57 P2b: all three runs of one layer in a single upload turn (one prepare, one
    // wait_for_progress, one stream synchronize). The captured verify body publishes the three seat
    // mirrors for a layer and then waits; servicing each mirror with its own prepare/wait/sync paid
    // three host round trips per layer on the GPU's critical path. Arrays are indexed by run
    // (gate/up/down); every entry names the mirror word of that run.
    std::size_t split_seat_host_upload_layer(const std::int32_t* const new_slots[3],
                                             const std::uint32_t* const new_free_slots[3],
                                             const std::size_t new_free_count[3],
                                             std::vector<std::int32_t>* const previous_slots[3],
                                             cudaStream_t side_stream,
                                             const std::int32_t* const routed_ids[3],
                                             const int routed_values[3],
                                             void* done_device = nullptr,
                                             std::uint32_t done_generation = 0);
    [[nodiscard]] const void* split_offsets_device(ExpertMatrixRole role) const {
        const auto& bank = split_[split_index(role)];
        return bank.offsets_device ? bank.offsets_device->p : nullptr;
    }
    [[nodiscard]] std::span<const std::uint64_t> split_offsets_host(ExpertMatrixRole role) const {
        return split_[split_index(role)].offsets;
    }
    // Experts of this run the pool holds right now, and how many of this layer's routes it covered.
    [[nodiscard]] std::uint32_t split_resident_capacity(ExpertMatrixRole role) const noexcept;
    // task-57 P2f probe: the bank's slot bias/stride (what expand_split_from_device bakes at capture
    // time). A seat window move after a prefill changes the bias without touching the captured
    // kernel arguments; the pre-stage logs the pair before/after a re-pivot.
    [[nodiscard]] std::uint64_t split_slot_bias(ExpertMatrixRole role) const noexcept;
    [[nodiscard]] std::uint64_t split_slot_stride(ExpertMatrixRole role) const noexcept;
    // Experts the last publication put in the pool of this run (the mask's population less the
    // experts the pinned tier owns).
    [[nodiscard]] std::uint32_t split_resident(ExpertMatrixRole role) const noexcept {
        return split_banks_ ? split_[split_index(role)].resident : 0;
    }
    // port (sm_89): how many of this layer's gate-run routes the pinned tier served. The gate run is
    // the router's own matrix, so it is the one the [experts] line reports.
    [[nodiscard]] std::uint32_t split_host_routes() const noexcept { return split_host_routes_; }
    // task-19: the route-value denominator of that same gate run (top_k * tokens of the last
    // ensure_split). Both numbers let the controller keep a relative prefill host-alias signal
    // without baking in a measured percentage.
    [[nodiscard]] std::uint32_t split_route_values() const noexcept { return split_route_values_; }
    // P3: of this layer's gate-run routes, how many the CPU half owns (the cost model's answer on
    // the last ensure_split). Zero whenever NINFER_CPU_PATH_POLICY is off.
    [[nodiscard]] std::uint32_t split_cpu_routes() const noexcept { return split_cpu_routes_; }
    // Decision 2's actuator spoke for this layer: its misses are on the CPU mask, so the copy the
    // layer would have paid does not happen. Read once by ffn.cpp so the same event is not counted
    // twice (its own note is the shadow of a decision the stream has already taken).
    [[nodiscard]] bool layer_leg_acted() const noexcept { return layer_leg_acted_; }
    // What one run is described by: the artifact bank, its parent (metadata for a loader that names
    // the expert objects) and the per-expert geometry the operator sizes against.
    [[nodiscard]] const WeightBankLayout& split_layout(ExpertMatrixRole role) const {
        return split_[split_index(role)].desc.layout;
    }
    [[nodiscard]] const WeightGeometry& split_parent(ExpertMatrixRole role) const {
        return split_[split_index(role)].desc.parent;
    }
    [[nodiscard]] const WeightGeometry& split_expert_geometry(ExpertMatrixRole role) const {
        return split_[split_index(role)].expert;
    }
    [[nodiscard]] const std::vector<std::uint64_t>& split_objects(ExpertMatrixRole role) const {
        return split_[split_index(role)].desc.objects;
    }
    [[nodiscard]] const WeightGeometry& gate_up_parent() const noexcept { return gate_up_parent_; }
    [[nodiscard]] const WeightGeometry& down_parent() const noexcept { return down_parent_; }
    [[nodiscard]] const WeightBankLayout& gate_up_layout() const noexcept { return gate_up_; }
    [[nodiscard]] const WeightBankLayout& down_layout() const noexcept { return down_; }
    [[nodiscard]] const WeightGeometry& gate_up_expert_geometry() const noexcept {
        return gate_up_expert_;
    }
    [[nodiscard]] const WeightGeometry& down_expert_geometry() const noexcept {
        return down_expert_;
    }

    // port (sm_89): how many of the routed entries this bank published were already resident.
    // Observation only - nothing schedules on it yet - but it is the number a set, a prefetch
    // target and any future capture gate has to be judged by. It costs a handful of comparisons per
    // layer: the routes are already on the host for the residency decision.
    struct Coverage {
        std::uint64_t routes = 0;
        std::uint64_t inside = 0;
    };
    [[nodiscard]] Coverage coverage() const noexcept { return coverage_; }
    // Experts worth keeping in the warm tier: routed more than once and not in the Device set.
    //
    // The warm tier is a partition by probability, not a copy of everything the router touched: an
    // expert that has been routed once is a cold miss and belongs on disk, while one that keeps
    // coming back but does not fit the Device pool is exactly what RAM is for. `min_hits` is a count
    // of routes seen so far, not a byte threshold - it says "this one has proven it comes back".
    // Experts the pool dropped on the last ensure(): the warm tier admits from here rather than from
    // the routes, because these are the ones with a demonstrated short reuse distance.
    [[nodiscard]] std::span<const std::int32_t> demoted_this_step() const noexcept { return demoted_; }

    // port (sm_89): O1's miss counter. A predicted skip runs a layer without reading the ids back, so
    // "did the resident set really cover it?" cannot be answered from the mask - the mask is published
    // by the same decision that placed the routes, so asking it always answers yes (GH1's `no_miss`
    // read 100% for exactly that reason). The kernels add one per route they skip, into mapped host
    // memory, and the host reads the running total where it already synchronises. Off unless
    // NINFER_O1_MISS_COUNT is set: today it is an instrument that has to agree with the host's own
    // count, and it becomes a fast path only once the numbers say a prediction pays.
    [[nodiscard]] bool miss_count_enabled();
    [[nodiscard]] std::uint32_t* missed_routes_device();
    // The running total as the host reads it. Callers must have synchronised the stream first; the
    // value is a plain word in mapped memory, so the read is volatile rather than cached.
    [[nodiscard]] std::uint32_t missed_routes_total();
    // `reading` is the counter's running total; `host_layer` is what this layer's fetched ids said the
    // mask dropped. A reading's delta against the previous one is the previous call's layer, because
    // the read sits right after a fetch that only covered the layers before this one.
    void observe_missed(std::uint32_t reading, std::uint64_t host_layer, bool decode);
    struct MissTally {
        std::uint64_t device   = 0; // routes the Device half skipped, as read so far
        std::uint64_t host     = 0; // the same routes counted from the fetched ids
        std::uint64_t compared = 0; // decode layers, where the comparison is a gate
        std::uint64_t mismatch = 0; // readings where the two disagreed
        // A prefill layer can republish the resident set between the host's count and the kernel's
        // run, so the two are then not looking at the same mask. Reported, not gated: O1 replays a
        // decode step, and there the mask does not move underneath the comparison.
        std::uint64_t prefill_compared = 0;
        std::uint64_t prefill_mismatch = 0;
    };
    [[nodiscard]] const MissTally& miss_tally() const noexcept { return miss_tally_; }

    // O1 step 2's predictor, one bit per bank: whether this bank's layer covered its routes on the
    // previous step. Kept here because a bank sees exactly one layer per step, so "the same layer
    // last step" is the only history a bank has.
    void note_layer_covered(bool covered) noexcept { prev_covered_ = covered; }
    [[nodiscard]] bool predicted_covered() const noexcept { return prev_covered_; }

    [[nodiscard]] ExpertCache::UploadSourceStats upload_source_stats() const {
        return cache_->upload_sources();
    }
    void warm_candidates(std::span<const std::int32_t> routes, std::vector<std::int32_t>& out,
                         float min_hits) const {
        out.clear();
        if (hot_score_.size() != static_cast<std::size_t>(count_)) { return; }
        for (const auto route : routes) {
            const auto expert = static_cast<std::size_t>(route);
            if (expert >= hot_score_.size()) { continue; }
            if (hot_score_[expert] < min_hits) { continue; }
            out.push_back(route);
        }
        std::sort(out.begin(), out.end());
        out.erase(std::unique(out.begin(), out.end()), out.end());
    }
    // GH1 rates, for the policy controller: static = the set did not move this step, no_miss = every
    // route was already in the pool, capturable = the step did not take the split path at all.
    // Denominator is gh1_calls_. Negative means "not measured yet", never zero.
    //
    // port (sm_89): Q20 adds a fourth rate, and it is a different question from `capturable`.
    //
    //   capturable : the layer FITS - the pool could hold every expert it routed to. On an 8 GiB
    //                pool that is 0% by construction (106 slots against 256 experts a bank), so it
    //                says nothing about the work Q20 does. It is a capacity statement.
    //   capt_free  : the layer NEEDED NOTHING FROM THE HOST - no route read-back, no offset/mask
    //                publication, no upload waited on. This is the one a capture and the "clean
    //                step" gate are about, and the one F3 was really reporting when it printed 0%.
    //
    // Two numbers, one denominator. Reporting only `capturable` is what let "0% capturable" stand in
    // for "the layer needs the host", which is false at 16 GiB and true at 8 GiB for different
    // reasons.
    struct Gh1Rates {
        double static_pct      = -1.0;
        double no_miss_pct     = -1.0;
        double capturable_pct  = -1.0;
        double capt_free_pct   = -1.0;
        // Q20: GC2's precondition, counted rather than asserted. A whole-layer graph needs BOTH the
        // capacity statement and the execution statement to hold on the same layer - the pool could
        // hold it AND the layer asked the host for nothing. On 8 GiB these two fail for different
        // reasons (106 slots vs 256 experts; a read-back every layer), and this is the number that
        // says so in one place. Any value short of 100% means "a captured whole layer would replay a
        // table that is not the one it was captured with".
        double capt_ready_pct  = -1.0;
    };
    // Share of layers that are covered when the previous layer was covered - the speculative skip's
    // expected hit rate. Negative when there is no sample yet.
    [[nodiscard]] double covered_predictor_rate() const noexcept {
        if (predict_trials_ == 0) { return -1.0; }
        return static_cast<double>(predict_hits_) / static_cast<double>(predict_trials_);
    }
    [[nodiscard]] Gh1Rates gh1_rates() const noexcept {
        Gh1Rates rates;
        if (gh1_calls_ == 0) { return rates; }
        const auto denom     = static_cast<double>(gh1_calls_);
        rates.static_pct     = 100.0 * static_cast<double>(gh1_static_calls_) / denom;
        rates.no_miss_pct    = 100.0 * static_cast<double>(gh1_no_miss_calls_) / denom;
        rates.capturable_pct = 100.0 * static_cast<double>(gh1_calls_ - gh1_split_calls_) / denom;
        rates.capt_free_pct  = 100.0 * static_cast<double>(gh1_capt_free_calls_) / denom;
        rates.capt_ready_pct = 100.0 * static_cast<double>(gh1_capt_ready_calls_) / denom;
        return rates;
    }
    // port (sm_89): what the last ensure() call spent, split by node, so the layer timeline can say
    // where a split token goes instead of folding routing, layout and upload into one number. The
    // clocks are taken unconditionally - three steady_clock reads per layer - and only the reporting
    // is gated on NINFER_SPLIT_TIMING.
    struct StepCost {
        double route_ms  = 0.0; // the route ids, only when the caller has none to hand over
        double layout_ms = 0.0; // hot set, slot publish, mask and offset tables
        double upload_ms = 0.0; // prepare + wait_for_progress
        // ledger 105: observation only. The publish leg of `layout_ms` on the gate/up/down form -
        // the host-side table build, the 2 KiB placement H2D and the moe_expand_expert_placements
        // submission, for all three runs. ffn's `route.table` timer reads it, because the [ffn]
        // `route` bucket is where a layer's host round trip used to be summarised. Zero on every
        // path that publishes nothing (the covered shortcut and the fused form).
        double publish_ms = 0.0;
        std::uint32_t uploaded = 0; // experts actually moved into the pool on this layer
        // P3: the PCIe bytes this layer actually moved (the routes left out for the CPU half are
        // subtracted by construction, because they are never put on the upload list). Printed per
        // layer by the [cpu-path] line; zero whenever the path is off.
        std::uint64_t upload_bytes = 0;
    };
    [[nodiscard]] StepCost last_cost() const noexcept { return last_cost_; }
    // port (sm_89): how many slots a frozen set must leave free. Measured on real text, a token
    // misses 0.57 experts a layer at 163 slots (p99 = 3) and 0.91 at 109 (p99 = 4), so a percentage
    // of the pool over-reserves badly at the large end - 15% of 163 is 24 slots for a p99 of 3 -
    // while a fixed few is enough everywhere. This is the p99 of the tracked distribution.
    [[nodiscard]] std::uint32_t spill_slots(std::uint32_t capacity) const noexcept;
    // One window of samples moves the measured size, and only when it differs by more than a quarter
    // of the current value. Called where the histogram is sampled (once per decode layer).
    void refresh_spill_measure(std::uint32_t capacity) noexcept;
    void reset_coverage() noexcept { coverage_ = Coverage{}; }
    // P1: the freeze is a placement policy, not a constant. These are the knobs a controller will
    // drive; the environment only sets their initial values.
    //
    //   freeze_after     ensure() calls of warm-up before the set is chosen (0 = never freeze)
    //   reselect_after   ensure() calls in the frozen state before it is chosen again (0 = never)
    //   thaw_on_request  a new request clears the placement and re-warms from its own traffic
    struct FreezePolicy {
        std::uint32_t freeze_after    = 4;
        std::uint32_t reselect_after  = 0;
        bool          thaw_on_request = false;
    };
    void set_freeze_policy(const FreezePolicy& policy);
    [[nodiscard]] FreezePolicy freeze_policy() const noexcept;
    // Called by the serving layer at a request boundary. Thaws only when the policy says so; the
    // layer then re-freezes after `freeze_after` calls of the new request's traffic.
    void note_request_begin();
    // Clear the frozen placement now. The Device set follows the router again and the host stripe
    // returns to warm-up; the next freeze installs a new one.
    void thaw();
    [[nodiscard]] bool frozen() const noexcept { return frozen_; }
    [[nodiscard]] bool freeze_mode() const noexcept { return freeze_mode_; }
    // v8 9.2 row 3: whether ANY freeze mechanism is armed on this stream - the host-freeze mode or
    // the measured rule (NINFER_FREEZE_RULE / the old NINFER_FREEZE_ON_NO_MISS name). The
    // controller uses this to mark its freeze actuator live and mirror the real state instead of
    // reporting a shadow decision next to a mechanism that is actually deciding.
    [[nodiscard]] bool freeze_armed() const noexcept;
    // The layer can run without `fetch_host_routed`: the frozen device set plus S cover the bank and
    // the table of that placement is on the Device. ffn reads this once per layer; it is the only
    // place the ~0.5 ms read-back can be removed.
    [[nodiscard]] bool static_covered() const noexcept {
        return freeze_covers_all_ && freeze_table_published_;
    }
    // Reserved for a captured expert table: a capture cannot read a host tally, so that design has
    // to count its misses on the device. Null until such a capture exists.
    [[nodiscard]] const std::uint32_t* device_miss_counter() const noexcept { return nullptr; }

    // port (sm_89): Q68b. The experts this layer's router would pick if it saw the previous layer's
    // residual stream. The prediction is made where the router lives (ffn), and this is where it is
    // consumed: the read-ahead asks for "predicted and not resident" instead of "historically hot".
    void set_predicted(std::vector<std::int32_t> ids) {
        predicted_               = std::move(ids);
        predicted_device_active_ = false;
        predicted_device_count_  = 0;
    }

    // S3-1: the same hand-off without the host ever seeing the ids. The router already wrote them on
    // the Device, and reading them back costs a `cudaStreamSynchronize` per layer - which waits for
    // the whole layer to drain, so the host cannot run ahead into the next one. The copy below is
    // Device-to-Device on the caller's stream into a buffer this stream owns, which is what makes the
    // hand-off valid: the workspace arena the router wrote into is recycled by the next layer, and the
    // ids have to outlive that.
    //
    // Returns false (and counts it) when the buffer cannot be had or the copy is refused; the caller
    // then has no prediction rather than a stale one.
    bool set_predicted_device(const std::int32_t* ids, std::int32_t count, cudaStream_t stream);
    [[nodiscard]] bool predicted_is_device() const noexcept { return predicted_device_active_; }
    [[nodiscard]] bool predicted_empty() const noexcept { return predicted_.empty(); }
    [[nodiscard]] std::int32_t predicted_device_count() const noexcept {
        return predicted_device_count_;
    }
    [[nodiscard]] std::uint64_t predicted_device_handoffs() const noexcept {
        return predicted_device_handoffs_;
    }
    [[nodiscard]] std::uint64_t predicted_device_failures() const noexcept {
        return predicted_device_failures_;
    }
    [[nodiscard]] const std::int32_t* predicted_device_ids() const noexcept {
        return predicted_ids_device_ ? static_cast<const std::int32_t*>(predicted_ids_device_->p)
                                     : nullptr;
    }

    // Q30/P6: put the prediction into the Device region NOW, at the end of the layer that made it.
    // Placing it at the next layer's ensure() is structurally useless - by then that layer's routes
    // are known, so "predicted and not resident" is just the demand set. Here the copy is queued
    // between the layers, and the next layer's table publish picks the new rows up.
    void stage_predicted(cudaStream_t stream);

    // P2.2: the Device half of the same hand-off. `set_predicted_device` keeps the ids off the host, so
    // the region's fill had no decision maker and placed nothing (`[pf-region] hits=0`); this launches
    // the selector that decides which predicted experts are worth a region slot and which slot each
    // one takes, and leaves the answer in Device memory. The host applies it at the next layer's own
    // synchronise (`prefetch_fill_apply`), so the hand-off costs no new wait.
    //
    // What is Device-side: the ids (never copied), the "already addressable" test (against this run's
    // placement mirror), the ring cursor (a Device word), and the pair list. What is not: the byte
    // copy, which stays on the pool's upload path - the only Device-addressable source is the pinned
    // host tier, and an expert the tier holds is already addressed without a copy.
    void stage_predicted_device(cudaStream_t stream);
    // The drain, split like the prediction ring's: the copies are queued in front of the layer's own
    // route synchronise, and the adoption reads the pinned landing bytes after it.
    void prefetch_fill_begin_fetch(cudaStream_t stream);
    // Records what the Device decided and returns the keys whose bytes still have to move (the caller
    // merges them into its upload list). Refuses a pair that names anything but this bank's own
    // region slot - see ExpertCache::adopt_prefetch_placements.
    void prefetch_fill_apply();
    // port (sm_89): P1 - the prediction hand-off as a ring (ops::moe_pred_ring_write).
    //
    // S3's single buffer answers "what did the producer last write"; a pipeline needs "which entry is
    // the one produced for the layer I am placing". The ring adds the head counter and the entry's own
    // sequence, so the host can tell an entry it already drained from a new one, and can count what it
    // missed instead of placing a stale set.
    //
    // Armed by NINFER_PRED_RING=1 only: the S3 arms stay the A/B, and the default path (no
    // NINFER_PREFETCH*/SLOT_LOOKUP) never allocates, copies or launches anything here.
    [[nodiscard]] bool pred_ring_armed() const noexcept;
    // Producer side, called on the layer that made the guess with the entry's target = this stream.
    // The ring's geometry comes from the guess itself (its id count) and from the pool's layer count
    // (depth), so neither is written down. Returns false and counts when the entry cannot be written.
    bool pred_ring_write(const std::int32_t* ids, std::int32_t count, std::uint32_t source_bank,
                         std::uint32_t layer, cudaStream_t stream);
    // Consumer side, split in two halves so the read costs no synchronise of its own: the copies are
    // enqueued here, in front of the layer's own existing cudaStreamSynchronize, and `complete()` reads
    // the pinned landing bytes after that call. Nothing waits on the ring itself.
    void pred_ring_begin_fetch(cudaStream_t stream);
    // Returns how many ids the ring delivered, and appends them to `ids`. Zero means "no entry"
    // (first layer, producer off, or the ring was drained empty). `expected` is what this layer's own
    // route grid says a guess carries (top_k times the tokens it ran); a delivery that disagrees is
    // counted as a lost id, separately from the guess being wrong.
    std::int32_t pred_ring_complete(std::vector<std::int32_t>& ids, std::int32_t expected);
    // P2: the second signal source - this layer's own routes on the previous step, available on the
    // host before the layer runs, which is what lets the fill be queued while the PREVIOUS layer's
    // kernels execute. `note_routes` records a layer's set (deduplicated, sorted) at its ensure();
    // `stage_history` hands the recorded set to the region through the existing host-form fill.
    void note_routes(std::span<const std::int32_t> ids);
    void stage_history(cudaStream_t stream);
    struct PredRingStats {
        std::uint64_t entries_written = 0;
        std::uint64_t ids_written     = 0;
        std::uint64_t entries_drained = 0;
        std::uint64_t ids_drained     = 0;
        std::uint64_t empty_fetches   = 0; // layers that found no entry to drain
        std::uint64_t dropped         = 0; // entries the consumer never saw (producer outran it)
        std::uint64_t stale           = 0; // slots whose sequence no longer matches the ticket
        std::uint64_t truncated       = 0; // a guess wider than an entry
        std::uint64_t wrong_target    = 0; // an entry addressed to another layer
        std::uint64_t out_of_range    = 0; // an id outside this bank's expert range
        std::uint64_t count_mismatch  = 0; // drained ids != what this layer expects to predict
        std::uint64_t copy_failures   = 0;
        std::uint64_t head            = 0; // the producer's counter as last read
    };
    [[nodiscard]] PredRingStats pred_ring_stats() const noexcept { return ring_stats_; }
    [[nodiscard]] std::uint32_t pred_ring_depth() const noexcept { return ring_depth_; }
    [[nodiscard]] std::uint32_t pred_ring_id_capacity() const noexcept { return ring_id_capacity_; }

    // Routes a layer actually found in the region since the last call (the prediction's numerator).
    [[nodiscard]] std::uint64_t take_prefetch_hits() noexcept {
        const auto taken = prefetch_hits_;
        prefetch_hits_   = 0;
        return taken;
    }

    // P1 route-sync: the upload leg's own stream (lazily created).
    cudaStream_t upload_stream();

private:
    std::uint32_t count_          = 0;
    WeightBankLayout gate_up_;
    WeightBankLayout down_;
    WeightGeometry gate_up_parent_;
    WeightGeometry down_parent_;
    WeightGeometry gate_up_expert_;
    WeightGeometry down_expert_;
    std::vector<std::uint64_t> gate_up_objects_;
    std::vector<std::uint64_t> down_objects_;
    bool per_expert_objects_ = false;

    // port (sm_89): A3b. The per-bank generation a Device table actually holds, set only when the
    // driver accepted the publish. Compared before the kernels read the tables; a mismatch means a
    // publication did not land, and computing on it would be a silent wrong token.
    static constexpr std::uint64_t kTableUnknown = ~std::uint64_t{0};
    // port (sm_89): the split form. One record per matrix: what the artifact says (desc), which
    // cache run it lives in (bank), the entry image inside that run (entry), and the per-expert
    // tables this stream publishes into it (offsets/mask + their Device copies). The three records
    // are independent on purpose - the q6 down run is priced at its own stride and can hold fewer
    // experts than the q4 gate/up runs, so no field is shared between them.
    struct SplitRun {
        ExpertMatrixBankDesc desc;
        WeightGeometry expert;
        std::uint32_t bank = 0;
        ExpertBankLayout entry{};
        std::vector<std::uint64_t> offsets;
        std::vector<std::int32_t> mask;
        std::unique_ptr<DeviceBuffer> offsets_device;
        std::unique_ptr<DeviceBuffer> mask_device;
        // What this run's Device tables hold, and what the publisher last recorded: the A3b check
        // compares the first against the cache's generation of THIS bank.
        std::uint64_t table_hot = kTableUnknown;
        std::uint64_t table_step = kTableUnknown;
        std::uint64_t table_prefetch = kTableUnknown;
        std::uint64_t pub_hot = 0;
        std::uint64_t pub_step = 0;
        std::uint64_t pub_prefetch = 0;
        // Host-tier slot/layout generations and mode of the last full publication, so a
        // graph-doorbell decode step can skip the 256-expert rescan when neither the pool's
        // slot map nor this bank's host seats moved since that publication.
        std::uint64_t pub_host_slot = 0;
        std::uint64_t pub_host_layout = 0;
        bool pub_placement_host = false;
        bool pub_ring_active = false;
        bool published = false;
        bool attached = false;
        // Per-run residency the last publication carried, so an eviction is observable.
        std::uint32_t resident = 0;

        // port (sm_89): GH3's placement word for THIS run - "pool slot", "pinned tier | slot" or
        // "absent" - and the tables derived from it. One word per expert is the whole publication:
        // `moe_expand_expert_placements` turns it into this run's offsets/mask and (when the tier can
        // be addressed) its host offsets/flags, on the Device, with this run's pool stride and bias.
        std::vector<std::uint32_t> placement;
        std::vector<std::uint32_t> placement_published;
        std::vector<std::int32_t> pool_slot;    // this run's slot per expert, -1 when absent
        std::vector<std::uint32_t> host_slots;  // one snapshot of the tier, under its lock
        std::vector<std::uint32_t> placed_slots; // tier slots this layer's table names, held for it
        std::vector<std::int32_t> host_flags;
        std::unique_ptr<DeviceBuffer> placement_device;
        std::unique_ptr<DeviceBuffer> host_offsets_device;
        std::unique_ptr<DeviceBuffer> host_flags_device;
        std::unique_ptr<PinnedHostBuffer> placement_stage[2];
        int placement_stage_next = 0;
        // Where each plane starts inside a tier slot, so the Device bases are
        // arena_device_base() + offset. One set per run: the q6 down run's planes are not the q4
        // pair's.
        std::uint64_t host_plane[3] = {};
        std::uint64_t host_high_bytes = 0;
        // Whether the tier publishes a scales plane: an entry whose scales live inside the code
        // blocks has none, and a null plane must stay null through the offset addition below.
        std::uint64_t host_scales_bytes = 0;
        bool host_leg = false; // this run's views carry the pinned-tier addressing
        // Ledger 294: the independent ring's third leg for THIS run. The per-expert table is owned
        // by the cache now (allocated once with the ring, Device-resident), so the stream only
        // points its view at it; there is no per-layer allocation or upload here.
        // "The Device holds a placement this stream published": the first layer has to publish even
        // when the new word happens to equal the empty table the bank was attached with.
        bool placement_published_once = false;
        std::uint32_t host_routes = 0; // of the last layer's routes, how many this run served from RAM
    };
    bool split_banks_ = false;
    // Ledger 294: NINFER_RING2's third leg. `ring_view_on_` is decided once (the probe allocated the
    // ring and the pool does not hold every layer); `ring_layer_active_` says whether THIS layer's
    // feed ran and its tables were published - a captured layer cannot take the sync the feed
    // needs, so it turns the leg off for that call rather than reading a stale half.
    bool ring_view_on_ = false;
    bool ring_layer_active_ = false;
    // Graph decode placement fast path: the last refresh verified every run without a publish,
    // with permanent host seats, no ring layer active and no prefetch region, at these global
    // generations. Nothing can have moved until one of the generations changes.
    bool refresh_all_fast_ = false;
    std::uint64_t refresh_fast_host_slots_ = 0;
    std::uint64_t refresh_fast_host_layout_ = 0;
    std::uint64_t refresh_fast_cache_layout_ = 0;
    // V13 P3f: "fed" now lives on ExpertCache (ring_layer_fed/mark_ring_layer_fed) - the model owns
    // several ExpertStreams, and a per-stream bitmap made each of them feed every layer.
    std::array<SplitRun, 3> split_{};
    // port (sm_89), P5.2: the layer's three-run table expansion as one launch. Each run that changed
    // stages its arguments here; the third run's publish flushes them together (the gate/up/down
    // publishes happen back-to-back on one stream, before any kernel reads the tables). Off with
    // NINFER_EXPAND_GROUP=0, which restores the per-run launches.
    struct PendingExpand {
        bool armed = false;
        ops::ExpertPlacementRun run{};
    };
    std::array<PendingExpand, 3> pending_expand_{};
    // Issues one batched expansion for every run a publish staged since the last flush.
    void flush_pending_expands(cudaStream_t stream);
    static constexpr std::size_t split_index(ExpertMatrixRole role) noexcept {
        return static_cast<std::size_t>(role);
    }
    [[nodiscard]] const ExpertMatrixBankDesc& split_desc(ExpertMatrixRole role) const;
    [[nodiscard]] const ExpertMatrixDeviceView& view_for(std::size_t index) const noexcept;
    [[nodiscard]] ExpertMatrixDeviceView& mutable_view(std::size_t index) noexcept;
    // Shared constructor body: the ranking buffer, the per-expert keys and the policy switches.
    void init_stream_state();
    void attach_split_one(std::size_t index, ExpertCache& cache, std::uint32_t bank,
                          const ExpertBankLayout& entry);
    // The three-run layer: placement, per-run publication, one batched upload and the staleness
    // check. Called from ensure() when split_banks() holds; the fused path never enters it.
    bool ensure_split(const void* device_ids, std::int32_t top_k, std::int32_t tokens,
                      cudaStream_t stream, const std::int32_t* host_ids,
                      std::uint32_t adaptive_count_weight = 0U);
    // port (sm_89): one run of the three-run layer: its pool set is installed, the tier is asked to
    // hold what the pool will not, and the placement word is expanded into this run's four tables.
    void publish_split_run(std::size_t index, cudaStream_t stream, bool placement_mode);
    // NINFER_PREFILL_HOST_STAGE (opt-in; general prefill spill staging): copy the mapped-host
    // experts of a wide prefill layer into a bounded device scratch arena and repoint this layer's
    // host-leg view at the copy. Placement/addressing only; the bytes, offsets and kernel are
    // unchanged. Restores itself naturally on the next publish (decode pivot republishes the
    // host-arena bases). No-op when disabled, when nothing spills, or when allocation is refused.
    void stage_prefill_host_layer(const std::int32_t* route_ids, std::size_t values,
                                  cudaStream_t stream);
    // The frozen pool set, chosen once per boundary from the decayed ranking and held per run.
    void freeze_split(cudaStream_t stream);
    void rebase_split();
    // Tier routes per run: the distinct routes this run's pool will not hold. Empty when no tier is
    // attached. Filled by ensure_split, consumed by the fill.
    std::array<std::vector<std::int32_t>, 3> split_host_targets_;
    // port (sm_89), P3: the experts the layer's CPU half owns this step, one flag per expert. The
    // ratio that fills it is a result of the cost model (cpu_path_policy.h decision 3), not a
    // constant: ensure_split asks, and the answer is a count of this layer's routes. Membership has
    // exactly two consequences, both applied at one place each - the route is left out of the
    // upload list (no PCIe traffic), and publish_split_run keeps it out of the placement word (so
    // neither the pool nor the pinned tier hands the Device an address for it). The CPU half reads
    // the same entry images from the tier, which is why the entry must still be filled there.
    // Empty when the policy is off, and every branch that reads it is written so empty means the
    // pre-P3 behaviour bit for bit.
    std::array<std::vector<std::uint8_t>, 3> split_cpu_only_;
    std::uint32_t split_cpu_routes_ = 0;
    // Decision 2's actuator answered for THIS layer: the misses were put on the mask above, so the
    // layer's copy bill is already zero for them. ffn.cpp reads this to know that its own shadow note
    // would be the same event counted twice, and the panel reads the ledger's acted counters instead.
    bool layer_leg_acted_ = false;
    std::array<std::vector<std::uint32_t>, 3> split_frozen_; // per run, when frozen_
    // port (sm_89): last layer's installed set, per run. A decode step starts from it and adds this
    // step's routes, rather than re-scanning 512 slots per run and re-sorting the score every layer.
    std::array<std::vector<std::uint32_t>, 3> split_prev_;
    // port (sm_89): the ring's candidate table per run, in the Device's own addressing: expert ->
    // tier slot, kAbsentSlot where that run's tier holds nothing. It is the split form's answer to
    // the fused form's static candidate table - the tier slots this layer's own fill just placed -
    // and it is what device_admit_ring reads to decide which non-resident route it can copy in.
    std::array<std::vector<std::uint32_t>, 3> split_ring_candidates_;
    std::uint32_t split_host_routes_ = 0;
    std::uint32_t split_route_values_ = 0;

    ExpertCache* cache_ = nullptr;
    HostExpertResidency* host_ = nullptr;

    // NINFER_TIER_RESET (Strata v0.2.49 b08e6074c): the pool residency the first request saw,
    // per run (split: gate/up/down; fused: index 0). Captured at the first request boundary and
    // put back by ExpertCache::reset_seat_state before every later request starts, so a request
    // repeats the first one's expert set even while the adaptive tier keeps running. Armed only
    // when NINFER_TIER_RESET is truthy; untouched (and zero cost) on the default path.
    struct TierResetSeat {
        std::vector<std::int32_t> slots;
        std::vector<std::uint32_t> free_list;
        std::uint32_t capacity = 0;
        bool captured          = false;
    };
    std::array<TierResetSeat, 3> tier_reset_seats_{};
    void tier_reset_at_request_begin();

    // port (sm_89): the experts this bank routed on its previous small-batch step (D1's selection).
    //
    // The decayed score ranks what this bank has been using, and what it has been using is what the
    // pool already holds - prefetching that is prefetching into a hit. The conversation repeats
    // itself token to token, so the previous step's routes are the ones most likely to be wanted
    // again after an eviction, and they are the ones a read-ahead should fetch.
    std::vector<std::int32_t> prev_routes_;
    // devroute (stage 1): the prediction is the last decode step's route list for THIS layer's bank
    // (the same grid, never a guess about it), and the verdict is one mapped word the probe kernel
    // adds to. Both are allocated on first use, so a run that never enables the arm never pays for
    // them and a stream that never sees a decode step keeps the vector empty.
    bool devroute_ready_ = false;
    bool devroute_predicted_ = false;
    std::vector<std::int32_t> devroute_prediction_;
    std::vector<std::int32_t> devroute_previous_;
    std::vector<std::vector<std::int32_t>> devroute_history_;
    std::unique_ptr<PinnedHostBuffer> devroute_miss_word_;
    std::uint32_t* devroute_miss_word_host_ = nullptr;
    std::uint32_t* devroute_miss_word_device_ = nullptr;
    std::unique_ptr<PinnedHostBuffer> devroute_miss_keys_buffer_;
    std::int32_t* devroute_miss_keys_host_ = nullptr;
    std::int32_t* devroute_miss_keys_device_ = nullptr;
    std::int32_t devroute_miss_capacity_ = 0;
    cudaEvent_t devroute_verdict_event_ = nullptr;
    std::uint64_t devroute_layers_ = 0;
    std::uint64_t devroute_misses_ = 0;
    std::vector<std::int32_t> predicted_;
    // S3-1: the prediction as produced, before any host sees it. Owned here rather than borrowed from
    // the layer's workspace arena, whose lifetime is the layer that computed it.
    std::unique_ptr<DeviceBuffer> predicted_ids_device_;
    std::int32_t predicted_device_count_      = 0;
    bool predicted_device_active_             = false;
    std::uint64_t predicted_device_handoffs_  = 0;
    std::uint64_t predicted_device_failures_  = 0;
    // What the Device form actually managed to do with a prediction, per layer that had one. These
    // are the numbers S3-4 reports: resolving the ids against the pool's mirror is on the Device, and
    // the fill is counted separately because on this form it does not happen (see stage_predicted).
    std::uint64_t predicted_layers_           = 0;
    std::uint64_t predicted_runs_resolved_    = 0;
    std::uint64_t predicted_runs_filled_      = 0;
    std::uint64_t predicted_fill_failures_    = 0;
    std::uint64_t predicted_run_mismatches_   = 0;
    // C3/C4: layers whose prediction was REFUSED because the controller's plan said so (slots
    // computed to zero, or a cutoff of zero layers). Counted apart from a fill that failed, because
    // "the region was shut" and "the region was open and could not place" are different findings.
    std::uint64_t predicted_shut_layers_      = 0;
    // C2: a region owner that names an expert whose placement slot has since moved or gone. That is a
    // stale region row (normal: the resident set is recomputed every layer and a prediction is not a
    // member of it), not two spaces used as one - counted apart so the mix counter means what it says.
    std::uint64_t prefetch_region_stale_      = 0;
    // The model's routing width, recorded by the last ensure(). Used by the prefetch port, which runs
    // outside the layer that knows it; 0 means "no layer has run yet".
    std::int32_t  top_k_ = 0;
    std::uint64_t prefetch_out_of_range_      = 0;
    std::weak_ptr<HostExpertResidency> host_weak_;
    std::uint32_t bank_ = 0;
    // A1: the three segments' versions as this bank's Device tables hold them. The check at the end
    // of a layer compares all three; the hot one is what an epoch-boundary re-placement moves, so a
    // boundary publish cannot be mistaken for a per-step staleness.
    std::uint64_t table_hot_      = 0;
    std::uint64_t table_step_     = 0;
    std::uint64_t table_prefetch_ = 0;
    // What the publisher last recorded, per instance. The check compares these against the cache.
    std::uint64_t pub_hot_      = 0;
    std::uint64_t pub_step_     = 0;
    std::uint64_t pub_prefetch_ = 0;
    bool published_once_        = false;
    // port (sm_89): D1 read-ahead counter (see the call site).
    std::uint64_t prefetch_calls_ = 0;   // experts
    std::uint64_t prefetch_batches_ = 0; // layers that prefetched
    std::uint64_t prefetch_recent_ = 0;  // of those experts, how many came from the previous step
    std::uint64_t prefetch_predicted_ = 0; // ... and how many from the router prediction (Q68b)
    // A1: the largest single table publication, in bytes. The plan's bar is 128 B per step, so this
    // has to be visible before the R1/R2 split can be judged: one full-bank publish is 2 KiB
    // (256 experts x (8 B offset + 4 B mask)), which is 16x the bar by itself.
    std::uint64_t publish_bytes_max_ = 0;
    // Q30/P6: the Device-target side of the prediction - how many predicted experts the pool did not
    // already hold (the delta the region is sized for) and how many the region took.
    std::uint64_t prefetch_delta_  = 0;
    std::uint64_t prefetch_placed_ = 0;
    // Routes served from the prediction region. Placements count work; this counts value, and it is
    // the number that decides whether the region is sized right (or should be zero).
    std::uint64_t prefetch_hits_ = 0;
    // Never reset: /control/state's region hit rate must survive take_prefetch_hits().
    std::uint64_t prefetch_hits_cumulative_ = 0;
    // S3-4: the denominator of the region's hit rate - the routes the hit loop actually examined. It
    // is not `prefetch_calls_` (that is the warm tier's ask count, zero unless NINFER_PREFETCH is on),
    // which is why the printed rate used to be 0/0.
    std::uint64_t prefetch_route_samples_ = 0;
    // S3-4: how often the guess itself was right (predicted ids that this layer then routed to), so a
    // near-zero region hit rate can be attributed to the prediction or to the fill.
    std::uint64_t prediction_layers_checked_ = 0;
    std::uint64_t prediction_ids_seen_       = 0;
    std::uint64_t prediction_overlap_        = 0;
    // Q30/P6: how many experts one read-ahead was asked for (the delta), summed over the layers that
    // asked. Together with `prefetch_calls_` this gives the per-layer ask, which is the number the
    // job granularity and the budget have to be sized from.
    std::uint64_t prefetch_target_ = 0;
    // C5: experts whose read the prediction's fill handed to the read-ahead worker (`queue_prefetch_fill`).
    // It is the delta the fill would otherwise have read in front of the copy, so the queue's own
    // enqueue/ran/expired counters can be read against a number this path produced.
    std::uint64_t prefetch_queued_ = 0;
    // P6/step 5: routes served by each structure. They sum to the routed experts counted, which is
    // what makes the split checkable instead of decorative.
    std::uint64_t route_hot_      = 0; // the epoch's hot set
    std::uint64_t route_ring_     = 0; // resident, but not chosen by this epoch
    std::uint64_t route_prefetch_ = 0; // the prediction region
    std::uint64_t route_host_     = 0; // the pinned host tier, read by the Device (Q20 second leg)
    std::uint64_t route_cpu_      = 0; // neither: the CPU half computed it
    // Where the hot set ends inside `resident_order_` (hot first, then the ring). Stored because the
    // attribution pass runs outside the scope that computes it.
    std::size_t hot_cap_ = 0;
    // A1 needs the two segments apart, because they answer different questions: the R1 segment moves
    // at an epoch boundary (a large publish, once per 64 steps) and only the per-step part is bounded
    // by the 128 B bar. Classified by the number of experts that moved - a boundary re-placement
    // moves a set, a ring swap moves one or two.
    std::uint64_t publish_bytes_step_max_ = 0;
    ExpertBankLayout entry_{};
    // port (sm_89): the pool holds every layer at once, so this bank's window is fixed and no
    // per-step routing decision - and therefore no host round trip - is needed.
    bool pinned_ = false;
    void rebase_window();
    // Q20: the Device picks this layer's ring members and names their ring slots. The host drains
    // the descriptor queue, copies the pinned candidate bytes and adopts the pairs. Returns how many
    // admissions were applied. `wanted`/`chosen` are extended so set_resident keeps them.
    //
    // `bank` names the run: the gate/up/down form calls this once per matrix, each with its own
    // candidate table (`tier_candidates`: expert -> host slot, taken from that run's own fill) and
    // its own ring window, while the fused form passes its single bank and lets the call fall back
    // to the static candidate table it publishes for that bank.
    std::size_t device_admit_ring(const void* device_ids, std::int32_t values,
                                  std::uint32_t bank, std::uint32_t ring_base,
                                  std::uint32_t ring_slots,
                                  cudaStream_t stream, std::vector<std::uint32_t>& wanted,
                                  std::vector<bool>& chosen,
                                  const std::vector<std::uint32_t>* tier_candidates = nullptr);
    // Q20 static path: at an epoch boundary fill a per-bank static candidate set in the warm tier
    // and publish its whole slot table to the Device once. The table carries the warm tier's slot
    // generation; if any bank's fill moves a slot, the next admission sees the mismatch and
    // refreshes before naming a host slot.
    void refresh_static_candidates();
    // The per-bank quota the static stripe is configured with, in one place: attach_host() has to
    // install the stripe before the first fill (a stripe configured afterwards leaves the dynamic
    // bump pointer past its new base), and the refresh asks for the same number.
    [[nodiscard]] std::uint32_t static_quota() const;
    // Copy this bank's whole warm slot table to the Device in one go, stamp it with the tier's
    // current slot generation, and return how many experts it holds. Every fill in the tier bumps
    // that generation, so the copy is only trusted until the next fill.
    std::uint32_t publish_static_table();
    // port (sm_89): decayed per-expert route counts. A pool that cannot hold a whole layer keeps
    // the top entries of this instead of whatever the current step happened to route to, which
    // used to replace all eight experts on every token and make the hot set useless.
    std::vector<float> hot_score_;
    // V10-14: the same prior, as ranks (`cold_rank_[expert]` = position in the model's row,
    // kNoColdPriority when the model carries none). Read only by `precedes()`'s tie-break, so it can
    // never move an expert that has been observed. Empty on every model without a calibration.
    std::vector<std::uint32_t> cold_rank_;
    std::vector<std::int32_t> demoted_;
    // Predictor scoreboard for O1's speculative skip: if the previous layer was fully covered, how
    // often is this one too? That ratio is the repair rate a speculative design would pay, and it is
    // the number that decides whether skipping the read-back is worth its complexity.
    bool last_covered_             = false;
    std::uint64_t predict_trials_  = 0;
    std::uint64_t predict_hits_    = 0;
    // llama.cpp-style SLRU over slot ids (src/llama-moe-cache.cpp:16-121): a probation list and a
    // protected half. A hit promotes the slot, a miss takes the probation head while skipping the
    // experts this step needs, and a slot that keeps its expert keeps its number, so republishing
    // the table does not move it. The policy is opt-in (NINFER_EXPERT_POLICY=slru) because the
    // score fill it replaces is what the measured streaming numbers were taken with.
    bool slru_policy_ = false;
    // switch to the whole-pool SLRU once a step is six lanes wide; NINFER_EXPERT_AUTO_SLRU=0 pins
    // the default policy at every width
    bool auto_slru_ = false;
    // opt-in region split (hot + dedicated spill ring); the default policy is unchanged until it
    // is measured against the report's numbers
    bool regions_ = false;
    // Epoch-static hot region (NINFER_EXPERT_EPOCH=<steps>): the hot list is rebuilt only at an
    // epoch boundary from the load window, so the table cannot churn per step.
    std::uint32_t epoch_steps_ = 0;
    std::uint32_t step_in_epoch_ = 0;
    std::uint64_t epochs_ = 0;
    std::vector<float> load_window_;
    std::vector<std::uint32_t> hot_list_;
    std::vector<std::uint32_t> slru_expert_;   // hot region, kEmpty when free
    std::vector<std::int32_t> slru_of_expert_; // count_, -1 when not resident
    std::vector<std::uint8_t> slru_protected_;
    std::uint32_t slru_n_protected_ = 0;
    // Promotion and demotion between the regions: an expert that misses twice in a row is
    // promoted into the hot region; the hot entry with the lowest decayed score leaves for the
    // warm tier, and its id is kept in a short journal the RAM side and the prefetch read.
    std::vector<std::uint8_t> prev_spill_;
    std::vector<std::uint8_t> spill_hits_;
    std::vector<std::uint32_t> warm_journal_;
    // Expected next-step demand per expert: an EWMA of "needed this step" (decay 0.9, about ten
    // steps of memory). Promotion and demotion are decided by comparing these numbers, so an
    // expert is hot because it keeps being needed, not because it happened to be needed twice in
    // a row.
    std::vector<float> demand_;
    bool hot_seeded_ = false;
    std::uint32_t slru_filled_ = 0;
    std::vector<std::int32_t> slru_prev_, slru_next_;
    std::int32_t slru_head_[2]{-1, -1};
    std::int32_t slru_tail_[2]{-1, -1};
    std::vector<std::uint32_t> resident_order_;
    // Last published slot per expert, so a step only copies the rows that actually moved.
    std::vector<std::int32_t> prev_slot_;
    std::uint64_t publish_bytes_ = 0;
    std::uint64_t publish_calls_ = 0;
    std::uint64_t entered_ = 0;
    // GH1: one counter each for the three coverage numbers the plan gates on - steps where the
    // table did not move (static rate), steps with no missing expert (whole-layer capturable),
    // and the denominator.
    std::uint64_t gh1_steps_ = 0;
    std::uint64_t gh1_static_steps_ = 0;
    std::uint64_t gh1_no_miss_steps_ = 0;
    std::uint64_t gh1_calls_        = 0;
    std::uint64_t gh1_split_calls_  = 0;
    std::uint64_t gh1_no_miss_calls_ = 0;
    std::uint64_t gh1_static_calls_  = 0;
    // Q20: layers that asked the host for nothing (see Gh1Rates). Its own counter, not derived from
    // the other three - a layer can be uncovered (capacity) and still need no host (device-side
    // addressing), and that is exactly the state Q20 exists to create.
    std::uint64_t gh1_capt_free_calls_ = 0;
    // Layers that were both fully covered and host-free: the only state in which a captured
    // whole layer would replay the table it was captured with (Q20 -> GC2).
    std::uint64_t gh1_capt_ready_calls_ = 0;
    // WHY a layer was not capt_ready, counted where the decision is made rather than inferred
    // later: the read-back found a route with no address (a real data dependency on the host),
    // the placement published a new table, or bytes were uploaded. The three may fire together on
    // one layer, so their sum is not the failure count - it is the attribution of it.
    std::uint64_t gh1_captfail_unaddressable_ = 0;
    std::uint64_t gh1_captfail_publish_       = 0;
    std::uint64_t gh1_captfail_upload_        = 0;
    // Routes of the last layer that the pinned tier addressed for the Device (Q20). Part of every
    // host-free layer, so it is reported with the rate rather than inferred from it.
    std::uint32_t last_host_routes_ = 0;
    // Prints the GH1 panel; one place so the pinned fast path and the normal path cannot drift.
    void gh1_report(cudaStream_t stream = nullptr);
    // C1: stage both mirrors. `placement` is re-exported when step_generation(bank) moved and
    // `prefetch` when prefetch_generation(bank) moved - two tables, two generations, never one table
    // wearing two names.
    void sync_slot_mirror(cudaStream_t stream = nullptr);
    // S2-5/C2: resolve this layer's routed ids on the Device against ONE of the two mirrors, named by
    // the caller. `Placement` yields pool slots (addresses); `PrefetchRegion` yields region indices
    // (positions in the bank's prediction ring). Explicit switch only (NINFER_SLOT_LOOKUP) on the
    // demand path; `armed` lets the prediction path use the same resolver without inventing a second
    // one, because the demand path's default has to stay bit-identical.
    void lookup_routed_slots(const void* device_ids, std::int32_t id_values, cudaStream_t stream,
                             ops::RouteTableKind kind, bool armed = false);
    // The region's own two-space check: an index that the region does not hold, or a placement slot
    // that turns out to be a region slot, is a caller using one space as the other. Counted and
    // printed with both numbers, because "it resolved" and "it resolved to something plausible" are
    // different statements and only the first is a hit.
    void note_slot_space(std::uint32_t bank, ops::RouteTableKind kind, std::uint32_t value);
    // Frees a mirror's Device image (a new bank geometry makes the old one unreadable).
    void release_slot_mirror_device() noexcept;
    // P2.2: one run's Device-side fill. Indexed by run (0 is the fused form's single run), because the
    // region, the placement table and the ring cursor are all per bank.
    //
    // `cursor` is the one piece of state that has to live on the Device: it is the ring position the
    // NEXT placement takes, and the host must not re-derive it - if it did, the "which slot" decision
    // would be back on the host and the pair list would be a formality.
    struct PrefetchFill {
        std::unique_ptr<DeviceBuffer>     pairs;   // 2 * capacity words: {expert, region}
        std::unique_ptr<DeviceBuffer>     counts;  // 6 words, zeroed per launch
        std::unique_ptr<DeviceBuffer>     cursor;  // 1 word: the ring position
        std::unique_ptr<PinnedHostBuffer> stage;   // counts then pairs, the drain's landing bytes
        std::uint32_t regions  = 0;
        std::uint32_t capacity = 0;
        bool          pending  = false; // a select has been launched and not yet applied
        std::uint64_t launched      = 0; // layers a selection was launched for
        std::uint64_t requested     = 0; // placements the Device wrote
        std::uint64_t applied       = 0; // placements the pool took (the rest were already resident)
        std::uint64_t skipped       = 0; // ids the Device found already addressable
        std::uint64_t overflow      = 0; // ids the ring had no room for
        std::uint64_t out_of_range  = 0; // ids outside this bank
        std::uint64_t duplicates    = 0; // repeated ids inside one guess
        std::uint64_t failed        = 0; // a buffer, a launch or a copy failed
    };
    std::array<PrefetchFill, 3> fill_;
    [[nodiscard]]     bool ensure_fill(std::size_t index);
    // The keys an applied placement still owes bytes for, merged into the layer's upload list.
    std::vector<ExpertCacheKey> fill_upload_keys_;
    // Scratch for one adoption: the pairs read back from the Device, and the keys the pool took.
    std::vector<PrefetchPlacement> fill_pairs_;
    std::vector<ExpertCacheKey>    fill_applied_;
    // S2: whether `bank` is one of this stream's own runs, i.e. whether its segment is kept current on
    // the Device. Shared by the upload and the lookup so the two cannot disagree.
    [[nodiscard]] bool serves_bank(std::uint32_t bank) const noexcept;
    // One contiguous Device image per table, with the bookkeeping that has to move with it: the
    // staged host rows, the generation they were exported at, the bank order inside the image, and the
    // per-mirror counters. Kept as a struct rather than a second set of `_p`-suffixed members because
    // the two mirrors must be identical in shape and different in every number.
    struct SlotMirror {
        std::vector<std::uint64_t>              gen;      // generation the host rows were exported at
        std::vector<std::vector<std::uint32_t>> host;     // staged rows, one vector per bank
        std::uint32_t*                          dev      = nullptr;
        std::size_t                             bytes    = 0;
        std::vector<std::uint32_t>              off;      // entry offset of each bank in the image
        std::vector<std::uint64_t>              dev_gen;  // generation the Device copy holds
        std::vector<std::uint32_t>              dev_off;  // ... and the offset it was written at
        std::uint64_t                           uploads     = 0; // host re-exports
        std::uint64_t                           entries     = 0; // rows exported, cumulative
        std::uint64_t                           dev_uploads = 0;
        std::uint64_t                           dev_bytes   = 0;
        std::uint64_t                           dev_fails   = 0;
    };
    void sync_mirror(SlotMirror& mirror, ops::RouteTableKind kind, cudaStream_t stream);
    void release_mirror_device(SlotMirror& mirror) noexcept;
    [[nodiscard]] const std::uint32_t* mirror_segment(const SlotMirror& mirror, std::uint32_t bank,
                                                      std::uint32_t* entries) const noexcept;
    // C5: hand one fill's byte source to the process-wide read-ahead worker, so the artifact read
    // happens under the layer that is computing instead of in front of the layer that needs it. The
    // region's placement and the Device copy stay on the calling thread (they must be ordered before
    // the consuming GEMMs); what moves is the read. Returns how many experts were offered.
    std::size_t queue_prefetch_fill(std::span<const std::uint32_t> experts, std::uint32_t bank,
                                   std::uint64_t tick, std::uint64_t window);
    // C3/C4: assemble the port from what this layer measured and ask the controller for the plan. One
    // function so the arming decision and the printed line cannot disagree. The routing width is the
    // model's own (`top_k_`, recorded by the last ensure): the WIDTH OF A GUESS is a different number -
    // a prefill guess is forty ids and a decode guess is ten - and pricing the region at the guess's
    // width would make the cutoff depend on the prompt length.
    [[nodiscard]] PrefetchPlan prefetch_plan() const;
    std::uint64_t entered_steps_ = 0;
    // port (sm_26): whether this bank's resident set has ever been built. A prefill is not allowed to
    // choose the set, but the first call has to, or a cold start would route everything to the host
    // tier and never establish one.
    bool set_initialised_ = false;
    // Q11/Q12: the set was frozen by the no_miss rule, so the same rule may thaw it. A freeze the
    // caller asked for is not this rule's to undo.
    bool freeze_by_rule_ = false;
    // Q11/Q12, measured rule. The window counts LAYERS, not routes: a layer is clean when every one
    // of its routes was already resident. `freeze_static_baseline_` / `freeze_tps_baseline_` are the
    // two numbers the freeze has to beat - it is kept only when it raised the static rate or at
    // least did not lower throughput, which is the rule the plan states and the 99% threshold never
    // was. `frozen_layers_` is how long the comparison has been running.
    std::uint32_t freeze_window_layers_ = 0;
    std::uint32_t freeze_window_clean_  = 0;
    std::uint32_t frozen_layers_        = 0;
    double freeze_static_baseline_      = -1.0;
    double freeze_tps_baseline_         = -1.0;
    std::uint32_t since_decay_   = 0;
    std::uint32_t since_reorder_ = 0;
    // port (sm_89): a warm-up then a frozen set, so a static policy stops re-ranking per step.
    bool frozen_ = false;
    std::uint64_t steps_ = 0;
    // Routed entries published so far and how many were already resident (see Coverage).
    Coverage coverage_{};
    std::uint64_t residency_routes_ = 0;
    std::uint64_t residency_inside_ = 0;
    // C1: two mirrors, two spaces, two generations.
    //
    //   placement_ - expert -> pool slot (export_slots), versioned by step_generation(bank). This is
    //                the demand path's id -> address table; it moves whenever the resident set does,
    //                which on a streaming pool is every layer - by design, because the addresses
    //                really did move.
    //   prefetch_  - region slot -> expert (export_prefetch_owners), versioned by
    //                prefetch_generation(bank). This is the FILL path's table; it moves only when a
    //                prediction is actually placed, so a run that stages nothing re-uploads nothing.
    //
    // Before this split the mirror was the placement table versioned by step_generation and was used
    // for both questions, which is why the region's lookups could only ever be as fresh as the last
    // resident-set move and the upload count was one per bank per layer (measured 9921 re-exports on
    // a decode run). The two are kept apart in the type, not in a comment.
    SlotMirror placement_mirror_;
    SlotMirror prefetch_mirror_;
    // The upload's source: pinned, because a pageable source makes cudaMemcpyAsync a synchronous copy
    // (the driver stages it through its own buffer and the call waits), which would put a host stall on
    // every layer whose placement moved. Sized to the widest bank segment, shared by both mirrors
    // because they are staged one after the other on the same thread.
    std::unique_ptr<PinnedHostBuffer> slot_mirror_stage_;
    // S2-5/C2: the id->slot check. Off unless NINFER_SLOT_LOOKUP is set on the demand path: the result
    // has no consumer in the shipped placement yet, so the switch is what keeps the default path
    // untouched. `lookup_region_*` is the region form's own output and counter - a different question
    // with a different answer space, so it does not share either.
    std::uint32_t* lookup_slots_dev_        = nullptr;
    std::uint32_t* lookup_misses_dev_       = nullptr;
    std::uint32_t* lookup_region_dev_       = nullptr;
    std::uint32_t* lookup_region_misses_dev_ = nullptr;
    std::size_t    lookup_capacity_         = 0;
    std::uint64_t  lookup_calls_            = 0;
    std::uint64_t  lookup_region_calls_     = 0;
    std::uint64_t  slot_space_mixes_        = 0; // C2: one space used as the other
    std::uint64_t  pf_ctl_reports_          = 0;
    // P1: the prediction ring. Allocated on the first guess handed to this stream, and sized from that
    // guess (id capacity) and from the pool's layer count (depth) - see pred_ring_write. `tail_` is the
    // only host-side cursor; the producer's head is a Device word, so nothing here is written by the
    // producer's thread and nothing there is written by this one.
    ops::PredRingHeader*  ring_headers_dev_ = nullptr;
    std::int32_t*         ring_ids_dev_     = nullptr;
    unsigned long long*   ring_head_dev_    = nullptr;
    std::unique_ptr<PinnedHostBuffer> ring_stage_; // head, headers, ids: the drain's landing bytes
    std::uint32_t ring_depth_         = 0;
    std::uint32_t ring_id_capacity_   = 0;
    std::uint64_t ring_tail_          = 0;
    bool          ring_fetch_armed_   = false;
    PredRingStats ring_stats_{};
    void release_pred_ring() noexcept;
    bool ensure_pred_ring(std::int32_t ids) noexcept;
    // P2: `prev` signal - the routes this layer took on the previous step. Empty until the layer has
    // run once, which is also why the first step prefetches nothing.
    std::vector<std::int32_t> history_;
    std::uint64_t history_notes_ = 0;
    std::uint64_t history_ids_   = 0;
    StepCost last_cost_{};
    // Misses per step, histogram 0..32, decayed so a new workload is not held hostage. One
    // sample per step: the spill region holds every lane's miss at once (8 lanes x 8 experts).
    std::array<std::uint32_t, 33> miss_hist_{};
    std::uint32_t miss_samples_ = 0;
    // The histogram's p99 over the last window, clamped to [2, capacity/2]. Diagnostics only: the
    // placement keeps its fixed eight (see spill_slots), because the measured p99 on the 35B at a
    // 12 GiB pool is exactly eight, and a rule that reproduces the constant is not worth the risk of
    // a region that resizes (a resize republishes the table and re-uploads what the last size placed).
    std::uint32_t spill_measured_       = 0;
    std::uint32_t spill_window_samples_ = 0;
    std::uint32_t spill_windows_        = 0;
    // A step's ownership of the histogram: `chosen` is this step's own placement, so counting misses
    // against it can only ever read zero. The ring exists to seat the experts a step needs that the
    // previous step's set did not hold, so that - the churn against the last installed set - is what
    // the histogram samples.
    std::vector<std::uint8_t> miss_last_owner_;
    // widest step this stream has served, so the spill ring can hold one of them
    std::uint32_t lanes_seen_ = 0;
    std::uint64_t coverage_calls_ = 0;
    std::uint64_t coverage_dumps_ = 0;
    std::vector<std::uint32_t> frozen_wanted_;
    // port (sm_89): a generation is a run of steps that shares one resident set. The set is rebuilt
    // at a boundary (NINFER_EXPERT_GEN_STEPS; 0 - the default - keeps the per-step streaming
    // policy, see expert_stream.cpp for the measurement that retired the 64-step window) and held
    // in between, which is what keeps the offset table still enough for a captured graph;
    // coverage and churn are reported per generation so the steady state can be measured
    // instead of assumed.
    std::uint32_t steps_in_gen_ = 0;
    std::uint32_t generation_   = 0;
    std::vector<std::uint32_t> previous_wanted_;
    std::vector<ExpertCacheKey> keys_;
    std::vector<ExpertCacheKey> required_;
    // V13 P3m: what plan_next_layer queued for this stream's own layer (keys, and the layer it was
    // planned for). Observation only - prepare() is idempotent, so ensure() re-offers the same set
    // and the pool dedups; the counters are how the log says the plan fired at all.
    std::uint64_t plan_keys_  = 0;
    std::uint64_t plan_calls_ = 0;
    std::uint32_t plan_layer_ = 0xffffffffu;
    // V13 P3q probe: the addresses the plan froze when it seated this stream's next-layer set. The
    // check at the layer's own install asks whether those addresses survived - a frozen address that
    // moved is the one thing an early copy cannot survive (it lands at the old one).
    std::vector<ExpertCacheKey> plan_frozen_keys_;
    std::vector<std::uint32_t> plan_frozen_slots_;
    // Per-expert byte offsets the kernel adds to each plane base. Uniform today, but the kernel
    // already addresses through this table, so a partial resident set only has to rewrite entries.
    std::vector<std::uint64_t> offsets_;
    std::unique_ptr<DeviceBuffer> offsets_device_;
    // One entry per expert: 1 when the pool holds it. A partial resident set drives the GPU
    // through ExpertSubsetKind::MaskOnes and leaves the rest to the host tier.
    std::unique_ptr<DeviceBuffer> mask_device_;
    std::vector<std::int32_t> mask_host_;
    // port (sm_89): Q20's second leg, as tables the kernel reads.
    //
    //   host_flags[e]   1 => this expert's planes come from the pinned tier, not the pool
    //   host_offsets[e] byte offset of the expert's slot inside that tier (ledger 98: the tier's
    //                   own slot_offset table, because its banks are no longer one width)
    //
    // Both are written on the same cadence as the pool tables and published the same way. When the
    // switch is off they stay empty and the kernel's `host_flags != nullptr` test is the only trace.
    std::vector<std::int32_t> host_flags_;
    std::unique_ptr<DeviceBuffer> host_offsets_device_;
    std::unique_ptr<DeviceBuffer> host_flags_device_;
    // port (sm_89), ledger 98: the tier's slot -> byte-offset table on the Device.
    //
    // A host slot is no longer at `slot * slot_bytes`: the tier lays each bank out at its own width,
    // so its offsets are a table (HostExpertResidency::slot_offsets) and GH3's expansion reads it
    // instead of multiplying. Uploaded once per layout generation - the geometry is fixed before the
    // first fill, so this is a construction-time cost, not a per-layer one.
    std::unique_ptr<DeviceBuffer> host_slot_offsets_device_;
    std::uint64_t host_slot_offsets_layout_ = 0;
    [[nodiscard]] const std::uint64_t* host_slot_offset_table();
    // port (sm_89): GH3 - where every expert lives, one word per expert (see ops::moe_expand_expert_placements).
    //
    // `placement_` is this layer's answer, `placement_published_` is what the Device holds. They are
    // compared row by row so the host's publication is the difference and nothing else: four bytes per
    // expert that moved, against twelve for the offset/mask rows it replaces. The three tables are then
    // derived on the Device, so the mask - the one array every route consults - is a consequence of the
    // placement rather than a second copy of it maintained by hand.
    //
    // `placement_dirty_` is the invariant, not a counter: the tier's snapshot is re-derived every layer,
    // and a table that did not reach the Device is refused instead of used.
    std::vector<std::uint32_t> placement_;
    std::vector<std::uint32_t> placement_published_;
    std::vector<std::uint32_t> host_slots_;   // one snapshot of the tier, filled under its lock
    std::vector<std::uint32_t> placed_slots_; // the slots this layer's table names, held for it
    std::vector<std::int32_t> pool_slot_;     // the pool's slot per expert, read once per layer
    std::unique_ptr<DeviceBuffer> placement_device_;
    std::unique_ptr<PinnedHostBuffer> placement_stage_[2];
    int placement_stage_next_ = 0;
    bool placement_dirty_     = false;
    // Where each plane starts inside a slot, so the Device bases are arena_device_base() + offset.
    std::uint64_t host_gate_up_plane_[3] = {};
    std::uint64_t host_down_plane_[3]    = {};
    std::unique_ptr<PinnedHostBuffer> route_staging_;    // O1's device verdict: one mapped word, stored by the coverage kernel and read by the host.
    std::unique_ptr<PinnedHostBuffer> coverage_word_;
    std::uint32_t* coverage_word_host_   = nullptr;
    // Q20 device-side admission. The candidate table is one word per expert (pinned slot or
    // kRingAdmitAbsent); descriptors and the cursor live on the Device. Lazily allocated only when
    // NINFER_RING_DEVICE_ADMIT is set, so the default path pays nothing.
    std::unique_ptr<DeviceBuffer> ring_candidates_device_;
    std::unique_ptr<DeviceBuffer> ring_descriptors_device_;
    std::unique_ptr<DeviceBuffer> ring_count_device_;
    std::unique_ptr<DeviceBuffer> ring_resident_device_;
    std::vector<std::int32_t> ring_resident_host_;
    std::vector<ops::RingAdmitDescriptor> ring_descriptors_host_;
    std::vector<std::uint32_t> ring_snapshot_host_;
    // Q20: fixed ring slots this bank reserved from the pool at attach. Zero when the mechanism is
    // off; otherwise every device-admitted expert lands in one of these addresses.
    std::uint32_t device_ring_slots_ = 0;
    // Q20 static warm candidates: filled at an epoch boundary, not per layer. The generation is the
    // warm tier's slot-generation at the moment the Device table was copied; a mismatch means some
    // slot moved (possibly another bank's fill), so the table must be refreshed before use.
    bool static_warm_             = false;
    bool static_candidates_ready_ = false;
    std::uint32_t static_candidates_count_ = 0;
    std::uint64_t static_table_generation_  = 0;
    // How many times the Device table has been re-copied. A static set that is really static pays
    // one copy per epoch; a number near one per layer means every uncovered route moved a slot and
    // the "static" table is a per-layer table with extra steps.
    std::uint64_t static_table_refreshes_ = 0;
    // Q20/P0: which experts the static set names, so residency and coverage can be counted per
    // expert instead of read off the tier's hit counter. The tier's counter answers "was the expert
    // I asked for already there"; the static path only asks for the missing ones, so that counter is
    // zero by construction and cannot say whether the set survived. Off unless NINFER_STATIC_PROBE.
    std::vector<std::uint8_t> static_member_;
    std::vector<std::uint32_t> static_probe_slots_;
    std::vector<std::uint32_t> host_check_;
    std::uint64_t static_probe_layers_        = 0;
    std::uint64_t static_probe_static_present_ = 0;
    std::uint64_t static_probe_dyn_present_    = 0;
    std::uint64_t static_probe_route_static_   = 0;
    std::uint64_t static_probe_route_dyn_      = 0;
    std::uint64_t static_probe_route_absent_   = 0;
    // P0/A: the epoch clock the policy branch never reaches on a covered layer.
    std::uint32_t static_refresh_clock_ = 0;
    // P1: the per-layer frozen set. NINFER_HOST_FREEZE makes the Device set and the host static
    // set be chosen once - both from the same ranking, disjoint by construction - and then held.
    // `freeze_clock_` counts ensure() calls, not branch hits: the old `steps_` only advanced on one
    // policy branch, so a covered layer never reached the freeze at all.
    bool freeze_mode_ = false;
    bool static_frozen_ = false;
    // P4.6a: the attached tier planned permanent host seats (NINFER_HOST_STATIC_SEATS). Those seats
    // cover the id complement of the pool's home run, so the pool's placement set is pinned to the id
    // prefix - freeze_split() and ensure_split() both use the id as the key in this mode. Set in
    // attach_host() from the residency, which decides the plan in its constructor.
    bool static_host_seats_ = false;
    std::uint64_t freeze_clock_ = 0;
    std::uint32_t freeze_after_ = 0;
    // Re-select after this many ensure() calls in the frozen state (0 = never). The set chosen from
    // prefill routing is not the set decode uses; this is the knob that lets a serving run replace
    // it once decode traffic has been seen, without a request hook the model does not have.
    std::uint32_t freeze_refresh_ = 0;
    bool thaw_on_request_ = false;
    // P4.1b: startup-fixed pool placement (NINFER_STATIC_PLACEMENT=1). Each run's set is chosen once
    // from the profile ranking and, unlike freeze_mode_, stays EXACT: a routed expert outside the
    // fixed core is admitted by swapping out the coldest member the step does not route, so the CPU
    // half's differently-rounded merge form is never engaged. The placement table is therefore
    // published once at startup and republished only for the runs an admission changed.
    bool static_placement_ = false;
    std::array<std::vector<std::uint32_t>, 3> static_set_;
    std::uint64_t static_builds_ = 0;
    std::uint64_t static_admits_ = 0;
    std::uint64_t static_changed_ = 0;
    // P4.1b counters, same on both arms so the A/B report reads one number from one place: a decode
    // step is an ensure() with tokens <= kSplitSetUpdateTokens (the warm-up chunk of prefill is the
    // only other shape). `decode_entries_` is the expert-level placement churn the acceptance metric
    // counts (the plan's baseline number is 607 entries/token); `decode_pubs_` is the 2 KiB table
    // publications (plan: 123/token); `decode_expands_` is how many layers' batches actually launched
    // a moe_expand_expert_placements (_batch) kernel.
    bool decode_step_ = false;
    std::uint64_t decode_pubs_ = 0;
    std::uint64_t decode_entries_ = 0;
    std::uint64_t decode_expands_ = 0;
    // P4.2a: the permanent-partition form (see host_leg_decode()). `host_leg_built_` means the pivot
    // published this stream's tables; `host_leg_refused_` means the tier could not hold the run's
    // complement (or the CPU half owns a routed expert), in which case the decode stays on the
    // ordinary split path rather than publish a constant table that names an address for an expert
    // nothing holds.
    bool host_leg_built_ = false;
    bool draft_block_    = false;
    bool host_leg_refused_ = false;
    std::uint64_t host_leg_uploads_ = 0;  // experts uploaded into their fixed pool seat at that point
    std::uint64_t host_leg_pool_ = 0;     // experts named by pool seats, summed over the runs
    std::uint64_t host_leg_host_ = 0;     // experts named by the pinned tier, summed over the runs
    // Phase A of the pivot: install this stream's pool sets from the tier complement and report the
    // complement host slots they leave behind. False = the tier holds a different count than the pool
    // can seat, in which case the whole form is refused.
    bool pivot_install(std::vector<std::uint32_t>& hold_slots_out);
    // Phase C of the pivot: publish this stream's three placement tables once.
    void pivot_publish(cudaStream_t stream);
    // Phases A..C over every attached stream: install the pool sets, hold the tier complement,
    // materialise the pool once and publish one table per run. The first call does the work, later
    // calls return true without touching a table (the decode's steady state).
    bool pivot_partition(cudaStream_t stream);
    // Drop the pivot (called by a prefill ensure): the next decode step pivots again after the
    // dynamic prefill path has moved the pool, so a second request starts from a true partition.
    static void pivot_reset() noexcept;
    std::uint32_t freeze_members_ = 0;
    std::uint32_t freeze_present_ = 0;
    // Device set ∪ S covers the bank, and the placement that belongs to it has been published. Only
    // then can a layer run without the route ids reaching the host: every route already has an
    // address, so the ids are not an input to the residency decision.
    bool freeze_covers_all_ = false;
    bool freeze_table_published_ = false;
    // Members of the frozen device set that the pool could not give a slot. Non-zero means the set
    // does not actually live where the placement says, and `covers_all` must stay false: forcing
    // `all_resident` over a route to one of these reads another expert's bytes.
    std::uint32_t freeze_pool_missing_ = 0;
    // Of the experts the pool mapped, how many hold no bytes yet. A mapped-but-unready expert is
    // addressable and wrong at the same time, so `covers_all` cannot be decided by the mapping.
    std::uint32_t freeze_pool_unready_ = 0;
    std::uint64_t freeze_membership_moves_ = 0;
    std::uint64_t freeze_report_layers_ = 0;
    void freeze_now(std::uint32_t tokens, cudaStream_t stream);
    // Diagnostic: a hash of the two host-side tables the kernel's addressing is built from, so a
    // fast path and a full path can be compared at the same layer instead of at the output.
    void probe_tables(const char* where) const;
    // Diagnostic: the same hashes read back from the DEVICE tables the kernel actually reads. A
    // matching host copy does not prove these match - they are written by the placement expansion.
    void probe_device_tables(const char* where, const void* device_ids, std::size_t id_values) const;
    std::uint32_t* coverage_word_device_ = nullptr;
    bool coverage_word_checked_          = false;
    // O1's counter: mapped, so the skip is counted where it happens. `miss_lag_` is the host total
    // through the previous layer, which is what a reading can actually be compared with.
    std::unique_ptr<PinnedHostBuffer> miss_count_;
    std::uint32_t* miss_count_host_   = nullptr;
    std::uint32_t* miss_count_device_ = nullptr;
    bool miss_count_checked_          = false;
    MissTally miss_tally_{};
    std::uint32_t miss_last_reading_ = 0;
    std::uint64_t miss_prev_host_    = 0;
    bool prev_covered_               = false;
    ops::CudaSwiGLUExperts experts_{};
    // Whether attach() put this stream on the request-boundary registry (see
    // note_expert_request_begin). Guards against a second attach registering it twice.
    bool boundary_registered_ = false;
    // P4.2b: the prefill->decode hand-off starts the permanent partition (see the free function).
    friend bool pivot_experts_for_decode(cudaStream_t stream);
    friend bool repivot_experts_for_decode(cudaStream_t stream);
};

// P4.2b: start the static decode partition (P4.2a's pivot) at the moment the prompt is complete,
// so the one-off materialisation of the pool's cold complement is paid between the prefill and the
// decode phases instead of inside the first decode window. The layers' ExpertStreams register
// themselves at attach(), so this is one free call from the request path; it is a no-op unless
// NINFER_STATIC_PLACEMENT planned the form, and false when the form is refused.
bool pivot_experts_for_decode(cudaStream_t stream);
// WDDM graph recapture after an idle expert-pool shrink: the static seat partition was built for
// the old pool offsets. Drop it and rebuild/materialise the static seat tables for the new pool
// before capturing fresh whole-step/host-leg graphs; decode eager requests do the same on their
// next prefill pivot. Returns false when static placement is off or no stream is attached.
bool repivot_experts_for_decode(cudaStream_t stream);

// The request boundary, as a hook the freeze policy can act on. The streams live inside the layer
// parameters where no request-path code can see them, so they register here at attach() and the
// boundary is one free call; Program::plan_request makes it, exactly once per accepted request, on
// the path both the service and the CLI take.
//
// The hook carries no decision of its own: it is an event, and whether the event does anything is
// `FreezePolicy::thaw_on_request`, which the controller owns through set_freeze_policy(). The
// environment variable NINFER_FREEZE_THAW_REQUEST is only the initial value, like every other knob.
void note_expert_request_begin();

} // namespace ninfer::models::text_arch::execution
