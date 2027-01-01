#pragma once
#include "ninfer/types.h"
#include "runtime/contract/execution.h"
#include "runtime/contract/resources.h"
#include "runtime/engine/kv_capacity.h"
#include "runtime/engine/ssd_tier_policy.h"
#include "models/common/text_arch/frontend/prepared_prompt.h"
#include "models/common/text_arch/program/prefill_row.h"
#include "models/common/text_arch/program/storage/state_replica_counts.h"
#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace ninfer {
struct DeviceContext;
}

namespace ninfer::models::ple {
struct PleSlotSnapshot;
}

namespace ninfer::models::text_arch {
namespace execution {
class Parameters;
}

namespace detail {
struct SequencePlanImpl;
struct SequencePlannerImpl;
struct RequestBasePlanImpl;
struct ResumeStateImpl;
struct DemotionPlan;
struct ReleasePlan;
struct ReclaimPlan;
struct DemotionBatch;
class ProgramImpl;
struct ContractAccess;
// Only ever held by shared_ptr in this header (restore identity); defined in the implementation.
struct PreparedCaptureBacking;
// Loop local-state sidecars (program/storage/loop_checkpoint_sidecar.h), held by shared_ptr here.
struct LoopQsaStreamSidecar;
struct LoopStateSidecar;
} // namespace detail
class SequencePlanner;
class Program;

struct GraphExecutionProfile {
    std::uint32_t min            = 0;
    std::uint32_t max            = 0;
    std::uint32_t topology_class = 0;
};
enum class TextPhase { Prefill, Verify };

struct PrefixShortlistKey {
    std::array<std::uint64_t, 2> digests{};
    std::uint32_t frontier                                                  = 0;
    std::uint32_t identity_tag                                              = 0;
    // Strata loop_cache_key of the request that produced this checkpoint: 0 = no adapter,
    // 1 = loaded adapter in its stock T=1 bypass, >= 2 = looped mode hash. Unlike identity_tag
    // this is the full 64-bit key, so no two loop modes share a checkpoint/prefix entry.
    std::uint64_t loop_key                                                  = 0;
    friend bool operator==(PrefixShortlistKey, PrefixShortlistKey) noexcept = default;
};

class SequencePlan {
public:
    SequencePlan(SequencePlan&&) noexcept;
    SequencePlan& operator=(SequencePlan&&) noexcept;
    ~SequencePlan();

    SequencePlan(const SequencePlan&)            = delete;
    SequencePlan& operator=(const SequencePlan&) = delete;

    [[nodiscard]] std::uint32_t capacity() const noexcept;
    [[nodiscard]] std::uint32_t kv_capacity() const noexcept;
    [[nodiscard]] std::uint32_t max_concurrency() const noexcept;
    [[nodiscard]] std::size_t device_reservation_bytes() const noexcept;
    // port (sm_89): the KV payload the plan actually lays out on the Device (K/V planes of the
    // resident page groups plus the draft cache's own pages). The resolution's stride-based estimate
    // cannot know the draft's extra page, so this is what the ledger and the summary report.
    [[nodiscard]] std::size_t kv_payload_bytes() const noexcept;
    [[nodiscard]] std::size_t workspace_capacity_bytes() const noexcept;
    [[nodiscard]] std::size_t host_capacity_bytes() const noexcept;

private:
    explicit SequencePlan(std::unique_ptr<detail::SequencePlanImpl> impl) noexcept;
    std::unique_ptr<detail::SequencePlanImpl> impl_;

    friend class SequencePlanner;

    friend std::unique_ptr<Program> create_program(const execution::Parameters&, SequencePlan&&,
                                                   DeviceContext&, const StartupObserver&);
};

class SequencePlanner {
public:
    SequencePlanner(SequencePlanner&&) noexcept;
    SequencePlanner& operator=(SequencePlanner&&) noexcept;
    ~SequencePlanner();

    SequencePlanner(const SequencePlanner&)            = delete;
    SequencePlanner& operator=(const SequencePlanner&) = delete;

    [[nodiscard]] const runtime::SequenceCapacityCurve& capacity_curve() const noexcept;
    // port (sm_89): the measured split of the curve stride into "payload of a resident Device page
    // group" and "ledger of a logical page group". Both zero when the model keeps no full-attention
    // pages, and then the residency model stays inactive.
    [[nodiscard]] const runtime::KvResidencyStrides& residency_strides() const noexcept;
    // port (V10-01): one complete StateImage's bytes, as the plan will build it. The geometry is
    // part of the sequence layout the planner already holds (`PersistentLayout::state_images`), so
    // the joint capacity model can price the state account before a Program exists; zero when the
    // planner has no minimum plan. Identical to the Program's `checkpoint_geometry()` stride for
    // the same artifact, because that accessor reads this same host layout
    // (StateImageStore::image_bytes()).
    [[nodiscard]] std::size_t state_image_bytes() const noexcept;
    // port (sm_89): a captured decode graph is only valid while the expert resident set is fixed,
    // and that is known only after the pool is attached. Must be called before finalize().
    void set_use_cuda_graph(bool enabled) noexcept;
    // P1d (KV tier plan): price the graph term for the decision that is actually in force. A tiered
    // plan never captures - the page-in leg's stream sync is illegal inside a capture - so its graph
    // allowance buys nothing and has to be given back to the residency split. Rebuilds the plan's
    // anchor and the curve that prices it; returns the bytes released (0 when nothing moved).
    // Must be called before finalize().
    std::size_t reprice_graph_allowance(bool capture_graphs);
    // `resident_page_groups` (0 = fully resident) is the Device page pool the plan is built with, and
    // `host_kv_payload_bytes` the payload the Host tier must be able to hold. Both come straight from
    // the capacity resolution; passing the defaults reproduces the pre-residency plan exactly.
    [[nodiscard]] SequencePlan finalize(std::uint32_t main_page_groups,
                                        std::uint32_t resident_page_groups = 0,
                                        std::size_t host_kv_payload_bytes  = 0) &&;

private:
    explicit SequencePlanner(std::unique_ptr<detail::SequencePlannerImpl> impl) noexcept;
    std::unique_ptr<detail::SequencePlannerImpl> impl_;

    friend SequencePlanner make_sequence_planner(const execution::Parameters&, DeviceContext&,
                                                 const EngineOptions&);
};

class RequestBasePlan {
public:
    RequestBasePlan(RequestBasePlan&&) noexcept;
    RequestBasePlan& operator=(RequestBasePlan&&) noexcept;
    ~RequestBasePlan();

    RequestBasePlan(const RequestBasePlan&)            = delete;
    RequestBasePlan& operator=(const RequestBasePlan&) = delete;

    [[nodiscard]] const runtime::RequestPlanSummary& summary() const noexcept;
    [[nodiscard]] const PreparedContextCache& context_cache() const noexcept;
    // The prompt as the model will see it. Read-only, and the only identity an external cache can be
    // keyed by: a checkpoint is addressed by its token sequence, nothing else.
    [[nodiscard]] std::span<const TokenId> prompt_tokens() const noexcept;
    // What a restored checkpoint must carry to be findable later. Without it the record is readable
    // and checkpoint_matches() never accepts it -- the comparison is on identity, not on bytes.
    [[nodiscard]] std::shared_ptr<const detail::PreparedCaptureBacking> capture_backing() const noexcept;
    [[nodiscard]] std::vector<std::uint32_t> capture_frontiers() const;
    [[nodiscard]] std::optional<PrefixShortlistKey>
    prefix_shortlist_key(std::uint32_t frontier) const noexcept;
    // The full loop execution-mode identity used by cache/checkpoint keys for this request.
    [[nodiscard]] std::uint64_t loop_key() const noexcept;

private:
    explicit RequestBasePlan(std::shared_ptr<detail::RequestBasePlanImpl> impl) noexcept;
    std::shared_ptr<detail::RequestBasePlanImpl> impl_;

    friend class detail::ProgramImpl;
};

class SequenceHandle {
public:
    SequenceHandle() noexcept                                       = default;
    SequenceHandle(const SequenceHandle&) noexcept                  = default;
    SequenceHandle& operator=(const SequenceHandle&) noexcept       = default;
    friend bool operator==(SequenceHandle, SequenceHandle) noexcept = default;

private:
    const void* owner_ = nullptr;
    runtime::LaneId lane_{};
    std::uint64_t epoch_ = 0;

    friend struct detail::ContractAccess;
};

// One complete immutable state/KV coverage record. Generation protects reused descriptors.
struct CheckpointHandle {
    const void* owner                                                   = nullptr;
    std::uint32_t index                                                 = 0;
    std::uint64_t generation                                            = 0;
    friend bool operator==(CheckpointHandle, CheckpointHandle) noexcept = default;
};

struct CheckpointMetadata {
    std::uint32_t frontier       = 0;
    runtime::CheckpointRole role = runtime::CheckpointRole::Continuation;
    bool leased                  = false;
};

struct CheckpointSummary {
    PrefixShortlistKey key;
    std::uint32_t frontier       = 0;
    runtime::CheckpointRole role = runtime::CheckpointRole::Continuation;
    bool leased                  = false;
    // Resources relevant to eviction; shared optional aliases are counted per record.
    runtime::ContextResourceUsage evictable_resources;
    // task-35: prefix pages whose Host replica lives only in the SSD spill file. They are
    // excluded from evictable_resources.host_bytes (no Host arena bytes) and reported here so
    // tier accounting can show RAM vs SSD separately.
    std::uint32_t spilled_main_kv_pages    = 0;
    std::uint32_t spilled_backend_kv_pages = 0;
    std::size_t spilled_kv_bytes           = 0;
};

// A checkpoint's KV prefix as raw Host bytes, page by page. State images are not part of it yet:
// restoring KV without the recurrent state would resume from a state that never saw the prefix.
// What a state image export hands back. The layout numbers travel with the bytes on purpose: a
// restore that memcpy'd one model's state into another would not fail, it would just produce wrong
// output, so the import side has to be able to refuse on numbers rather than on faith.
struct CheckpointStateExport {
    std::uint64_t image_bytes    = 0;  // u64: a u32 would cap the image at 4 GiB
    // L6-b: the tokens the state was captured after. The KV run is stored in whole pages, so
    // page_count * page_tokens is a bound and not the length; the tier's state header carries this
    // so a reader can tell where the real prefix ends (and, later, pad the tail to a whole page
    // without claiming the padding).
    std::uint32_t valid_tokens   = 0;
    std::uint32_t layers         = 0;   // linear-attention layers that own this image
    std::int32_t  conv_channels  = 0;
    std::int32_t  value_heads    = 0;
    std::int32_t  value_head_dim = 0;
    std::int32_t  key_head_dim   = 0;
    std::int32_t  hidden         = 0;
    bool has_dflash_local        = false;  // speculative draft regions present
    bool materialised_host_copy  = false;  // false = a Host replica already existed
    std::vector<std::byte> bytes;
    // Qwen4Exp's PLE n-gram history is outside the StateImage. A local checkpoint carries it in
    // CheckpointState::ple; the third-tier payload now also carries it (optional span), so this is
    // the export's handle on the same snapshot. Null for models without PLE and for old payloads.
    std::shared_ptr<const ::ninfer::models::ple::PleSlotSnapshot> ple;
    // QSA per-state-slot tail (raw indexer keys + first RoPE), not part of StateImage. It is keyed
    // by the physical state slot, so a cross-process restore has to put it back into whatever slot
    // the imported state image gets. Empty on models without QSA / when the state is not device
    // resident at export time. `qsa_tail_slot` is the exporting slot (informational; the restore
    // targets the destination slot), `qsa_tail_slots` the exporting pool's slot count.
    std::vector<std::byte> qsa_tail;
    std::uint32_t qsa_tail_slot  = 0;
    std::uint32_t qsa_tail_slots = 0;
};
struct CheckpointExport {
    std::uint32_t frontier   = 0;
    std::uint32_t page_count = 0;
    std::size_t page_bytes   = 0;
    std::vector<std::uint32_t> epochs;
    std::vector<std::byte> kv_bytes;
    // QSA page-major index planes, one block per logical page in the same order as the KV run
    // (qsa_index_page_bytes() per page, all indexed layers). Not part of the paged KV payload; a
    // non-streamed QSA cache keeps them in their own tensors, so the tier carries them here.
    // `qsa_index_pages` is the page count these bytes describe (0 = absent / non-QSA model).
    std::vector<std::byte> qsa_index;
    std::uint32_t qsa_index_pages = 0;
    // Streamed-QSA checkpoint sidecar: one table row's host-authoritative 4-token K/V blocks and
    // QSA index planes for ceil(frontier/4) blocks. The paged KV above is only the dummy plane
    // inventory on a streamed cache; these two vectors are the real prefix KV. Empty for a
    // non-streamed cache. The device residency map/slots are rebuilt by the resolver from these
    // host blocks on restore (not carried).
    std::vector<std::byte> qsa_stream_kv;
    std::vector<std::byte> qsa_stream_index;
    std::uint32_t qsa_stream_blocks = 0;
    std::uint32_t qsa_stream_source_row = 0;
    // Loop adapter (T>=2): pass>=1 KV page runs in KVHistory::loop_passes order. Each run has the
    // same page_count/page_bytes as the main run. Empty on T=1 / non-loop checkpoints.
    std::vector<std::vector<std::byte>> loop_kv_bytes;
    // Loop local-state sidecars captured by loop-parity: all-pass streamed-QSA rows
    // (blocks, kv[pass 0..T-1], index[pass 0..T-1]) and pass>=1 StateImage bytes + matching extra
    // per-slot QSA tails. Null on T=1 / old payloads.
    std::shared_ptr<const detail::LoopQsaStreamSidecar> qsa_stream_rows;
    std::shared_ptr<const detail::LoopStateSidecar> loop_state;
    // Payload written on demand by an external producer (a cache restore). When set, the importer
    // hands it the destination extent and never reads kv_bytes, so a 2.5 GB prefix is written once.
    // The export direction -- capture for a store -- leaves it empty.
    std::function<bool(std::span<std::byte> destination, std::string* error)> fill;
};

// The sizes LMCache has to be told before anything can be stored, read from the live layout rather
// than from a model constant: the KV page stride and the state image size are what the transport
// validates every payload against, and they are only known once the pools exist.
struct CheckpointTierGeometry {
    std::size_t page_bytes         = 0;
    // Tokens per page, from the live geometry. Not kPagedKVPageSize: a caller that hard-codes the
    // page size is hard-coding this engine's, and the cache chunk is expressed in pages.
    std::int64_t page_tokens       = 0;
    std::size_t state_image_bytes  = 0;
    // The KV format itself, not just how big a page is. Two layouts can land on the same page byte
    // count -- a 4-bit format at one head width and an 8-bit one at half of it both give 136 B per
    // vector -- so a cache keyed only on sizes would let one answer for the other. The tag is the
    // wire image of KvCacheStorage (same numbering), 0 meaning BFloat16.
    std::uint32_t kv_dtype_tag     = 0;
    // 2 = K and V occupy separate vectors, 1 = fused (MLA / indexer).
    std::uint32_t kv_planes        = 0;
};

// How much room the KV page pool has right now. A restore takes Device pages for the whole life of
// the checkpoint it creates, so "there is room" is not the same question as "it fits": a restore
// that takes the last free page leaves the next request with nowhere to put its prompt.
//
// Deliberately not part of CheckpointTierGeometry: that describes the format, this describes the
// moment. Mixing them would make a snapshot look like a fact about the layout.
struct CheckpointPoolHeadroom {
    std::uint32_t capacity_pages  = 0;
    std::uint32_t available_pages = 0;
};

// Third KV tier (the SSD spill file behind the legacy Host KV store). The tier is created either
// explicitly (NINFER_KV_SPILL_MB > 0, = 0 disables) or automatically from the logical KV capacity;
// an automatic file is opened lazily, so `file_created == false` until the first spill actually
// needs it. `capacity_bytes` is the configured file capacity (rounded to whole extents), not the
// bytes currently on disk; `file_size_bytes` is the opened file's current length.
struct KvSpillStatus {
    bool enabled                  = false;
    bool automatic                = false;
    bool file_created             = false;
    bool failed                   = false;
    std::size_t capacity_bytes    = 0;
    std::size_t extent_bytes      = 0;
    std::size_t resident_extents  = 0;
    std::size_t spilled_bytes     = 0;
    std::size_t restored_bytes    = 0;
    std::uint64_t file_size_bytes = 0;
    std::string path;
};

struct SourceCandidate {
    std::optional<CheckpointHandle> checkpoint;
    std::uint32_t reused_tokens = 0;
    runtime::PrefillWork remaining_work;
    std::vector<runtime::ContextTransferRequirement> transfers;
    bool consume_source = false;
    bool take_private   = false;
    bool move_state     = false;
    bool move_history   = false;
    bool split_state    = false;
    bool backup_state   = false;
    // Compatible carry intent. Binding may consume the selected point if its State slot
    // is necessary for execution and no preservation destination can be obtained.
    std::vector<CheckpointHandle> private_points;
    // Authorized retirement, applied only after binding capacity has been checked.
    std::vector<CheckpointHandle> retired_points;
};

struct BindingReservation {
    bool reserved          = false;
    bool source_valid      = true;
    bool capacity_possible = true;
    runtime::ContextResourceUsage shortage;
    std::vector<CheckpointHandle> retired_points;
    std::optional<CheckpointHandle> consumed_source;
    // What this binding actually reuses, when the caller cannot know it from the candidate. A
    // third-tier import is found inside binding (there is no handle to pass in and none to read the
    // frontier from), so the number has to travel back out or the request would report itself as a
    // root prefill after reusing most of its prompt.
    std::uint32_t reused_tokens = 0;

    explicit operator bool() const noexcept { return reserved; }
};

struct ContextDemotion {
    std::vector<CheckpointHandle> sources;
    std::size_t host_bytes = 0;
    runtime::ContextResourceUsage released;
    std::shared_ptr<const detail::DemotionPlan> impl;
};

struct ContextRelease {
    std::vector<CheckpointHandle> sources;
    // Guaranteed release in the queried shortage pool; other quantities are not inventoried.
    runtime::ContextResourceUsage released;
    std::shared_ptr<const detail::ReleasePlan> impl;
};

class ContextDemotionBatch {
public:
    ContextDemotionBatch(ContextDemotionBatch&&) noexcept;
    ContextDemotionBatch& operator=(ContextDemotionBatch&&) noexcept;
    ~ContextDemotionBatch();
    ContextDemotionBatch(const ContextDemotionBatch&)            = delete;
    ContextDemotionBatch& operator=(const ContextDemotionBatch&) = delete;

    [[nodiscard]] bool append(const ContextDemotion&);
    [[nodiscard]] bool covers(const ContextRelease&) const;
    [[nodiscard]] std::optional<ContextDemotion> finish() const;

private:
    explicit ContextDemotionBatch(std::unique_ptr<detail::DemotionBatch>);
    std::unique_ptr<detail::DemotionBatch> impl_;
    friend struct ContextReclaimPlan;
};

// Read-only facts for one synchronous evaluation. Discard before any Native mutation or yield.
// start_demote independently revalidates the selected quote before reserving destinations.
struct ContextReclaimPlan {
    std::vector<ContextDemotion> demotions;
    std::vector<ContextRelease> releases;

    [[nodiscard]] ContextDemotionBatch begin_kv_batch(runtime::ContextResourceUsage shortage) const;
    [[nodiscard]] std::uint64_t recovery_loss(std::span<const CheckpointHandle> removed,
                                              std::span<const CheckpointHandle> surviving) const;

private:
    std::shared_ptr<detail::ReclaimPlan> impl_;
    friend class detail::ProgramImpl;
};

class ResumeState {
public:
    ResumeState(ResumeState&&) noexcept;
    ResumeState& operator=(ResumeState&&) noexcept;
    ~ResumeState();
    ResumeState(const ResumeState&)            = delete;
    ResumeState& operator=(const ResumeState&) = delete;
    [[nodiscard]] bool has_snapshot() const noexcept;
    [[nodiscard]] std::optional<CheckpointHandle> snapshot_handle() const noexcept;
    [[nodiscard]] std::uint32_t frontier() const noexcept;

private:
    explicit ResumeState(std::unique_ptr<detail::ResumeStateImpl>) noexcept;
    std::unique_ptr<detail::ResumeStateImpl> impl_;

    friend class detail::ProgramImpl;
};
enum class ExecutionUnitKind : std::uint8_t { Prefill, Replay, Decode, Control, Normalize };

struct ExecutionUnit {
    SequenceHandle sequence;
    ExecutionUnitKind kind = ExecutionUnitKind::Decode;
    // Decode: remaining output budget. Control: exact forced span. Other kinds: zero.
    std::uint32_t tokens = 0;
};

class PendingBatch {
public:
    PendingBatch() noexcept = default;
    ~PendingBatch()         = default;

    PendingBatch(PendingBatch&& other) noexcept
        : owner_(std::exchange(other.owner_, nullptr)),
          transaction_(std::exchange(other.transaction_, 0)), rows_(other.rows_),
          row_count_(std::exchange(other.row_count_, 0)), tokens_(other.tokens_),
          row_counts_(other.row_counts_), row_stride_(other.row_stride_), timing_(other.timing_),
          constraint_failed_(other.constraint_failed_) {
        other.tokens_     = {};
        other.row_counts_ = {};
        other.row_stride_ = 0;
        other.timing_     = {};
    }

    PendingBatch& operator=(PendingBatch&&)      = delete;
    PendingBatch(const PendingBatch&)            = delete;
    PendingBatch& operator=(const PendingBatch&) = delete;

    [[nodiscard]] std::size_t row_count() const noexcept { return row_count_; }

    [[nodiscard]] std::span<const TokenId> tokens() const noexcept { return tokens_; }

    [[nodiscard]] std::span<const std::int32_t> row_counts() const noexcept { return row_counts_; }

    [[nodiscard]] std::uint32_t row_stride() const noexcept { return row_stride_; }

    [[nodiscard]] bool constraint_failed(std::size_t row) const {
        return constraint_failed_.at(row);
    }

    // The Engine's output policy is the second, host-side grammar. When it rejects a token the mask
    // let through (measured 2026-11-21: 7 of 8 speculative drafts), the row must be marked failed
    // here, before commit(): the commit contract only accepts a failed decision for a row the
    // program already considers constraint-dead ("pending transaction decision is invalid"
    // otherwise), and letting the throw escape answered 503 to every later request.
    void mark_constraint_failed(std::size_t row, bool failed) {
        constraint_failed_.at(row) = failed;
    }

    [[nodiscard]] runtime::ExecutionTiming execution_timing() const noexcept { return timing_; }

private:
    const void* owner_         = nullptr;
    std::uint64_t transaction_ = 0;
    std::array<SequenceHandle, kMaximumConcurrency> rows_{};
    std::size_t row_count_ = 0;
    std::span<const TokenId> tokens_;
    std::span<const std::int32_t> row_counts_;
    std::uint32_t row_stride_ = 0;
    runtime::ExecutionTiming timing_;
    std::array<bool, kMaximumConcurrency> constraint_failed_{};

    friend struct detail::ContractAccess;
};

struct PrefillProgress {
    runtime::BeginSummary summary;
    std::uint32_t processed_prompt_tokens = 0;
    bool complete                         = false;
    runtime::ExecutionTiming timing;
    std::optional<PendingBatch> pending;
    bool capture_ready = false;
};

struct CommitRowResult {
    runtime::CommitDisposition disposition = runtime::CommitDisposition::Active;
    GenerationTimings timings;
    SpeculativeStats speculative;

    // Fixed-size cumulative observation, including active rows without copying per-position data.
    struct SpeculativeCounters {
        std::uint64_t rounds          = 0;
        std::uint64_t drafted_tokens  = 0;
        std::uint64_t accepted_tokens = 0;
        std::uint64_t fallback_steps  = 0;
    } speculative_counters;
};

struct CommitResult {
    std::array<CommitRowResult, kMaximumConcurrency> rows{};
    std::array<bool, kMaximumConcurrency> capture_ready{};
    std::size_t row_count = 0;
    runtime::ExecutionTiming timing;
};

struct DiscardResult {
    runtime::ConsumeStatus status = runtime::ConsumeStatus::InvariantMismatch;
    std::size_t row_count         = 0;
};

struct FinishResult {
    runtime::ConsumeStatus status = runtime::ConsumeStatus::InvariantMismatch;
    GenerationTimings timings;
    SpeculativeStats speculative;
    std::optional<CheckpointHandle> checkpoint;
    // task-47: finish() is noexcept and used to swallow a failure from the finish-time
    // detach_checkpoint() (a typed KvStreamHostSsdRefused from flushing sparse QSA rows) into
    // status=InvariantMismatch, which the Engine reports as "terminal native sequence could not
    // finish" and fails every request. Keep the exception so the Engine can fail only the owning
    // request; unset when the failure was not an exception or finish succeeded.
    std::exception_ptr error;
};

struct AbortResult {
    runtime::ConsumeStatus status = runtime::ConsumeStatus::InvariantMismatch;
    GenerationTimings timings;
    SpeculativeStats speculative;
};

struct ReplayProgress {
    bool capture_ready             = false;
    std::uint32_t processed_tokens = 0;
    bool complete                  = false;
    // The completed frontier after this step, so a caller can report how far the replay got.
    std::uint32_t frontier = 0;
    runtime::ExecutionTiming timing;
};

struct CapturePreparation {
    std::uint32_t frontier = 0;
    bool reserved          = false;
    runtime::ContextResourceUsage shortage;
    std::size_t host_bytes = 0;
};
enum class ContextOperationKind : std::uint8_t { Bind, Capture, Demote, Pause };

struct ContextProgress {
    ContextOperationKind kind = ContextOperationKind::Bind;
    bool advanced             = false;
    bool complete             = false;
    bool published            = false;
    std::optional<SequenceHandle> sequence;
    std::optional<ResumeState> paused;
    // Which route restored this binding and the frontiers it must rebuild. `None` for a fresh bind.
    RecoveryProgress recovery;
    std::vector<CheckpointHandle> private_points;
    std::vector<CheckpointHandle> retired_checkpoints;
    std::vector<CheckpointHandle> captured_checkpoints;
    std::vector<runtime::ContextTransferObservation> transfers;
    runtime::ContextOperationCounts operations;
    std::optional<GenerationTimings> request_timings;
    SpeculativeStats request_speculative;
};

struct PhysicalUsageSnapshot {
    runtime::ContextResourceUsage occupied;
    runtime::ContextResourceUsage capacity;
    std::size_t host_reserved_bytes      = 0;
    std::size_t host_peak_occupied_bytes = 0;
    std::uint32_t host_state_slots       = 0;
    std::size_t host_kv_bytes            = 0;
};

// task-18: observed result of a runtime QSA streamed host-tier resize. The window bounds cover
// the per-layer pinned windows (the constructor's allocation fallback can leave them different).
struct QsaStreamResizeReport {
    bool          enabled                    = false;
    // task-57: true when the resize was NOT applied because the sparse QSA SSD backing refused
    // the growth the window rebuild needed. All before/after geometry fields then carry the
    // unchanged (current) geometry; callers treat the resize as failed and back off.
    bool          refused_ssd                = false;
    std::int32_t  slots_before               = 0;
    std::int32_t  slots_after                = 0;
    std::uint64_t window_blocks_before_min   = 0;
    std::uint64_t window_blocks_before_max   = 0;
    std::uint64_t window_blocks_after_min    = 0;
    std::uint64_t window_blocks_after_max    = 0;
    std::uint64_t table_rows                 = 0;
    std::uint64_t n_blocks                   = 0;
    std::uint64_t block_bytes                = 0;
    std::uint32_t layers                     = 0;
    std::uint64_t slot_bytes_before          = 0;
    std::uint64_t slot_bytes_after           = 0;
    // task-102/R3/R4b: active QSA rows for the live StateImage residency and the index-plane
    // footprint (leaf/coarse, device vs mapped pinned host) from the actual allocated compact or
    // full index rows. index_device_bytes is the VRAM part that the startup planner still does
    // not price into `fixed` (logged only; EC must be raised explicitly to use the freed VRAM).
    std::uint64_t active_table_rows          = 0;
    std::uint64_t index_leaf_bytes           = 0;
    std::uint64_t index_coarse_bytes         = 0;
    std::uint64_t index_device_bytes         = 0;
    std::uint64_t index_host_bytes           = 0;
    // R4b: actual compact index geometry before/after a resize and the logical lane stride.
    std::uint64_t index_rows_before          = 0;
    std::uint64_t index_rows_after           = 0;
    std::uint32_t index_active_lanes_before  = 0;
    std::uint32_t index_active_lanes_after   = 0;
    std::uint32_t index_max_concurrency      = 0;
    std::uint32_t index_loop_passes          = 0;
};

// task-39: pinned host memory the streamed QSA runtime owns outside the KV window, for
// /control/state.tiers.ram. `slot_table_bytes` is the mapped window->global slot table
// (n_blocks * sizeof(int32) per tiered layer, allocated in KvStreamHostTier); `host_index_bytes`
// is the leaf/coarse index plane that lives in mapped pinned host memory (index_keys_host /
// index_key_scales_host / index_coarse_host), sized from the layer's actual geometry and flags.
struct QsaHostTierBytes {
    std::uint64_t slot_table_bytes = 0;
    std::uint64_t host_index_bytes = 0;
};

class Program {
public:
    ~Program() noexcept;
    Program(const Program&)            = delete;
    Program& operator=(const Program&) = delete;
    Program(Program&&)                 = delete;
    Program& operator=(Program&&)      = delete;
    [[nodiscard]] RequestBasePlan plan_request(PreparedPrompt&& prompt,
                                               const runtime::ResolvedExecutionOptions& options);
    // Builds a fresh plan from an existing plan's untouched prompt. Used when a live loop-depth
    // switch changes the request's execution identity: the old plan (and everything keyed by it)
    // belongs to the old graph generation, while the token ledger is replayed on the new one.
    [[nodiscard]] RequestBasePlan
        replan_request(const RequestBasePlan& base,
                       const runtime::ResolvedExecutionOptions& options);
    // Rebinds a paused request's replay control to the fresh plan before its restore binding.
    // The retained ledger and all sampling/timing state in the ResumeState are untouched.
    void rebase_resume(ResumeState& resume, const RequestBasePlan& base);
    [[nodiscard]] std::vector<float> causal_score(PreparedPrompt&& prompt,
                                                  std::uint32_t first_target);
    // Same window, same logits: each scored position's k best candidates plus the column
    // log-normalizer. See ScoreTopK in ninfer/types.h for the payload layout.
    [[nodiscard]] ScoreTopK causal_score_topk(PreparedPrompt&& prompt, std::uint32_t first_target,
                                              std::uint32_t k);
    [[nodiscard]] std::optional<SourceCandidate>
    inspect_source(const RequestBasePlan& base, std::optional<CheckpointHandle> checkpoint,
                   bool consume_source                              = false,
                   std::span<const CheckpointHandle> private_points = {},
                   std::span<const CheckpointHandle> retired_points = {}) const;
    [[nodiscard]] PrefixShortlistKey checkpoint_key(CheckpointHandle, std::uint32_t frontier) const;
    [[nodiscard]] runtime::ContextResourceUsage
        checkpoint_footprint(std::span<const CheckpointHandle>) const;
    [[nodiscard]] CheckpointSummary checkpoint_summary(CheckpointHandle checkpoint) const;
    [[nodiscard]] std::optional<CheckpointExport> export_checkpoint(CheckpointHandle checkpoint);
    [[nodiscard]] std::optional<CheckpointStateExport> export_state(CheckpointHandle checkpoint);
    [[nodiscard]] CheckpointTierGeometry checkpoint_geometry() const;
    // Third KV tier status for the plan/ledger (model_instance's TierPlan). Read-only snapshot;
    // safe before any spill has happened (lazy automatic files report file_created=false).
    [[nodiscard]] KvSpillStatus kv_spill_status() const;
    // task-37: unified SSD third-tier stats (QSA backing + legacy spill + startup GC summary)
    // for /control/state.tiers.ssd. Read-only, safe before any spill/seeding has happened.
    [[nodiscard]] ninfer::runtime::SsdTierStats ssd_tier_stats() const;
    // Live room in the Device page pool. A caller that is about to import a checkpoint asks this
    // first: taking the last free page turns the next request's allocation into a failure.
    [[nodiscard]] CheckpointPoolHeadroom checkpoint_pool_headroom() const;
    // Whether this program can be served by a record that arrived as bytes. A checkpoint-cache
    // record carries the main KV run and the state image, never the draft/backend KV, so an engine
    // running a speculative backend has no pages to bind the second address space to. The caller
    // asks this BEFORE it spends the transfer: refusing after the bytes have arrived costs the whole
    // prefix in bandwidth and answers nothing.
    [[nodiscard]] bool accepts_byte_records() const;
    // Whether the model carries state a checkpoint cannot express. Qwen4Exp keeps its PLE n-gram
    // history (nine normalized columns plus a two-token hash tail, keyed by lane) outside the
    // StateImage, so resuming a captured prefix would continue a convolution whose past is missing.
    // A true answer means reuse is refused and requests prefill cold - correct, just not cached.
    [[nodiscard]] bool has_ple_history() const;
    // Restores a checkpoint from bytes an external cache handed back, pricing the fingerprint from
    // the live layout. Returns nullopt when the bytes do not fit this program; error says why.
    [[nodiscard]] std::optional<CheckpointHandle> import_checkpoint_current_layout(
        const CheckpointExport& kv, const std::vector<std::string>& state_shards,
        std::shared_ptr<const detail::PreparedCaptureBacking> identity = nullptr,
        const PrefixShortlistKey* key = nullptr, std::string* error = nullptr,
        bool pin_pages = true, const CheckpointStateExport* sidecar = nullptr,
        runtime::CheckpointRole role = runtime::CheckpointRole::Continuation);
    // True when a checkpoint of this model has state outside the StateImage/KV page payload: the
    // PLE n-gram history or the QSA per-slot tail / index. An external cache record for such a
    // model must carry a sidecar; one without it is a miss, never a half-restored prefix.
    [[nodiscard]] bool has_checkpoint_sidecars() const;
    [[nodiscard]] CheckpointMetadata checkpoint_metadata(CheckpointHandle checkpoint) const;
    // Every live checkpoint on the same KV history, `checkpoint` included. A release quote can only
    // reach the suffix above another checkpoint's frontier, so a caller that wants a history's pages
    // back has to offer all of them at once.
    [[nodiscard]] std::vector<CheckpointHandle>
    checkpoints_sharing_history(CheckpointHandle checkpoint) const;
    // Every live checkpoint whose address shares physical pages with this one, itself included. Two
    // checkpoints on different histories can hold the same pages after a fork; releasing one of them
    // gives nothing back.
    [[nodiscard]] std::vector<CheckpointHandle>
    checkpoints_sharing_pages(CheckpointHandle checkpoint) const;
    // Diagnostics only (see ProgramImpl::debug_checkpoint_table): one line per live checkpoint.
    void debug_checkpoint_table(const char* tag) const;
    // Marks these checkpoints released and reclaims what became unreachable; returns the Main KV
    // pages that actually came back. See ProgramImpl::retire_checkpoint_group.
    [[nodiscard]] std::uint32_t
    retire_checkpoint_group(std::span<const CheckpointHandle> handles);
    [[nodiscard]] bool checkpoint_matches(CheckpointHandle checkpoint,
                                          const RequestBasePlan& base) const;
    [[nodiscard]] std::uint32_t checkpoint_recovery_frontier(CheckpointHandle retained,
                                                             const RequestBasePlan& base,
                                                             std::uint32_t target) const;
    [[nodiscard]] std::uint64_t
    checkpoint_recovery_loss(std::span<const CheckpointHandle> removed,
                             std::span<const CheckpointHandle> surviving) const;
    [[nodiscard]] bool valid_checkpoint(CheckpointHandle checkpoint) const noexcept;
    [[nodiscard]] bool release_checkpoint(CheckpointHandle checkpoint) noexcept;
    // docs/design-kv-address-lifecycle.md step 3: give back every KV address that was retired and
    // whose last reference is gone. Cheap when nothing retired, safe at any time, so the engine
    // calls it once per scheduling pass instead of waiting for an idle window.
    void reclaim_retired() noexcept;
    [[nodiscard]] bool revoke_snapshot(ResumeState& paused) noexcept;
    [[nodiscard]] runtime::ContextResourceUsage snapshot_resources(const ResumeState& paused) const;
    // Exact Host bytes freed by deleting this fixed set, with physical sharing counted once.
    [[nodiscard]] std::size_t
    host_bytes_released(std::span<const CheckpointHandle> checkpoints) const;
    [[nodiscard]] std::optional<std::size_t> pause_host_bytes(SequenceHandle sequence) const;
    [[nodiscard]] std::size_t
    release_redundant_host(std::span<const CheckpointHandle> excluded,
                           std::optional<SequenceHandle> pending_backup = std::nullopt);
    // Reservations stay owned by their lane through commit. Failure leaves prior permits intact.
    [[nodiscard]] runtime::ResourceReservation reserve_units(std::span<const ExecutionUnit> units);
    // 13.4: runtime shrink of the KV half. The caller is the engine's idle-window check; what this
    // adds is the ownership check - a retained checkpoint whose pages sit above the new edge is an
    // owner, so the shrink is refused instead of silently invalidating it. Returns the capacity in
    // effect afterwards (0 when the model has no main KV pool).
    std::uint32_t resize_kv_capacity(std::uint32_t target_pages);
    // Q67/S1: prompt tokens this lane still has to prefill (0 when it is not prefilling). The
    // cursor lives in the Program, not in the engine's request record, so the batch container asks
    // here for what a merged pass would be padded to.
    [[nodiscard]] std::uint32_t prefill_remaining(std::uint32_t lane) const;
    // Backend width ceiling of one merged prefill row (0 means a merged pass is not available for
    // this backend at all). task46: the fixed DFlash2 1024-column cap is gone; the adaptive width
    // (largest prefill class whose k rows fit the prefill chunk's column budget) bounds a row now,
    // so this is the widest class for every backend with a merged sink.
    [[nodiscard]] std::uint32_t prefill_merged_row_cap() const;
    // Counts of the rows the merged executor would actually price on this scheduling pass, in the
    // executor's priority order, with the adaptive per-row width (task46: 2 lanes -> 2048, 3..4 ->
    // 1024, 5..8 -> 512 at a 4096-column chunk), narrow-path eligibility and the capture-boundary
    // clamp applied. Lanes that cannot be a row (a capture transaction in flight, a Vision/MTP-only
    // lane, the one-token capture-frontier step) are skipped - they do not zero the rest of the
    // set. The engine calls prefill_batch_fit() on exactly these counts, so its gate and the
    // executor agree.
    [[nodiscard]] std::size_t prefill_merge_candidate_counts(std::span<std::uint32_t> out) const;
    // task40: this pass's merge scan found a prefilling lane that only the single-lane path can
    // advance (the one-token capture-frontier step, a Vision session, an MTP bridge/head). The
    // merged executor declines the rectangle while it is set, so an engine-side "can a merge form"
    // mirror must price that as no merge this pass.
    [[nodiscard]] bool prefill_merge_needs_single_lane_turn() const;
    // port (sm_89): the live edge of the KV residency contract, and how far one lane's KV has grown.
    // Under residency the Device pool deliberately holds only a subset of the logical pages (the
    // Host tier carries the rest), and the full-attention layers read the whole history every step,
    // so a request whose live history exceeds the pool cannot be served at all - not by waiting and
    // not by swapping. `kv_residency_token_limit()` is that bound in tokens as the LIVE pool edge
    // (the control plane can shrink the pool at runtime), and 0 means "no residency contract: every
    // logical page is resident". The Runtime asks the pair before it hands a lane an execution unit,
    // so a request that can never fit is refused with its numbers instead of being paused and
    // replayed against a bound it can never satisfy.
    [[nodiscard]] std::uint32_t kv_residency_token_limit() const noexcept;
    [[nodiscard]] std::uint32_t sequence_execution_frontier(SequenceHandle sequence) const noexcept;
    // The most a single Decode step adds to that frontier (its token plus the draft window when a
    // speculative backend runs). The Runtime prices a step's growth with it.
    [[nodiscard]] std::uint32_t kv_residency_step_growth() const noexcept;
    // port (sm_89): the pool is shared, so admission cannot price a request alone. This is what the
    // lanes already resident hold: one entry per live lane, each rounded up to whole pages (a lane's
    // address owns whole pages of the one physical pool) and already including one Decode step of
    // growth, because that is the part every resident lane is guaranteed. `live_tokens` is their sum
    // and `capacity_tokens` the same pool edge `kv_residency_token_limit()` reports (0 = no contract).
    struct KvResidencyBudget {
        std::uint32_t capacity_tokens = 0;
        std::uint32_t live_tokens     = 0;
        std::uint32_t lane_count      = 0;
        std::array<std::uint32_t, kMaximumConcurrency> lane_tokens{};
        // The same pricing in the pool's own unit - whole resident page groups - so a refusal can say
        // what the growth asked for and what the pool holds. `lane_pages` is each lane's demand after
        // one Decode step of growth, the quantity the Runtime compares with `capacity_pages`.
        std::uint32_t capacity_pages = 0;
        std::uint32_t live_pages     = 0;
        std::array<std::uint32_t, kMaximumConcurrency> lane_pages{};
    };
    [[nodiscard]] KvResidencyBudget kv_residency_budget() const noexcept;
    // The same pricing for a request that is not live yet: its prompt plus one step of growth,
    // rounded up to whole pages. 0 when there is no residency contract.
    [[nodiscard]] std::uint32_t kv_residency_request_tokens(std::uint32_t prompt_tokens) const noexcept;
    // port (sm_89, V10-84): read-set pricing. `kv_residency_budget()` above answers "how much of
    // the shared pool does each lane hold"; with the page-in leg on and an eviction window
    // installed the answer is the set a step ADDRESSES (sink + newest window + the selector's keep
    // set, plus the pages the lane's unit is about to write), not the lane's history - which is
    // what lets a multi-lane batch whose windows fit a small arena be admitted at all.
    // `kv_read_priced()` says which of the two answers is in force (false keeps every caller's
    // previous meaning byte for byte); `kv_read_set_lane_tokens()` is one lane's price in the same
    // unit as `kv_residency_token_limit()`, and 0 when the lane is empty or read-set pricing is
    // not active.
    [[nodiscard]] bool kv_read_priced() const noexcept;
    // True when the QSA streamed runtime is active and every full-attention layer is using it;
    // the paged main KV planes are then not a read set for admission purposes.
    [[nodiscard]] bool kv_streamed_qsa() const noexcept;
    [[nodiscard]] std::uint32_t kv_read_set_lane_tokens(std::uint32_t lane) const noexcept;
    // Q67/S1: name each lane's place in a merged prefill pass (build only; nothing executes).
    std::size_t prefill_batch_rows(std::span<const std::uint32_t> lanes,
                                   std::span<execution::PrefillRow> out);
    void report_prefill_rows(std::span<const std::uint32_t> lanes);
    // Q67/S1: what one merged prefill pass produced. `lanes`/`summaries` are the per-row bookkeeping
    // the engine needs, because commit_pending takes N lanes exactly like a decode round.
    struct MergedPrefillResult {
        PrefillProgress progress;
        std::array<std::uint32_t, kMaximumConcurrency> lanes{};
        std::array<runtime::BeginSummary, kMaximumConcurrency> summaries{};
        std::array<std::uint32_t, kMaximumConcurrency> processed_lanes{};
        std::array<std::uint32_t, kMaximumConcurrency> processed_tokens{};
        std::size_t processed_count = 0;
        std::size_t count = 0;
    };
    [[nodiscard]] std::optional<MergedPrefillResult> advance_prefill_batch();
    [[nodiscard]] bool reclaim_capture_reservation(runtime::ContextResourceUsage shortage);
    void release_units(std::span<const SequenceHandle> sequences) noexcept;
    [[nodiscard]] BindingReservation
    start_binding(const RequestBasePlan& base, runtime::LaneId lane, const SourceCandidate& source,
                  ResumeState* resume           = nullptr,
                  ExecutionUnitKind resume_kind = ExecutionUnitKind::Decode,
                  std::uint32_t resume_tokens   = 1);
    [[nodiscard]] bool start_capture(SequenceHandle sequence);
    [[nodiscard]] bool capture_is_input(SequenceHandle sequence) const;
    // task-85: cancel only an in-flight Capture transaction; false for other/no transaction.
    [[nodiscard]] bool abort_active_capture_transaction() noexcept;
    [[nodiscard]] std::optional<CapturePreparation> prepare_capture(SequenceHandle sequence);
    void skip_capture(SequenceHandle sequence);
    // Finite physical actions, each including every optional holder needed for its release.
    [[nodiscard]] ContextReclaimPlan plan_reclaim(std::span<const CheckpointHandle> allowed,
                                                  std::span<const CheckpointHandle> excluded,
                                                  runtime::ContextResourceUsage shortage) const;
    [[nodiscard]] std::vector<ContextRelease>
    plan_releases(std::span<const CheckpointHandle> allowed,
                  std::span<const CheckpointHandle> excluded,
                  runtime::ContextResourceUsage shortage) const;
    [[nodiscard]] bool start_demote(const ContextDemotion& plan);
    [[nodiscard]] bool start_pause(SequenceHandle sequence, bool save_snapshot,
                                   runtime::ExecutionTiming* timing = nullptr);
    [[nodiscard]] ContextProgress poll_context(runtime::CancellationFlagView cancellation);
    [[nodiscard]] bool has_context_transaction() const noexcept;
    // task-44: pending/context transaction introspection and cleanup used by the Engine's
    // typed-SSD-refusal request-level error path (see ProgramImpl for details).
    [[nodiscard]] bool has_pending_transaction() const noexcept;
    [[nodiscard]] bool context_transaction_lane(std::uint32_t* lane) const noexcept;
    [[nodiscard]] bool abort_context_transaction() noexcept;
    // P0-3: per-kind cost of a context transaction (Bind, Capture, Demote, Pause). Admission refuses
    // while one is engaged, so this separates "one transaction is slow" from "captures open back to
    // back". Counts, total milliseconds and the worst single one, indexed by ContextOperationKind.
    void context_transaction_timing(std::uint64_t counts[4], double total_ms[4],
                                    double max_ms[4]) const noexcept;
    // What is open right now (kind or -1), how long it has been open, and the open/replace counters.
    void context_transaction_state(int& kind, double& age_ms, std::uint64_t& opens,
                                   std::uint64_t& replaces) const noexcept;
    // Binding phases, milliseconds accumulated: 0 reservations, 1 source-ready handshake,
    // 2 state transfer setup.
    void context_transaction_phases(double out[8]) const noexcept;
    [[nodiscard]] bool context_blocks(SequenceHandle sequence) const noexcept;
    // A resumed binding retains its complete recovery capacity until committed new progress.
    [[nodiscard]] bool recovery_pending(SequenceHandle sequence) const noexcept;
    [[nodiscard]] PrefillProgress advance_prefill(SequenceHandle sequence,
                                                  runtime::ExecutionTiming* failed_timing = nullptr,
                                                  runtime::TokenMaskProvider* masks = nullptr);
    [[nodiscard]] ReplayProgress advance_replay(SequenceHandle sequence,
                                                runtime::ExecutionTiming* failed_timing = nullptr);
    [[nodiscard]] PendingBatch decode(std::span<const SequenceHandle> sequences,
                                      std::span<const runtime::RoundBudget> budgets,
                                      runtime::ExecutionTiming* failed_timing = nullptr,
                                      runtime::TokenMaskProvider* masks       = nullptr);
    // Forced control contributes to counts once. Replay does not call this operation.
    [[nodiscard]] runtime::ExecutionTiming
    append_forced_tokens(std::span<const SequenceHandle> sequences,
                         std::span<const TokenId> row_major_tokens, std::uint32_t row_stride,
                         std::span<const std::optional<std::uint32_t>> prefix_execution_splits,
                         runtime::ExecutionTiming* failed_timing = nullptr);
    [[nodiscard]] CommitResult
    commit(PendingBatch&& pending, std::span<const runtime::CommitDecision> decisions,
           runtime::CommitObservation observation  = runtime::CommitObservation::AllRows,
           runtime::ExecutionTiming* failed_timing = nullptr);
    [[nodiscard]] DiscardResult abort_pending(PendingBatch&& pending) noexcept;
    [[nodiscard]] DiscardResult discard_pending_transaction() noexcept;
    [[nodiscard]] FinishResult finish(SequenceHandle sequence) noexcept;
    [[nodiscard]] AbortResult abort(SequenceHandle sequence) noexcept;
    void fail_all_cleanup() noexcept;
    [[nodiscard]] PhysicalUsageSnapshot physical_usage() const noexcept;
    [[nodiscard]] MemorySummary memory_summary() const noexcept;
    void reset_memory_peaks() noexcept;
    // Runtime WDDM governor escape hatch: release every captured whole-step decode graph
    // (definitions + executables) and keep decoding eagerly for the rest of the process. Called
    // only by the expert-pool idle contract, never during an execution round. One-way until
    // restart; no allocation is hidden. See docs section 205.
    [[nodiscard]] bool release_decode_graphs_for_memory(const char* reason = nullptr) noexcept;
    // True when a previous release left decode on the eager fallback path (including a failed
    // recapture). Used by deferred vision-pool recapture to avoid reporting a false success.
    [[nodiscard]] bool decode_graphs_released() const noexcept;
    // True when this variant can install whole-step decode graphs (CUDA graphs are configured and
    // the legacy one-way disable flag is clear). Callers preparing an idle recapture use this to
    // avoid opening a StateImage capture slot for a variant that never captures graphs.
    [[nodiscard]] bool decode_graphs_enabled() const noexcept;
    // True when at least one whole-step decode graph family is currently installed. A host-leg
    // recipe that could not be captured runs eagerly and therefore reports false here.
    [[nodiscard]] bool has_captured_decode_graphs() const noexcept;
    // Rebuild the whole-step graph families after an idle resize under the new pool/QSA/StateImage
    // plan. The permanent host-leg expert partition is rebuilt from its seat plan before capture so
    // the graph warm-up does not fall into the dynamic split path's in-capture stream synchronise.
    // Returns true when graphs are installed again. On failure decode stays eager (one-way fallback
    // logged) until restart.
    [[nodiscard]] bool recapture_decode_graphs_for_memory() noexcept;
    // P1: the tier-0 proposal prefix rows are tunable and the controller can switch modes live.
    // These two queries let the engine's full-idle worker build the new prefix cache and rebuild
    // the captured families without restarting. `refresh` is a no-op unless `due` is true.
    [[nodiscard]] bool mtp_tier0_decode_graph_refresh_due() const noexcept;
    [[nodiscard]] bool refresh_tier0_decode_graphs_idle() noexcept;
    // task-70: return unused CUDA graph-pool blocks cached by repeated release/recapture cycles
    // to the OS. Safe at any quiescent/idle point; blocks still used by live graph execs stay.
    void trim_cuda_graph_memory_for_idle() noexcept;
    // One-way guard for a variant that can no longer capture whole-step graphs. The static-seat
    // replan no longer calls this explicitly: after the QSA host-tier window flush and the
    // partition rebuild the idle recapture is safe. It is also latched by the permanent skip
    // branches inside recapture_decode_graphs_impl() (host-leg partition unavailable or no family
    // captured); transient refusal/failure paths do not latch it. Idempotent.
    void disable_decode_graph_recapture() noexcept;
    [[nodiscard]] bool decode_graph_recapture_disabled() const noexcept;
    // The expert pool just moved (WDDM idle shrink): rebuild/materialise the static seat and
    // host-leg tables for the new pool even when this variant has no whole-step graphs (precision
    // GGML host-leg). Safe no-op when static placement is off.
    void repivot_experts_for_pool_resize() noexcept;
    // task-18: runtime streamed QSA host-tier capacity. `slots == 0` keeps the current device slot
    // count, `window_blocks == 0` keeps the current pinned window. Idle contract: no request is
    // live, the device is synchronized and captured whole-step graphs that baked the old window/
    // slot pointers were released first (EngineCore's idle resize contract owns this). Returns
    // the observed before/after capacity; a no-op on models without an enabled streamed runtime.
    [[nodiscard]] QsaStreamResizeReport
    resize_qsa_stream_capacity(std::int32_t slots, std::uint64_t window_blocks,
                               std::uint32_t index_active_lanes = 0);
    // task-39 manual-target state-image slot resize (opt-in slot-major only; idle caller).
    // R4b: also resizes the streamed-QSA compact index rows (bucket) owned by the active base
    // lanes, rolling the StateImage back if the index migration fails. Callers must have released
    // captured graphs whenever qsa_index_rows_would_change_for_lanes(target) is true.
    [[nodiscard]] bool resize_state_image_slots(std::uint32_t target_base_slots);
    [[nodiscard]] bool
    qsa_index_rows_would_change_for_lanes(std::uint32_t active_lanes) const noexcept;
    [[nodiscard]] bool state_image_elastic_enabled() const noexcept;
    [[nodiscard]] std::uint32_t state_image_active_base_slots() const noexcept;
    [[nodiscard]] std::uint32_t state_image_max_base_slots() const noexcept;
    [[nodiscard]] std::uint64_t state_image_bytes_per_base_slot() const noexcept;
    [[nodiscard]] std::uint64_t state_image_shard_staging_bytes() const noexcept;
    // task-62: see ProgramImpl; used by EngineCore's idle C8 state-tail shrink under its full
    // idle contract. Dropping a checkpoint Device replica never discards its Host replica.
    [[nodiscard]] bool state_image_slots_shrinkable(std::uint32_t target_base_slots) const noexcept;
    [[nodiscard]] std::uint32_t
    drop_checkpoint_state_image_device_replicas(std::uint32_t wanted) noexcept;
    [[nodiscard]] std::uint32_t
    state_image_droppable_checkpoint_device_replicas() const noexcept;
    // task-78: controlled DeviceOnly retained-checkpoint eviction for active-safe tail shrink
    // and low-slot admission placement (quiescent worker point; drops the prefix-cache record).
    [[nodiscard]] std::uint32_t
    drop_unreferenced_device_only_state_checkpoints(std::uint32_t wanted) noexcept;
    [[nodiscard]] std::uint32_t
    evict_unreferenced_state_checkpoints_for_lowest_slot() noexcept;
    [[nodiscard]] std::string
    state_image_tail_occupancy_text(std::uint32_t target_base_slots) const;
    // task-68: a graph recapture needs at least one reservable Device StateImage slot (a host-
    // backed checkpoint replica may be dropped safely). Pool growth is deferred before it
    // releases/captures graphs when this is false.
    [[nodiscard]] bool state_image_recapture_slot_available() const noexcept;
    // task-74: active-safe state resize support.
    [[nodiscard]] std::uint32_t state_image_device_occupied_base_slots() const noexcept;
    [[nodiscard]] bool state_image_active_resize_preserves_decode_graphs() const noexcept;
    // task-35: observable StateImage replica lifecycle (active/lane states and checkpoint states
    // by replica set, plus cumulative host-backed-device-replica / DeviceOnly-record drops).
    // Counts only; the dropping policies are unchanged. See StateReplicaCounts.
    [[nodiscard]] StateReplicaCounts state_replica_counts() const noexcept;
    [[nodiscard]] QsaStreamResizeReport qsa_stream_capacity() const noexcept;
    [[nodiscard]] QsaHostTierBytes qsa_host_tier_bytes() const noexcept;
    // task-48: startup TierBudgetPlan grant for Tree-16 VRAM scratch (bytes; 0 = not granted,
    // tree verify stays on the chain verifier). The exact dense-only plan must fit this headroom.
    [[nodiscard]] std::uint64_t tree16_scratch_headroom_bytes() const noexcept;
private:
    [[nodiscard]] bool recapture_decode_graphs_impl(const char* owner_tag) noexcept;
    explicit Program(std::unique_ptr<detail::ProgramImpl> impl) noexcept;
    std::unique_ptr<detail::ProgramImpl> impl_;
    std::uint64_t tree16_scratch_headroom_bytes_ = 0;
    friend std::unique_ptr<Program> create_program(const execution::Parameters&, SequencePlan&&,
                                                   DeviceContext&, const StartupObserver&);
};

[[nodiscard]] SequencePlanner make_sequence_planner(const execution::Parameters&, DeviceContext&,
                                                    const EngineOptions&);
// appendix IK/IL: the eviction contract is decided once at startup; this installs that decision
// so the per-round application reads it instead of re-reading the environment (the environment
// still wins, which keeps every recorded experiment reproducible). The per-dtype capability
// predicate is exported too, because the decision must respect it: NVFP4 has no absent-page
// path, so a window there would be a silent no-op (sequence.cpp:392-410).
void install_kv_eviction_window(std::uint32_t sink_pages, std::uint32_t window_pages);
[[nodiscard]] bool kv_absent_pages_supported_for(KvCacheStorage storage) noexcept;

// True when the environment already names a window. The startup decision must know this: with
// the CLI at off, an environment-named contract still wins, and reporting it as off would be
// exactly the silent skip this work removes.
[[nodiscard]] bool kv_eviction_window_from_environment_enabled() noexcept;

[[nodiscard]] std::unique_ptr<Program> create_program(const execution::Parameters&, SequencePlan&&,
                                                      DeviceContext&, const StartupObserver&);
// task-48: thread-local hand-off of the startup TierBudgetPlan's Tree-16 scratch grant to the
// Program created next on the same thread. The Program constructor consumes and clears it; default
// 0 keeps every other create_program caller (tests, tools) on the chain verifier.
void set_pending_tree16_scratch_headroom_bytes(std::uint64_t bytes) noexcept;
} // namespace ninfer::models::text_arch
