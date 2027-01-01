#pragma once
#include "models/common/text_arch/program/internal.h"
#include "core/checkpoint_fingerprint.h"
#include "core/kv_tier.h"

#include "core/arena.h"
#include "core/gdn_replay_records.h"
#include "core/host_kv_arena.h"
#include "ninfer/ops/gdn_replay.h"
#include "ninfer/ops/sampling.h"
#include "core/decode_graph.h"
#include "models/common/text_arch/frontend/prepared_prompt.h"

#include "models/common/text_arch/program/planning/startup.h"
#include "models/common/text_arch/program/storage/draft_context.h"
#include "models/common/text_arch/program/storage/host_kv_store.h"
#include "models/common/text_arch/program/storage/kv_address_space.h"
#include "models/common/text_arch/program/storage/loop_checkpoint_sidecar.h"
#include "models/common/text_arch/program/storage/state_store.h"
#include "models/common/text_arch/program/storage/ple_state.h"
#include "models/common/text_arch/program/storage/tier_source.h"
#include "models/common/text_arch/state/state_image_slot_layout.h"
#include "models/common/text_arch/program/prefix_identity.h"
#include "models/common/text_arch/program/speculative/mtp_cost_window.h"
#include "runtime/engine/ssd_tier_policy.h"
#include "core/host_context_arena.h"
#include "models/common/text_arch/execution/shape_class.h"
#include "models/common/text_arch/execution/text.h"
#include "models/common/text_arch/execution/vision.h"
#include "models/common/text_arch/program/vision_prefill.h"
#include "models/common/text_arch/state/qsa_own_kv_state.h"

#include <algorithm>
#include <cstdint>
#include <array>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <variant>
#include <vector>

namespace ninfer::models::text_arch::detail {
using execution::dimension;
using PreparedPromptData = text_arch::PreparedPromptData;

struct PreparedCaptureBacking {
    PrefixShortlistDigests digests;
    std::vector<TokenId> ledger;
    text_arch::detail::ResidentPrefixIdentity prefix_identity;
};

struct CaptureGroup {
    std::shared_ptr<const PreparedCaptureBacking> identity;
    PrefixShortlistKey key;
    std::uint32_t frontier = 0;
    std::vector<runtime::CheckpointRole> roles;
};

enum class MtpBridgeMode : std::uint8_t {
    None,
    BeforeSuffix,
    AfterExactHit,
};

struct RequestBasePlanImpl {
    std::shared_ptr<const PreparedPromptData> prompt;
    runtime::RequestPlanSummary summary;
    text_arch::PreparedContextCache context_cache;
    ops::SamplingConfig sampling;
    std::shared_ptr<const VisionControlPlan> vision_control_plan;
    std::vector<CaptureGroup> capture_groups;
    std::shared_ptr<const PreparedCaptureBacking> capture_backing;
    PrefixShortlistDigests prefix_digests;
    std::uint32_t prefix_identity_tag = 0;
    std::uint64_t loop_key            = 0;
    bool allow_prefix_reuse           = false;

    [[nodiscard]] bool accepts_capture(std::uint32_t frontier) const noexcept;
    [[nodiscard]] CaptureGroup capture_group(std::uint32_t frontier) const;
};
enum class PendingKind : std::uint8_t { None, Begin, Ordinary, Speculative };

struct PendingCandidate {
    PendingKind kind            = PendingKind::None;
    std::uint32_t base_E        = 0;
    std::uint32_t base_S        = 0;
    std::uint32_t prompt_tokens = 0;
    std::uint32_t produced      = 0;
    // MTP draft window used by the submitted round (zero means the configured wide window).
    std::uint32_t mtp_window    = 0;
    // Tree-16 rounds commit their GDN state through tree16_gdn_commit_path inside the accept
    // pass; the pending-batch replay fold must leave those rows untouched (see DFlashDecodeEgress
    // tree_gdn_committed).
    bool tree_gdn_committed     = false;
};
enum class Lifecycle : std::uint8_t {
    Empty,
    Binding,
    Prefilling,
    Replaying,
    Active,
    Pending,
    Finishable,
    Pausing
};

struct UnitDemand {
    ExecutionUnitKind kind         = ExecutionUnitKind::Decode;
    std::uint32_t tokens           = 0;
    std::uint32_t main_frontier    = 0;
    std::uint32_t backend_frontier = 0;
};

struct RecoveryPermit {
    // The active KV addresses hold the physical reservation through this coverage.
    // These frontiers distinguish reconstructed work from committed new progress.
    UnitDemand coverage;
    std::uint32_t frontier    = 0;
    std::size_t ledger_tokens = 0;
};

struct SequenceKVBundle {
    KVAddressSpaceHandle text;
    std::optional<KVAddressSpaceHandle> backend;
    // Loop adapter: one KV address per recurrent pass beyond pass 0. Owned by the binding's
    // KVHistory, never lane-owned; the binding reserves/activates/frees them like `text`.
    std::vector<KVAddressSpaceHandle> loop_passes;
};

// One mutable KV directory shared by the internal recovery points of a private history.
// Independent public/branch views own a different history and share only physical prefix pages.
struct KVHistory {
    ProgramImpl* owner = nullptr;
    KVAddressSpaceHandle text;
    std::optional<KVAddressSpaceHandle> backend;
    // Loop adapter: one extra KV address per recurrent pass beyond pass 0. Shared by the history, so
    // a fork copies the handles with the rest of the directory. Empty without loop.
    std::vector<KVAddressSpaceHandle> loop_passes;
    ~KVHistory();
};

struct DecodeGraphProfile {
    std::uint32_t batch_size             = 1;
    std::uint32_t min_execution_frontier = 0;
    std::uint32_t max_execution_frontier = 0;
    std::uint32_t topology_class         = 0;
    DecodeGraphDefinition definition;
};

struct DecodeGraphTopology {
    std::uint32_t topology_class = 0;
    DecodeGraphExecutable executable;
    std::optional<std::size_t> installed_profile;
};

struct DecodeGraphFamily {
    std::vector<DecodeGraphProfile> profiles;
    std::vector<DecodeGraphTopology> topologies;
    DecodeGraphProfile& select(std::uint32_t batch_size, std::uint32_t frontier);
    DecodeGraphExecutable& install(DecodeGraphProfile& profile);
    // Whether a captured profile covers this (batch, frontier). O1 captures batch 1 only, so a
    // wider decode step must take the eager body instead of select() throwing on missing coverage.
    [[nodiscard]] bool covers(std::uint32_t batch_size, std::uint32_t frontier) const noexcept {
        for (const auto& profile : profiles) {
            if (profile.batch_size == batch_size &&
                profile.min_execution_frontier <= frontier &&
                frontier <= profile.max_execution_frontier) {
                return true;
            }
        }
        return false;
    }
};

// A Forward stage publishes these IDs before target execution finishes. Program owns the
// pinned storage and external event together; both outlive the graphs that reference them.
struct DFlashDraftHandoff {
    PinnedHostBuffer ids;
    CudaCompletionEvent ready;

    DFlashDraftHandoff(const DeviceContext& device, std::size_t count)
        : ids(count * sizeof(TokenId)), ready(device) {}

    [[nodiscard]] std::span<TokenId> tokens() const noexcept {
        return {static_cast<TokenId*>(ids.data()), ids.size() / sizeof(TokenId)};
    }
};

struct SequenceState {
    std::shared_ptr<KVHistory> kv;
    ActiveStateBinding state;
    Tensor tail_hidden;
    std::uint32_t lane = 0;

    std::uint32_t execution_frontier = 0;
    std::uint32_t ledger_frontier    = 0;
    std::vector<TokenId> ledger;
    text_arch::detail::ResidentPrefixIdentity prefix_identity;
    text_arch::detail::PrefixShortlistDigests prefix_digests;
    std::int32_t rope_delta               = 0;
    std::uint32_t text_kv_valid           = 0;
    std::uint32_t mtp_kv_valid            = 0;
    std::uint32_t dflash_context_frontier = 0;
    std::array<TokenId, text_arch::kMtpDecodeMaximumDrafts> mtp_drafts{};
    std::uint32_t mtp_draft_count = 0;
    bool tail_hidden_valid        = false;
    bool endpoint_valid           = false;
};

struct CaptureReservation {
    ProgramImpl* owner = nullptr;
    std::vector<std::pair<CheckpointHandle, runtime::CheckpointRole>> points;
    StateImageHandle state;
    std::optional<HostContextAllocation> host;
    std::optional<DeviceKVPageReservation> main_tail;
    std::optional<DeviceKVPageReservation> backend_tail;
    std::uint32_t frontier = 0;
    ~CaptureReservation();
};

struct RequestControl {
    Lifecycle lifecycle = Lifecycle::Empty;
    PendingCandidate pending;
    ops::SamplingConfig sampling_host;
    GenerationTimings timings;
    SpeculativeStats speculative_stats;
    // P0 adaptive MTP window state: the window chosen for the last submitted round and per-position
    // opportunity/acceptance counters for the rounds actually offered at each position.
    std::uint32_t mtp_adaptive_window = 0;
    std::vector<std::uint64_t> mtp_window_rounds;
    std::vector<std::uint64_t> mtp_window_accepted;
    double mtp_window_wide_seconds       = 0.0;
    double mtp_window_low_seconds        = 0.0;
    std::uint32_t mtp_window_wide_rounds = 0;
    std::uint32_t mtp_window_low_rounds  = 0;
    std::uint32_t mtp_adaptive_decisions = 0;
    // NINFER_MTP_SPEC_COST=1: cost-aware adaptive MTP window state (speculative/mtp_cost_window.h,
    // after Strata's STRATA_SPEC_COST). Reset per request by mtp_adaptive_init; never read when
    // the switch is off.
    MtpCostWindowPolicy mtp_spec_cost;
    // P1 two-tier proposal vocabulary: while nonzero the next Draft round runs the full head.
    std::uint32_t mtp_tier0_hold = 0;
    std::shared_ptr<const RequestBasePlanImpl> base;
    std::optional<UnitDemand> permit;
    std::optional<RecoveryPermit> recovery;
    std::unique_ptr<CaptureReservation> capture_reservation;
    std::uint32_t replay_target = 0;
    std::uint32_t replay_cursor = 0;
    Lifecycle resume_lifecycle  = Lifecycle::Empty;
    bool publish_continuation   = true;
    std::vector<CaptureGroup> capture_groups;
    std::size_t next_capture = 0;
    bool capture_pending     = false;

    struct Prefill {
        PreparedPromptData prompt;
        std::optional<VisionPrefillPlan> vision_plan;
        std::unique_ptr<execution::VisionPrefillSession> vision;
        std::uint32_t base               = 0;
        std::uint32_t cursor             = 0;
        std::uint32_t prompt_tokens      = 0;
        std::uint32_t initial_mtp_extent = 0;
        double elapsed_seconds           = 0.0;
        double retired_vision_seconds    = 0.0;
        bool prepare_mtp                 = false;
        PrefixReusePath reuse            = PrefixReusePath::Root;
        MtpBridgeMode mtp_bridge         = MtpBridgeMode::None;
    };

    std::optional<Prefill> prefill;
    std::optional<Prefill> replay;
};

using LocalQsaStreamSidecar = LoopQsaStreamSidecar;
using LocalLoopStateSidecar = LoopStateSidecar;

struct CheckpointState {
    std::shared_ptr<KVHistory> kv;
    runtime::CheckpointRole role = runtime::CheckpointRole::Continuation;
    StateImageHandle state;
    std::shared_ptr<const PreparedCaptureBacking> identity;
    PrefixShortlistKey key;
    std::uint32_t frontier         = 0;
    std::uint32_t backend_frontier = 0;
    std::int32_t rope_delta        = 0;
    bool tail_hidden_valid         = false;
    // PLE n-gram history + hash tail of the captured lane at `frontier`. Qwen4Exp keeps these
    // outside the StateImage; carrying the 144 KiB sidecar lets a local prefix reuse be exact.
    std::shared_ptr<const ::ninfer::models::ple::PleSlotSnapshot> ple;
    // Q54 LMCache sidecars: an externally imported record gets a brand-new state image slot/page
    // run, so the QSA per-slot tail and (streamed) the 4-token host blocks have to travel with the
    // record. Local captures leave these empty: the lane's slot and row remain valid for reuse.
    std::vector<std::byte> qsa_tail;
    std::vector<std::byte> qsa_stream_kv;
    std::vector<std::byte> qsa_stream_index;
    std::uint32_t qsa_stream_blocks     = 0;
    std::uint32_t qsa_stream_source_row = 0;
    std::shared_ptr<const LocalQsaStreamSidecar> local_qsa_stream;
    std::shared_ptr<const LocalLoopStateSidecar> local_loop_state;
};

// What a checkpoint export hands back: the Host bytes of its KV prefix, page by page, with the
// per-page content epoch so a caller can tell whether a page changed under it.
//
// ONE definition, and it is the public one. There used to be a second struct with these same fields
// here in `detail`, and the two were bridged by a per-field copy at the import call: a member added
// to the public type simply did not arrive, which is exactly how a streamed payload was handed over
// with `fill` set at the caller and empty at the importer. Two copies of a struct that must agree are
// a guarantee that they will eventually disagree; the name now points at the single type.
using CheckpointExport = ninfer::models::text_arch::CheckpointExport;

struct CheckpointSlot {
    std::optional<CheckpointState> value;
    std::uint64_t generation = 1;
    std::uint32_t pins       = 0;
    bool reserved            = false;
    // appendix FF (M3 3.2c): when this checkpoint was last touched. Without it "keep the most recent N"
    // cannot be decided - reserve_checkpoint() only takes the first free slot.
    std::uint64_t last_used  = 0;
};

struct ResumeStateImpl {
    ProgramImpl* owner = nullptr;
    std::optional<CheckpointHandle> snapshot;
    SequenceState sequence;
    RequestControl control;
    std::uint32_t frontier = 0;
    ~ResumeStateImpl();
};

class ProgramImpl {
public:
    [[nodiscard]] RequestBasePlan replan_request_for_loop(
        const RequestBasePlan& base, const runtime::ResolvedExecutionOptions& options);
    void rebase_resume_request(ResumeState& resume, const RequestBasePlan& base);
    ProgramImpl(const execution::Parameters&, const SequencePlanImpl&, DeviceContext&,
                const StartupObserver&);
    ~ProgramImpl() noexcept;
    // task-39 manual-target (idle caller only): grow/shrink the default slot-major state image
    // pool tail. Uses StateImageVmmBlockArena mapping + DevicePool active slots + StateImageStore
    // free slots as one operation; no controller trade and no device resize outside this call.
    [[nodiscard]] bool resize_state_image_slots(std::uint32_t target_base_slots);
    [[nodiscard]] bool state_image_elastic_enabled() const noexcept;
    [[nodiscard]] std::uint32_t state_image_active_base_slots() const noexcept;
    [[nodiscard]] std::uint32_t state_image_max_base_slots() const noexcept;
    [[nodiscard]] std::uint64_t state_image_bytes_per_base_slot() const noexcept;
    [[nodiscard]] std::uint64_t state_image_shard_staging_bytes() const noexcept;
    // task-62: idle-shrink tail preparation. `state_image_slots_shrinkable` reports whether the
    // StateImageStore tail can be unmapped without touching active/pinned slots; dropping
    // checkpoint Device replicas frees their Device slots while the Host replica stays
    // authoritative (a later restore re-uploads it).
    [[nodiscard]] bool state_image_slots_shrinkable(std::uint32_t target_base_slots) const noexcept;
    [[nodiscard]] std::uint32_t
    drop_checkpoint_state_image_device_replicas(std::uint32_t wanted) noexcept;
    [[nodiscard]] std::uint32_t
    state_image_droppable_checkpoint_device_replicas() const noexcept;
    // task-78: unreferenced DeviceOnly retained checkpoints have no Host replica and no live
    // reader. Dropping one removes its prefix-cache record; only call under the quiescent
    // active-safe worker point. Host-backed checkpoint replicas are handled by the existing
    // Host-authoritative droppers above.
    [[nodiscard]] std::uint32_t
    drop_unreferenced_device_only_state_checkpoints(std::uint32_t wanted) noexcept;
    [[nodiscard]] std::uint32_t
    drop_unreferenced_device_only_state_checkpoints_below(std::uint32_t slot_limit,
                                                          std::uint32_t wanted) noexcept;
    [[nodiscard]] std::uint32_t
    evict_unreferenced_state_checkpoints_for_lowest_slot() noexcept;
    [[nodiscard]] std::string
    state_image_tail_occupancy_text(std::uint32_t target_base_slots) const;
    // task-68: can a graph recapture reserve at least one real Device StateImage slot (including
    // a safe host-backed checkpoint replica drop)? Used before releasing graphs for pool growth.
    [[nodiscard]] bool state_image_recapture_slot_available() const noexcept;
    // task-74: active-safe operations do not require an idle engine. These expose the state
    // slot occupancy (resident lanes + retained checkpoints) and whether changing the active
    // base slot count changes the pass mapping baked into a loop decode graph.
    [[nodiscard]] std::uint32_t state_image_device_occupied_base_slots() const noexcept;
    [[nodiscard]] bool state_image_active_resize_preserves_decode_graphs() const noexcept;
    // task-35: StateImage replica lifecycle snapshot (StateImageStore::replica_counts()).
    [[nodiscard]] StateReplicaCounts state_replica_counts() const noexcept;
    [[nodiscard]] RequestBasePlan plan_request(PreparedPromptData&&,
                                               const runtime::ResolvedExecutionOptions&,
                                               bool request_boundary = true);
    [[nodiscard]] std::vector<float> causal_score(PreparedPromptData&&, std::uint32_t first_target);
    // The same window scan, reporting each scored position's k best candidates and the column
    // log-normalizer instead of only the observed token's logprob. Both entries share one scan:
    // they differ in what they do with each tile's logits, never in how the logits are produced.
    [[nodiscard]] ScoreTopK causal_score_topk(PreparedPromptData&&, std::uint32_t first_target,
                                              std::uint32_t k);
    [[nodiscard]] std::optional<SourceCandidate>
    inspect_source(const RequestBasePlan&, std::optional<CheckpointHandle>, bool = false,
                   std::span<const CheckpointHandle> = {},
                   std::span<const CheckpointHandle> = {});
    // port (sm_89): Q54. Looks the prompt up in the third tier and, on a hit, imports the run as an
    // OWNERSHIP TRANSFER rather than a checkpoint record: the bytes arrive, nothing in this process
    // owns them, and the request that asked for them becomes the owner. Returns nullopt on a miss or
    // a refusal; `error` carries the reason a refusal gives, because "the tier had it but the import
    // declined" must not look like a miss.
    [[nodiscard]] std::optional<TierSource> tier_open(const RequestBasePlan& base, std::string* error);
    // PLE n-gram history or QSA per-slot tail: state a checkpoint needs outside StateImage/KV.
    [[nodiscard]] bool has_checkpoint_sidecars() const noexcept;
    [[nodiscard]] PrefixShortlistKey checkpoint_key(CheckpointHandle, std::uint32_t frontier) const;
    [[nodiscard]] runtime::ContextResourceUsage
        checkpoint_footprint(std::span<const CheckpointHandle>) const;
    [[nodiscard]] CheckpointSummary checkpoint_summary(CheckpointHandle) const;
    [[nodiscard]] CheckpointMetadata checkpoint_metadata(CheckpointHandle) const;
    // Copies a checkpoint's KV prefix out of the Host arena. The pages must already be host
    // resident; this does not demote them, because a demote is a transfer the caller schedules.
    [[nodiscard]] std::optional<CheckpointExport> export_checkpoint(CheckpointHandle);
    // The other half of export_checkpoint: KV pages alone do not resume this model.
    [[nodiscard]] std::optional<CheckpointStateExport> export_state(CheckpointHandle);
    // What the transport has to be registered with before any store or retrieve. Zero fields mean
    // the corresponding pool is not up yet, which is a caller error, not a valid geometry.
    [[nodiscard]] CheckpointTierGeometry checkpoint_geometry() const;
    [[nodiscard]] KvSpillStatus kv_spill_status() const;
    // task-37: SSD third-tier stats. ssd_spill_stats() reports the legacy spill store (plan-time
    // fields from the Program constructor plus the live KVSpillFile state); ssd_tier_stats()
    // aggregates the QSA backing store (QsaStreamRuntime::ssd_stats()) and the spill store with
    // the startup GC summary for /control/state.tiers.ssd and the [tier-plan] ssd wiring.
    [[nodiscard]] ninfer::runtime::SsdStoreStats ssd_spill_stats() const;
    [[nodiscard]] ninfer::runtime::SsdTierStats ssd_tier_stats() const;
    // Live occupancy of the Device page pool. Read per restore, not cached: what matters is whether
    // the pages are free at the moment the restore wants them.
    [[nodiscard]] CheckpointPoolHeadroom checkpoint_pool_headroom() const;
    // Restores a state image from its shards. Verifies the state half of the fingerprint first;
    // the caller is responsible for the KV half, which this cannot see.
    // Restores KV pages and a state image into one checkpoint record. State first: it refuses on a
    // fingerprint mismatch before any page is allocated.
    // Diagnostic: import this checkpoint's own export into a new record and compare the bytes back.
    void verify_import_round_trip(CheckpointHandle handle);
    // Diagnostic: force the failure path and check that nothing was left allocated.
    void verify_import_rollback(CheckpointHandle handle);
    // Q54: the import in its own form. Everything an import brings in -- the KV run as a brand-new
    // inactive address, the state image as a published Host replica, the frontier -- and nothing
    // else. This is the half that used to be welded to `reserve_checkpoint()`; splitting it here is
    // what lets a third-tier restore enter binding without pretending to be a record first.
    //
    // State first, then pages, then the address: the state import validates the fingerprint and can
    // refuse cheaply, and doing it before any page is allocated means a mismatched payload costs
    // nothing. On failure nothing is left allocated.
    [[nodiscard]] std::optional<TierSource> import_checkpoint_source(
        const CheckpointExport& kv, const std::vector<std::string>& state_shards,
        const ninfer::core::fingerprint::CheckpointFingerprint& want, std::string& error,
        bool pin_pages = true);
    // The other half: take a source that is already in hand and make it a checkpoint record. Only
    // the slot pool can fail here, and it fails after both halves exist, so the unwind is one call.
    [[nodiscard]] std::optional<CheckpointHandle> adopt_checkpoint_source(
        TierSource&& source, std::shared_ptr<const PreparedCaptureBacking> identity,
        const PrefixShortlistKey* key, std::string& error,
        runtime::CheckpointRole role = runtime::CheckpointRole::Continuation);
    // Gives an import back: the same release an aborted binding does, for the caller that never got
    // as far as a transaction. Safe to call twice and safe on a source that was already handed on --
    // each field is cleared as it is released.
    void discard_tier_source(TierSource& source) noexcept;
    [[nodiscard]] std::optional<CheckpointHandle> import_checkpoint(
        const CheckpointExport& kv, const std::vector<std::string>& state_shards,
        const ninfer::core::fingerprint::CheckpointFingerprint& want, std::string& error,
        std::shared_ptr<const PreparedCaptureBacking> identity = nullptr,
        const PrefixShortlistKey* key = nullptr, bool pin_pages = true);
    // Same import, priced against the layout this program has right now. For a caller restoring from
    // an external cache: it has bytes, not a fingerprint, and only the state half is checked anyway
    // (the fingerprint is what refuses an image from a different model). Deriving it here also means
    // the caller cannot forget it -- and a wrong value would not fail, it would make every restore
    // refuse for no visible reason.
    [[nodiscard]] std::optional<CheckpointHandle> import_checkpoint_current_layout(
        const CheckpointExport& kv, const std::vector<std::string>& state_shards,
        std::shared_ptr<const PreparedCaptureBacking> identity = nullptr,
        const PrefixShortlistKey* key = nullptr, std::string* error = nullptr,
        bool pin_pages = true, const CheckpointStateExport* sidecar = nullptr,
        runtime::CheckpointRole role = runtime::CheckpointRole::Continuation);
    // The same fingerprinting and shard-splitting, stopping at the source. The third tier has bytes
    // and no identity, which is exactly the case this stops for.
    [[nodiscard]] std::optional<TierSource> import_checkpoint_source_current_layout(
        const CheckpointExport& kv, const std::vector<std::string>& state_shards,
        std::string* error = nullptr, bool pin_pages = true);
    [[nodiscard]] std::optional<StateImageHandle> import_state(
        const std::vector<std::string>& shards,
        const ninfer::core::fingerprint::CheckpointFingerprint& want, std::string& error);
    // Fills the state-side fields of a fingerprint from the live layout.
    void host_state_fingerprint(ninfer::core::fingerprint::CheckpointFingerprint& out) const;
    // Copies a state image that is already Host-resident. Used to check an import by reading it
    // back through the same path the export uses, rather than trusting the write.
    [[nodiscard]] bool state_bytes(StateImageHandle state, std::vector<std::byte>& out) const;
    [[nodiscard]] bool checkpoint_matches(CheckpointHandle, const RequestBasePlan&) const;
    [[nodiscard]] std::uint32_t checkpoint_recovery_frontier(CheckpointHandle,
                                                             const RequestBasePlan&,
                                                             std::uint32_t target) const;
    [[nodiscard]] std::uint64_t checkpoint_recovery_loss(std::span<const CheckpointHandle>,
                                                         std::span<const CheckpointHandle>) const;
    [[nodiscard]] bool can_release_checkpoint(CheckpointHandle) const noexcept;
    // Marks these checkpoints released and then reclaims whatever became unreachable, returning the
    // Main KV pages that actually came back. This is the lifecycle path of
    // docs/design-kv-address-lifecycle.md: drop the slot, let the last holder retire the address,
    // reclaim it, and MEASURE - instead of quoting pages before the fact and re-validating the quote
    // afterwards. A pinned checkpoint is refused by release_checkpoint itself.
    [[nodiscard]] std::uint32_t
    retire_checkpoint_group(std::span<const CheckpointHandle> handles);
    // True when any owner inside the Program still names this address: a lane's KV history, a
    // checkpoint record, or a binding/reservation in flight. Reclaim must never free one of those -
    // the handle goes stale, require() throws, and the serving worker dies.
    [[nodiscard]] bool kv_address_named(const KVAddressSpaceHandle& handle) const noexcept;
    // The three accounts behind that answer, separately. The reclaim veto only asks "any of them?";
    // a freed address that turned out to be in use asks which account should have withheld it.
    [[nodiscard]] bool
    kv_address_named_by_sequence(const KVAddressSpaceHandle& handle) const noexcept;
    [[nodiscard]] bool
    kv_address_named_by_checkpoint(const KVAddressSpaceHandle& handle) const noexcept;
    [[nodiscard]] bool
    kv_address_named_by_transaction(const KVAddressSpaceHandle& handle) const noexcept;
    // Diagnostics only: one line per live checkpoint slot, with the address it owns. Answers "which
    // checkpoint still holds this address" without guessing from the page accounts.
    void debug_checkpoint_table(const char* tag) const;
    // Every live checkpoint that sits on the same KV history as `checkpoint`, itself included.
    // Releasing a history's pages needs all of them: one checkpoint alone can only give up the
    // suffix above another's frontier (measured: 1 of 2558 pages on a restored 163k prefix).
    [[nodiscard]] std::vector<CheckpointHandle>
    checkpoints_sharing_history(CheckpointHandle checkpoint) const;
    // Every live checkpoint whose address shares physical pages with this one, itself included. A
    // fork copies the directory, so two checkpoints on different histories can still hold the same
    // pages - and releasing one of them returns nothing. Grouping by history alone missed exactly that
    // case (measured: two slots, 2558 pages each, one victim offered).
    [[nodiscard]] std::vector<CheckpointHandle>
    checkpoints_sharing_pages(CheckpointHandle checkpoint) const;
    [[nodiscard]] std::optional<runtime::ContextResourceUsage>
        checkpoint_release_resources(std::span<const CheckpointHandle>,
                                     runtime::ContextResourceUsage) const;
    [[nodiscard]] bool release_checkpoint(CheckpointHandle) noexcept;
    void reclaim_retired() noexcept;
    void refresh_history_requirements(const std::shared_ptr<KVHistory>&, bool trim_unused = false);
    // Loop adapter: the per-pass KV addresses are engine-owned and reused across requests. A request
    // activates them with their fixed execution rows and deactivates them at the end; a history never
    // owns them, so a retried binding cannot leave an execution row leased.
    void ensure_loop_kv_pass_addresses();
    [[nodiscard]] KVAddressSpaceHandle loop_kv_pass_address(std::int32_t lane, int pass) const;
    void deactivate_loop_kv_pass_addresses(std::int32_t lane) noexcept;
    [[nodiscard]] const std::vector<KVAddressSpaceHandle>& loop_kv_pass_addresses() const noexcept;
    [[nodiscard]] bool revoke_snapshot(ResumeState&) noexcept;
    [[nodiscard]] runtime::ContextResourceUsage snapshot_resources(const ResumeState& paused) const;
    // Exact Host bytes freed by deleting this fixed set, with physical sharing counted once.
    [[nodiscard]] std::size_t
    host_bytes_released(std::span<const CheckpointHandle> checkpoints) const;
    [[nodiscard]] std::optional<std::size_t> pause_host_bytes(SequenceHandle sequence) const;
    [[nodiscard]] std::size_t
    release_redundant_host(std::span<const CheckpointHandle> excluded,
                           std::optional<SequenceHandle> pending_backup = std::nullopt);
    [[nodiscard]] runtime::ResourceReservation reserve_units(std::span<const ExecutionUnit>);
    std::uint32_t resize_kv_capacity(std::uint32_t target_pages);
    [[nodiscard]] bool reclaim_capture_reservation(runtime::ContextResourceUsage shortage);
    void release_units(std::span<const SequenceHandle>) noexcept;
    [[nodiscard]] BindingReservation start_binding(const RequestBasePlan&, runtime::LaneId,
                                                   const SourceCandidate&, ResumeState*,
                                                   ExecutionUnitKind, std::uint32_t);
    [[nodiscard]] bool start_capture(SequenceHandle);
    [[nodiscard]] bool capture_is_input(SequenceHandle) const;
    [[nodiscard]] std::optional<CapturePreparation> prepare_capture(SequenceHandle);
    void skip_capture(SequenceHandle);
    [[nodiscard]] ContextReclaimPlan plan_reclaim(std::span<const CheckpointHandle>,
                                                  std::span<const CheckpointHandle>,
                                                  runtime::ContextResourceUsage) const;
    [[nodiscard]] std::vector<ContextRelease> plan_releases(std::span<const CheckpointHandle>,
                                                            std::span<const CheckpointHandle>,
                                                            runtime::ContextResourceUsage) const;
    [[nodiscard]] bool start_demote(const ContextDemotion&);
    [[nodiscard]] bool start_pause(SequenceHandle, bool save_snapshot, runtime::ExecutionTiming*);
    [[nodiscard]] ContextProgress poll_context(runtime::CancellationFlagView);

    [[nodiscard]] bool has_context_transaction() const noexcept {
        return context_transaction_.has_value();
    }
    // task-44: a pending batch (between wrap_pending() and commit()/abort_pending()) makes
    // abort() a no-op; these expose/discard it so the Engine can fail only the affected request(s)
    // when a typed SSD refusal escapes during the commit phase.
    [[nodiscard]] bool has_pending_transaction() const noexcept {
        return pending_transaction_.has_value();
    }
    // True when a context transaction (Bind/Capture/Demote/Pause) is open; `lane` receives the
    // native lane it owns so a refusal can be attributed to the owning request/lane.
    [[nodiscard]] bool context_transaction_lane(std::uint32_t* lane) const noexcept {
        if (!context_transaction_) { return false; }
        if (lane != nullptr) { *lane = context_transaction_->lane; }
        return true;
    }
    // task-85: abort only a Capture context transaction at a quiescent worker point so queued
    // state growth is not blocked by a long optional prompt-frontier capture. Bind/Pause/Demote
    // transactions are not cancelable through this seam.
    [[nodiscard]] bool abort_active_capture_transaction() noexcept;
    // task-44: unwind whichever context transaction is open (same cleanup fail_all_cleanup()
    // uses: transfer abort, reservations released, binding forks/views/activations dropped) and
    // clear context_transaction_. Returns false when there was nothing to abort or the unwind did
    // not clear it; the Engine uses this to fail the owning request instead of the whole worker.
    [[nodiscard]] bool abort_context_transaction() noexcept;

    // P0-3: admission refuses while a context transaction is engaged, and the engine cannot tell
    // from the outside whether a lane is held back by one slow transaction or by transactions
    // opening back to back (every request captures after its prefill). Time each one by kind.
    struct TransactionTiming {
        std::uint64_t count = 0;
        double total_ms     = 0.0;
        double max_ms       = 0.0;
    };
    void note_transaction_open(ContextOperationKind kind) {
        // Called before the emplace: if the optional is already engaged, this open replaces a
        // transaction that never committed. That is the shape the burst showed (six admissions, five
        // closes) and it also resets the span, so the pair has to be counted separately.
        if (context_transaction_) { ++transaction_replaces_; }
        ++transaction_opens_;
        transaction_opened_  = std::chrono::steady_clock::now();
        transaction_mark_at_ = *transaction_opened_;
        transaction_kind_    = static_cast<int>(kind);
    }
    // Phase i is the span since the previous mark (or since open for i == 1): 1 reservations,
    // 2 source-ready handshake, 3 state transfer setup, 4 the rest. Milliseconds, accumulated.
    void note_transaction_mark(int phase) {
        if (!transaction_opened_) { return; }
        const auto now = std::chrono::steady_clock::now();
        if (phase >= 1 && phase <= 8) {
            transaction_phase_ms_[phase - 1] +=
                std::chrono::duration<double, std::milli>(now - transaction_mark_at_).count();
        }
        transaction_mark_at_ = now;
    }
    [[nodiscard]] const double* transaction_phase_ms() const noexcept {
        return transaction_phase_ms_;
    }
    void note_transaction_close() {
        if (!transaction_opened_) { return; }
        const double ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - *transaction_opened_)
                              .count();
        auto& timing = transaction_timing_[static_cast<std::size_t>(transaction_kind_) % 4];
        ++timing.count;
        timing.total_ms += ms;
        timing.max_ms = std::max(timing.max_ms, ms);
        transaction_opened_.reset();
    }
    [[nodiscard]] const TransactionTiming* transaction_timing() const noexcept {
        return transaction_timing_.data();
    }
    // What is open right now, for the engine's probe: kind, how long it has been open, and the
    // open/replace counters that a replacement would otherwise hide.
    void transaction_state(int& kind, double& age_ms, std::uint64_t& opens,
                           std::uint64_t& replaces) const noexcept {
        kind     = transaction_opened_ ? transaction_kind_ : -1;
        age_ms   = transaction_opened_
                       ? std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - *transaction_opened_)
                             .count()
                       : 0.0;
        opens    = transaction_opens_;
        replaces = transaction_replaces_;
    }

    [[nodiscard]] bool context_blocks(SequenceHandle) const noexcept;
    [[nodiscard]] bool recovery_pending(SequenceHandle) const noexcept;

    [[nodiscard]] PrefillProgress advance_prefill(SequenceHandle, runtime::ExecutionTiming*,
                                                  runtime::TokenMaskProvider*);
    [[nodiscard]] ReplayProgress advance_replay(SequenceHandle, runtime::ExecutionTiming*);
    [[nodiscard]] PendingBatch decode(std::span<const SequenceHandle>,
                                      std::span<const runtime::RoundBudget>,
                                      runtime::ExecutionTiming*, runtime::TokenMaskProvider*);
    [[nodiscard]] runtime::ExecutionTiming
    append_forced_tokens(std::span<const SequenceHandle>, std::span<const TokenId>, std::uint32_t,
                         std::span<const std::optional<std::uint32_t>>, runtime::ExecutionTiming*);
    [[nodiscard]] CommitResult commit(PendingBatch&&, std::span<const runtime::CommitDecision>,
                                      runtime::CommitObservation, runtime::ExecutionTiming*);
    [[nodiscard]] DiscardResult abort_pending(PendingBatch&&) noexcept;
    // task-44: discard the Program's in-flight pending transaction without an Engine
    // PendingBatch handle (the Engine no longer owns one after commit() took it). Clears the
    // lanes recorded in pending_transaction_ and resets it. Returns Consumed when a pending
    // transaction was discarded, the default (InvariantMismatch) when none was open.
    [[nodiscard]] DiscardResult discard_pending_transaction() noexcept;
    [[nodiscard]] FinishResult finish(SequenceHandle) noexcept;
    [[nodiscard]] AbortResult abort(SequenceHandle) noexcept;
    void fail_all_cleanup() noexcept;
    [[nodiscard]] PhysicalUsageSnapshot physical_usage() const noexcept;
    [[nodiscard]] MemorySummary memory_summary() const noexcept;
    void reset_memory_peaks() noexcept;

    // What a causal-scoring tile does with its logits. The tile is [vocab, columns] and stays valid
    // for the duration of the callback only; `targets` holds the column target tokens.
    using CausalScoreTileSink = std::function<void(
        const Tensor& logits, std::span<const TokenId> targets, std::int32_t columns)>;
    // The window scan both causal scoring entries share: state and KV per window, the chunked
    // prefill, and the staged projection that turns each scored column into logits. Returns how
    // many columns were emitted, i.e. how many positions were scored.
    [[nodiscard]] std::size_t run_causal_score(PreparedPromptData&&, std::uint32_t first_target,
                                               const CausalScoreTileSink&);

    const execution::Parameters& parameters;
    DeviceContext& device;
    const std::uint32_t capacity;
    const std::uint32_t kv_capacity;
    const std::uint32_t max_concurrency;
    const ContextCacheOptions context_cache;
    const std::uint32_t prefill_chunk;
    const std::uint32_t draft_window;
    const std::uint32_t adaptive_draft_window;
    const SpeculativeBackend speculative_backend;
    const KvCacheStorage kv_storage;
    const ProposalHead proposal_head;
    // Per-column draft confidence floor carried from the plan (0 keeps every column).
    const float draft_conf;
    const bool vision_enabled;
    const bool use_cuda_graph;
    // Runtime WDDM governor (docs section 205): whole-step decode graph definitions/executables
    // were released to free Device memory; decode takes the eager path for the rest of the
    // process. Set only under the idle contract, so no graph is destroyed under a live launch.
    bool decode_graphs_released = false;
    // task-48: startup TierBudgetPlan Tree-16 scratch headroom grant (bytes; 0 = not granted, tree
    // verify stays on the chain verifier). Filled from Program's constructor (thread-local
    // hand-off) and copied into ExecutionCore at the decode/graph construction sites.
    std::uint64_t tree16_scratch_headroom_bytes = 0;
    // One-way "eager until restart" flag. Set by explicit disable_decode_graph_recapture() and
    // by recapture_decode_graphs_impl() when a skip is permanent (static host-leg partition
    // unavailable, or prepare_graphs() declined to capture any family). Transient refusals (QSA
    // flush, StateImage capture-slot/host pressure, capture exceptions) leave it clear so the
    // engine can retry. Once set, deferred recapture stops and the engine stays eager.
    bool graph_recapture_disabled = false;
    const bool causal_scoring;
    const std::size_t kv_payload_bytes;
    // port (sm_89): the residency split this Program was built with. `kv_resident_page_groups` is the
    // Device pool's construction size, `host_kv_payload_bytes` the Host tier's claim; equal counts
    // and a zero payload on a fully resident Program, which is every plan before residency existed.
    const std::uint32_t kv_logical_page_groups;
    const std::uint32_t kv_resident_page_groups;
    const std::size_t host_kv_payload_bytes;
    const std::size_t graph_allowance_bytes;
    // Measured growth of prepare_graphs(); zero when this Program captures no graphs. Reported
    // through MemorySummary::cuda_graph as the observed counterpart of the static allowance.
    // Signed: a capture can hand memory back (the driver frees the temporary the graph replaces),
    // and storing that delta in a size_t wrapped it to ~1.7e13 MiB in the startup log.
    std::int64_t graph_prepare_increment_bytes = 0;
    const WorkspacePlan workspace_plan;

    DeviceArena persistent;
    DeviceArena workspace_storage;
    WorkspaceArena work;
    std::unique_ptr<text_arch::DecoderState> decoder;
    // task-100: one own-QSA lane visibility state per MTP QSA state slot, allocated when the
    // experimental NINFER_MTP_QSA cache is present. Device tail bytes stay in the MTP cache;
    // these cursors are the accepted-prefix/rollback layer that future attention wiring uses.
    std::vector<text_arch::QsaOwnKvLaneState> mtp_qsa_lanes;
    std::unique_ptr<HostContextArena> host_context_arena;
    std::unique_ptr<HostKVArena> host_kv_arena;
    std::unique_ptr<LogicalKVPageStore> text_kv_pages;
    std::unique_ptr<KVAddressSpaceStore> text_kv_addresses;
    std::unique_ptr<LogicalKVPageStore> backend_kv_pages;
    std::unique_ptr<KVAddressSpaceStore> backend_kv_addresses;
    std::unique_ptr<HostKVExtentStore> host_kv_extents;
    // task-37: SSD-tier planning result for the legacy spill store (directory/source/requested/
    // granted/refusal from the Program constructor; live file facts are filled by
    // ssd_spill_stats()).
    ninfer::runtime::SsdStoreStats ssd_spill_plan_info_;
    std::size_t text_host_kv_page_stride    = 0;
    std::size_t backend_host_kv_page_stride = 0;
    std::unique_ptr<text_arch::StateImageDevicePool> state_images;
    // task-39 default slot-major VMM state-image allocation. It owns the Device backing for every
    // StateImage slot; state_images is the descriptor-backed view over this same arena. There is no
    // legacy layer-major StateImage allocation or environment gate on this path.
    std::unique_ptr<text_arch::StateImageVmmBlockArena> state_slot_major_arena;
    std::unique_ptr<text_arch::HostStatePool> host_state_images;
    std::unique_ptr<StateImageStore> state_store;
    // Qwen4Exp's n-gram state, when the model carries PLE: one stage (table window, per-block
    // gate/convolution runtimes, the per-lane nine-column history and hash tails) for the whole
    // Program. Null without PLE. Every TextContext borrows it through ExecutionCore, so the history
    // is continuous across rounds and across the verify/accept split of a speculative round.
    std::unique_ptr<detail::PleProgramState> ple;
    // port (sm_89): O1's replay keeps one destination slot aside as the pre-step image. Reserved on
    // the first decode step that asks for it; when the pool has no spare slot the reservation fails
    // and the skip stays off - a property of the pool, not a size written into the code.
    std::optional<StateImageHandle> o1_step_image;
    // O1 replay also keeps the QSA per-state-slot tail (raw index records + first RoPE), which
    // lives in the persistent KV layout rather than in StateImage. Allocated on the first armed
    // single-lane step (outside capture); small (all indexed layers x slots), so a whole copy per
    // step is cheap next to the StateImage copy.
    std::unique_ptr<DeviceBuffer> o1_qsa_tail_snapshot;
    // Debug arm (NINFER_O1_QSA_FULL_STATE): whole streamed-QSA device state incl. slot payloads.
    std::unique_ptr<DeviceBuffer> o1_qsa_stream_snapshot;
    // Debug arm (NINFER_O1_KV_META): paged-KV page_score / peak / recent planes (updated by the
    // attention kernels every step, not part of StateImage).
    std::unique_ptr<DeviceBuffer> o1_kv_meta_snapshot;
    // Debug arm (NINFER_O1_INDEX_STATE): QSA leaf/coarse index key planes + scales.
    std::unique_ptr<DeviceBuffer> o1_index_snapshot;
    // O1 replay: PLE's per-lane state outside StateImage - the nine-column convolution history
    // (device) plus the Host two-token hash tail and started flag. Taken with the stage's closed
    // window at the step's snapshot point, put back before the eager replay.
    std::optional<ple::PleSlotSnapshot> o1_ple_snapshot;
    std::optional<GdnReplayRecords> replay_records;
    std::optional<ops::GdnReplayFoldPlan> replay_fold;
    std::optional<GdnReplayRecords> replay_records_low;
    std::optional<ops::GdnReplayFoldPlan> replay_fold_low;
    std::optional<DFlashPersistentState> dflash;
    text_arch::RoundState io;
    Tensor prefill_hidden;
    std::optional<Tensor> score_hidden;
    // The head-wide prefill outlet the scoring pass reads (see PersistentLayout::score_sample).
    std::optional<Tensor> score_sample;
    Tensor sampling_config;
    Tensor grammar_masks_device;
    std::optional<PinnedHostBuffer> grammar_masks_host;
    std::optional<DFlashDraftHandoff> dflash_draft_handoff;
    std::array<std::uint32_t, kMaximumConcurrency> grammar_dead_positions{};
    ops::SamplingMask bind_grammar_mask(runtime::TokenMaskProvider*, std::size_t row);
    ops::SamplingMask bind_verify_mask(runtime::TokenMaskProvider*, std::size_t row);
    ops::SamplingMask fill_grammar_mask(runtime::TokenMaskProvider*, std::size_t row,
                                        std::span<const TokenId> drafts);
    Tensor token_counts;

    VisionHandoffState vision_handoff;
    std::array<SequenceState, kMaximumConcurrency> sequences;
    // Loop adapter per-pass KV addresses: one per (lane, pass >= 1), created on first use and reused
    // for every request. Rows are lane + pass * max_concurrency (the planned T x table width).
    std::vector<KVAddressSpaceHandle> loop_kv_pass_rows_;
    std::array<RequestControl, kMaximumConcurrency> requests;
    std::array<std::uint64_t, kMaximumConcurrency> lane_epochs{};
    std::vector<CheckpointSlot> checkpoints;
    // port (sm_89): Q54's third tier. Null unless NINFER_KV_TIER_DIR names a directory; when it is
    // set, tier_selftest() runs once at startup so "the backend works" is a printed line rather
    // than an assumption. Nothing stores through it yet - see checkpoint_tier_adapter.h.
    std::unique_ptr<core::KvTier> kv_tier;
    [[nodiscard]] bool tier_selftest();

    std::optional<PinnedHostBuffer> round_host;
    std::optional<PinnedHostBuffer> score_logprobs_host;
    // Staging for the top-K view: kScoreTopkCapacity candidates per tile column, allocated once
    // with the same lifetime as score_logprobs_host. Unused by the plain score entry.
    std::optional<PinnedHostBuffer> score_topk_ids_host;
    std::optional<PinnedHostBuffer> score_topk_logprobs_host;
    std::optional<PinnedHostBuffer> score_topk_log_normalizer_host;
    TokenId* host_tokens = nullptr;
    std::optional<PinnedHostBuffer> ordinary_host;
    text_arch::OrdinaryDecodeIngress* ordinary_host_ingress = nullptr;
    text_arch::OrdinaryDecodeEgress* ordinary_host_egress   = nullptr;
    std::optional<PinnedHostBuffer> mtp_host;
    text_arch::MtpDecodeIngress* mtp_host_ingress = nullptr;
    text_arch::MtpDecodeEgress* mtp_host_egress   = nullptr;
    // NINFER_MTP_SPEC_COST_PERSIST=1: per-lane cost-aware MTP window policy kept across requests
    // (cost EMA by context bucket, per-position acceptance, proposal_q probability buckets). Only
    // touched when NINFER_MTP_SPEC_COST=1 with the PERSIST switch; otherwise the policy is reset
    // per request in RequestControl::mtp_spec_cost as in V1.
    std::array<MtpCostWindowPolicy, kMaximumConcurrency> mtp_spec_cost_lanes{};
    // NINFER_MTP_SPEC_COST_PROBS=1: pinned D2H destination for one round's raw proposal_q
    // ([16, chosen_window, batch] FP32), enqueued on the round's stream after the draft launch and
    // before the existing round wait. Allocated lazily on the first enabled round; untouched (null)
    // when the switch is off.
    std::optional<PinnedHostBuffer> mtp_cost_probs_host;
    float* mtp_cost_probs            = nullptr;
    bool mtp_cost_probs_unavailable = false;
    std::optional<PinnedHostBuffer> dflash_host;
    text_arch::DFlashDecodeIngress* dflash_host_ingress          = nullptr;
    text_arch::DFlashDecodeEgress* dflash_host_egress            = nullptr;
    text_arch::DFlashPrefillIngress* dflash_prefill_host_ingress = nullptr;

    std::size_t workspace_logical_peak_bytes = 0;
    std::size_t vision_handoff_peak_bytes    = 0;

    struct PendingTransaction {
        std::uint64_t id = 0;
        std::array<std::uint32_t, kMaximumConcurrency> lanes{};
        std::array<std::uint64_t, kMaximumConcurrency> epochs{};
        std::size_t size = 0;
    };

    std::optional<PendingTransaction> pending_transaction_;
    std::uint64_t next_transaction_id_ = 1;

    struct KVTransfer {
        LogicalKVPageStore* pages              = nullptr;
        runtime::ContextResourceClass resource = runtime::ContextResourceClass::MainKV;
        std::vector<LogicalKVPageHandle> logical;
        std::vector<DeviceKVPageHandle> physical;
        std::optional<HostKVExtentReservation> host_destination;
        std::optional<DeviceKVPageReservation> device_reservation;
        bool restore     = false;
        bool drop_device = false;
    };

    struct ContextTransaction {
        ContextOperationKind kind = ContextOperationKind::Bind;
        std::uint32_t lane        = 0;
        std::uint64_t epoch       = 0;
        std::optional<CheckpointHandle> source;
        // Q54: the third tier's half of a binding. Not a checkpoint and not `source`: it has no
        // record, no identity and no pins, and the request that adopts it owns it outright. Kept
        // beside `source` rather than replacing it so the record paths keep reading one field and
        // the tier path reads the other -- a shared type was tried and produced contradictions.
        std::optional<TierSource> tier;
        std::vector<std::pair<CheckpointHandle, runtime::CheckpointRole>> capture_points;
        std::vector<CheckpointHandle> carried_points;
        std::vector<CheckpointHandle> carried_pins;
        std::vector<std::pair<CheckpointHandle, CheckpointHandle>> carried_clones;
        std::vector<CheckpointHandle> retired_points;
        std::shared_ptr<const RequestBasePlanImpl> base;
        ResumeState* resume  = nullptr;
        // The resumed reuse frontier already equals the saved one: nothing to rebuild, so the
        // binding never enters Replay. True for a snapshot restore AND for a request paused before
        // its first committed unit (frontier 0, no snapshot) - the latter used to enter Replay with
        // an empty range and never complete.
        bool resume_without_replay = false;
        std::optional<ResumeState> paused;
        std::optional<StateImageTransfer> state_transfer;
        std::vector<KVTransfer> kv_transfers;
        std::optional<KVPrefixForkReservation> text_fork;
        std::optional<KVPrefixForkReservation> backend_fork;
        std::optional<KVActivationReservation> text_activation;
        std::optional<KVActivationReservation> backend_activation;
        std::optional<KVActivePrefixViewReservation> text_view;
        std::optional<KVActivePrefixViewReservation> backend_view;
        // Loop adapter: per-pass mirrors of the fork/activation/view reservations above. Index =
        // pass - 1; all empty without an active T>=2 loop request.
        std::vector<std::optional<KVActivePrefixViewReservation>> loop_views;
        std::vector<std::optional<KVPrefixForkReservation>> loop_forks;
        std::vector<std::optional<KVActivationReservation>> loop_activations;
        std::vector<std::optional<DeviceKVPageReservation>> loop_growths;
        std::optional<StateImageHandle> reserved_state;
        std::optional<DeviceKVPageReservation> main_growth;
        std::optional<DeviceKVPageReservation> backend_growth;
        bool binding_prepared          = false;
        std::uint32_t reuse_frontier   = 0;
        std::uint32_t backend_frontier = 0;
        UnitDemand first_unit;
        UnitDemand reservation_demand;
        std::optional<RecoveryPermit> recovery;
        std::optional<SequenceKVBundle> reserved_kv;
        std::shared_ptr<KVHistory> binding_history;
        std::shared_ptr<KVHistory> source_history;
        std::vector<runtime::ContextTransferRequirement> transfers;
        std::vector<runtime::ContextTransferObservation> observations;
        runtime::ContextOperationCounts operations;
        bool submitted             = false;
        bool preserve_state_device = true;
        bool consume_source        = false;
        bool take_private          = false;
        bool split_state           = false;
        bool backup_state          = false;
        bool adopted               = false;
        bool borrow_text           = false;
        bool borrow_backend        = false;
        bool borrow_state          = false;
        bool source_tail_hidden    = false;
    };

    std::optional<ContextTransaction> context_transaction_;
    std::array<TransactionTiming, 4> transaction_timing_{};
    std::uint64_t transaction_opens_    = 0;
    std::uint64_t transaction_replaces_ = 0;
    double transaction_phase_ms_[8]{};
    std::chrono::steady_clock::time_point transaction_mark_at_{};
    std::optional<std::chrono::steady_clock::time_point> transaction_opened_;
    int transaction_kind_ = 0;
    CudaCompletionEvent context_source_ready_;
    CudaCompletionEvent context_completion_;
    std::array<CudaEventTimer, 3> context_transfer_timers_;
    CudaEventTimer prefill_gpu_timer_;

    // Captured transfers and external events reference the buffers and events declared above.
    // Families are destroyed first, including when startup throws.
    DecodeGraphFamily ordinary_graphs;
    DecodeGraphFamily speculative_forward_graphs;
    DecodeGraphFamily speculative_finish_graphs;
    // Merged Forward+Finish graph family: one cudaGraphLaunch per MTP round (the
    // split families submit twice and the second WDDM submission stalls the GPU
    // ~2.5 ms/round on sm_89). Preferred over the split families when present.
    DecodeGraphFamily speculative_round_graphs;
    // P1: the same merged Round bodies recorded against the cached tier-0 proposal head. Decode
    // selects this family while the controller's tier-0 vocabulary policy is active and no lane
    // holds the full head; the full family above serves holds and stable mode.
    DecodeGraphFamily speculative_round_tier0_graphs;
    // What the captured tier-0 family was recorded against. Decode refuses the tier-0 family
    // when the current proposal source or tuned rows differ; the idle refresh path rebuilds the
    // cache and recaptures before selecting it.
    const void* speculative_round_tier0_source = nullptr;
    std::uint32_t speculative_round_tier0_rows = 0;

    [[nodiscard]] std::uint32_t initial_mtp_extent(const RequestBasePlanImpl&) const;
    [[nodiscard]] UnitDemand prefill_unit(std::uint32_t prompt, std::uint32_t cursor,
                                          std::uint32_t mtp_extent) const;
    [[nodiscard]] UnitDemand next_unit(const SequenceState&, const RequestControl&,
                                       ExecutionUnitKind, std::uint32_t tokens) const;
    void require_unit(std::uint32_t lane, ExecutionUnitKind, std::uint32_t tokens = 0) const;
    void settle_unit(std::uint32_t lane) noexcept;
    [[nodiscard]] bool valid_sequence(SequenceHandle) const noexcept;
    [[nodiscard]] bool valid_pending(const PendingBatch&) const noexcept;
    [[nodiscard]] bool valid_checkpoint(CheckpointHandle) const noexcept;
    [[nodiscard]] CheckpointState& checkpoint(CheckpointHandle);
    [[nodiscard]] const CheckpointState& checkpoint(CheckpointHandle) const;
    [[nodiscard]] std::optional<CheckpointHandle> reserve_checkpoint();
    [[nodiscard]] std::optional<CheckpointHandle> detach_checkpoint(SequenceState&);
    void abort_context() noexcept;
    void enqueue_context_transfers(ContextTransaction&);
    void enqueue_state_backup(ContextTransaction&);
    void copy_local_for_context(ContextTransaction&, std::int32_t source, std::int32_t destination);
    void copy_context_tail(ContextTransaction&, LogicalKVPageStore&, DeviceKVPageHandle source,
                           DeviceKVPageHandle destination, runtime::ContextResourceClass);
    void publish_context_transfers(ContextTransaction&);
    [[nodiscard]] bool prepare_backup(ContextTransaction&, CheckpointState&, bool shared_device);
    void install_binding(ContextTransaction&);
    void prepare_binding(ContextTransaction&);
    void complete_binding(ContextTransaction&, ContextProgress&);
    void restore_local_loop_state(ContextTransaction&, std::int32_t base_slot, cudaStream_t stream);
    void publish_capture(ContextTransaction&);
    [[nodiscard]] bool reserve_capture_destination(std::uint32_t lane, std::uint32_t frontier);
    void prepare_capture_boundary(std::uint32_t lane);
    [[nodiscard]] ResumeState complete_pause(ContextTransaction&);
    void install_resume_sampling(SequenceState&, RequestControl&);
    void initialize_prefill(std::uint32_t lane, std::uint32_t base);
    void initialize_captures(std::uint32_t lane, std::uint32_t from, std::uint32_t through);
    [[nodiscard]] SequenceHandle sequence_handle(std::uint32_t lane) const noexcept;
    void invalidate_lane(std::uint32_t lane) noexcept;
    [[nodiscard]] SequenceState& active_sequence(std::uint32_t lane);
    [[nodiscard]] const SequenceState& active_sequence(std::uint32_t lane) const;
    void clear_lane(SequenceState&, RequestControl&) noexcept;
    void clear_execution_failure_lanes(std::span<const std::uint32_t>) noexcept;
    void ordered_reset(SequenceState&);
    void refresh_state_views(SequenceState&);
    [[nodiscard]] StateImageSelectors state_selectors(const SequenceState&) const;
    void settle_state_fork(SequenceState&);
    void release_sequence_state(SequenceState&) noexcept;
    void release_sequence_kv(SequenceState&) noexcept;
    void ensure_sequence_kv_mapped(SequenceState&, std::uint32_t main, std::uint32_t backend = 0);
    void trim_sequence_kv(SequenceState&, std::uint32_t main, std::uint32_t backend = 0);
    void commit_sequence_kv(SequenceState&, std::uint32_t main, std::uint32_t backend = 0);
    // Applies the optional NINFER_KV_EVICT_SINK / NINFER_KV_EVICT_WINDOW eviction window to the KV
    // row named by `address` for the tokens already committed. Used for both the Main and the
    // backend (MTP / DFlash) cache. With no window configured the block table is untouched and
    // every result is unchanged.
    void apply_kv_eviction_window(KVAddressSpaceStore& addresses, PagedKVCache& cache,
                                  KVAddressSpaceHandle address);
    // P6 2c verification aid, default off: when NINFER_KV_EVICT_SCORES_DUMP names a file, write all
    // three of this row's score planes: the hit counts as "page<TAB>hits" lines (the original format,
    // kept so dumps stay comparable to the archives), the peak scores as "p<TAB>page<TAB>code" lines,
    // and the newest-rows counts as "r<TAB>page<TAB>hits" lines, each table followed by its own
    // "# stats" line. When the selector ran, its choice is written first as a "# keep ..." marker.
    // appendix FF (M3 3.2b): demote masked pages to Host instead of releasing them.
    std::uint32_t demote_absent_pages_to_host(KVAddressSpaceStore& addresses, PagedKVCache& cache,
                                              KVAddressSpaceHandle address, std::uint32_t live,
                                              std::uint32_t sink_pages, std::uint32_t window_pages,
                                              const std::vector<std::uint32_t>& keep_pages,
                                              std::uint32_t first_page);
    // appendix FJ (M3 3.3): put back the Device replica of every page the mask is about to address
    // but whose replica the eviction already gave away (appendix FI measured the set). Room is what
    // the demotion/release just returned; whatever is left unfetched is counted, never assumed away.
    std::uint32_t restore_addressed_host_pages(KVAddressSpaceStore& addresses, PagedKVCache& cache,
                                               KVAddressSpaceHandle address, std::uint32_t live,
                                               std::uint32_t sink_pages, std::uint32_t window_pages,
                                               const std::vector<std::uint32_t>& keep_pages);
    // port (sm_89, V10-79): the resident-KV leg's step half (NINFER_KV_PAGE_IN).
    // `demote_page_for_room` gives one named page back to the pool with its bytes kept on the Host
    // tier; `page_in_addressed_pages` copies every addressed page the Device does not hold back
    // into a free slot (making room as above) and republishes each into the row, returning how many
    // are still missing; `stage_step_kv_pages` is the per-step entry that computes the step's
    // addressed set.
    bool demote_page_for_room(KVAddressSpaceStore& addresses, PagedKVCache& cache,
                              KVAddressSpaceHandle address, std::uint32_t page);
    // port (sm_89, V10-81): cross-row borrowing, the same room-making when THIS row has nothing
    // left to give back. A page is taken only from another row of the same address space and only
    // when no active row addresses it in this step (correctness first: a page a step reads may
    // never leave the Device); the victim's row is marked absent exactly as its own demotion would
    // mark it, and its extent is recorded against the victim, so the victim's own page-in can bring
    // the page back through the existing path. Fairness: only a row with slack, at most half of
    // that slack per call, never the last spare page, and the victim order rotates. Returns true
    // when a slot was made available.
    bool borrow_slot_from_another_row(KVAddressSpaceStore& addresses, PagedKVCache& cache,
                                      KVAddressSpaceHandle requester, std::uint32_t live,
                                      std::uint32_t sink_pages, std::uint32_t window_pages,
                                      const std::vector<std::uint32_t>& keep_pages);
    std::uint32_t page_in_addressed_pages(KVAddressSpaceStore& addresses, PagedKVCache& cache,
                                          KVAddressSpaceHandle address, std::uint32_t live,
                                          std::uint32_t sink_pages, std::uint32_t window_pages,
                                          const std::vector<std::uint32_t>& keep_pages);
    void stage_step_kv_pages(KVAddressSpaceStore& addresses, PagedKVCache& cache,
                             KVAddressSpaceHandle address);
    // port (sm_89, V10-80): the same pass for the speculative backend's KV
    // (`sequence.kv->backend`). It has its own page store, its own execution rows and its own pool,
    // but the same demotion gives its pages back and the same draft attention addresses them, so
    // the step that reads them needs the same restore. A no-op unless the leg is on and the arena
    // is tiered.
    void stage_step_backend_kv_pages(SequenceState& state);
    // port (sm_89, V10-79): is the Device arena smaller than the logical page space? The live pool
    // edge is the authority, so a DECLARED arena (NINFER_KV_EVICT_CAPACITY) is tiered even though
    // the plan's two page counts are equal.
    [[nodiscard]] bool kv_arena_tiered() const noexcept;
    // Streamed QSA keeps K/V in its own 4-token-block host/slot authority and no longer reads the
    // old paged main KV planes. The paged pool remains for capacity accounting/history tables, but
    // its whole-history residency rule must not reject or defer otherwise legal lanes.
    [[nodiscard]] bool kv_streamed_qsa() const noexcept;

    // The last page-in pass, per address space: addressed pages with no Device replica, how many
    // were copied back, and how many had to be given back to make room. Indexed by space because
    // the backend pass runs after the text one inside the same step (V10-80), and one set of
    // counters would make the pool-account dump report whichever ran last.
    struct PageInCounters {
        std::uint32_t candidates = 0;
        std::uint32_t fetched    = 0;
        std::uint32_t evicted    = 0;
        // port (sm_89, V10-81): slots this pass obtained from ANOTHER row, so "the borrow actually
        // happened" is a number and not an inference.
        std::uint32_t borrowed = 0;
    };

    PageInCounters last_page_in_[2];
    [[nodiscard]] PageInCounters& page_in_counters(KVAddressSpaceStore& addresses) noexcept;
    // port (sm_89, V10-81): where the next cross-row borrow starts looking, per address space. The
    // rotation is what keeps one row from being the victim every time two rows are equally slack.
    std::array<std::uint32_t, 2> borrow_cursor_{};
    // Rows whose eviction mask was DEFERRED on their last decision (NINFER_KV_EVICT_DEFER). Such a
    // row still reads its whole history - the block table was left untouched on purpose - so the
    // window predicate does not describe its step, and a borrow must never treat one of its pages
    // as spare. Keyed on the score plane's data pointer, the same stable per-row key
    // g_scored_keep_by_row uses.
    std::vector<const void*> deferred_mask_rows_;
    // One shot per space: NINFER_KV_PAGE_IN_PROBE fires once for the text KV and once for the
    // backend, so a run is reproducible and a speculative run executes the round trip inside a real
    // step for both address spaces instead of only the first one it reaches.
    std::array<bool, 2> page_in_probe_done_{};
    // Pages the last demotion actually moved to Host, reported in the pool-account file so "the
    // switch did something" is measured instead of assumed (appendix FF).
    std::uint32_t last_demoted_pages_ = 0;
    std::uint32_t last_demote_stage_  = 0; // where the last demotion attempt stopped (appendix FF)
    std::uint32_t last_demote_candidates_ = 0; // masked pages it tried to move
    std::uint32_t last_demote_block_mask_ = 0; // OR of the refused pages' condition masks
    // appendix FF (M3 3.2c): how many recent checkpoints may keep their Host room (default 8, the same
    // count the Host default is written with).
    std::uint32_t host_keep_snapshots_ = 8;
    std::uint64_t checkpoint_clock_    = 0;
    // Checkpoints the last out-of-room demotion gave up (their Host KB returns to the arena).
    std::uint32_t last_stale_checkpoints_ = 0;
    [[nodiscard]] std::uint32_t release_stale_checkpoints(std::uint32_t keep) noexcept;
    // appendix FF (M3 3.2c): Host extents the demotion created, per execution row, so they can be given
    // back when the address is released. Nothing else owns them: a demoted page's descriptor is kept
    // alive by its Host replica on purpose, and only releasing the extent frees it.
    struct LiveHostExtent {
        HostKVExtentCapability capability;
        std::uint64_t age        = 0;  // demotion order; lower = older = evicted first
        std::uint32_t page_begin = 0;  // logical page span, ready for score-based victim selection
        std::uint32_t page_end   = 0;
    };
    std::map<std::int32_t, std::vector<LiveHostExtent>> live_host_extents_;
    std::uint64_t host_extent_age_ = 0;
    // Pages whose reversibility the last pressure eviction cost (they can only return by re-prefill).
    std::uint32_t last_host_evicted_pages_ = 0;
    // appendix FI (M3 3.3): pages the mask about to be applied ADDRESSES while their Device replica
    // is already gone - and, of those, how many still have a current Host replica (i.e. could be
    // fetched back). The eviction contract assumes this set is empty; the selector's per-call keep
    // set is the only way it could stop being empty. Diagnostics only, computed when the pool dump
    // is on, never read back.
    std::uint32_t last_addressed_absent_      = 0;
    std::uint32_t last_addressed_absent_host_ = 0;
    // appendix FJ (M3 3.3): the fetch half. `candidates` is every addressed page with no Device
    // replica; `fetched` is how many of them the restore actually put back; `shortfall` is the rest -
    // the number the CLOCK victim rule has to aim at. Diagnostics, but read on every decision (the
    // restore itself is not optional), so they are not gated on the dump.
    std::uint32_t last_fetch_candidates_ = 0;
    std::uint32_t last_fetched_pages_    = 0;
    std::uint32_t last_fetch_shortfall_  = 0;
    void release_live_host_extents(std::int32_t row) noexcept;
    [[nodiscard]] std::uint32_t evict_oldest_host_extent() noexcept;
    void dump_pool_account(PagedKVCache& cache);
    void dump_page_scores(KVAddressSpaceStore& addresses, PagedKVCache& cache,
                          KVAddressSpaceHandle address,
                          const std::vector<std::uint32_t>& keep_pages);

    // P6 2c B4 (appendices DN/DM), default off: NINFER_KV_EVICT_KEEP_FROM_SCORES=<k> turns the page-score
    // planes into the keep set (union of the contrast's and the every-row profile's top-k over the pages
    // the window does not keep). Requires NINFER_KV_EVICT_WINDOW and NINFER_KV_PAGE_SCORE_ROW_SPAN.
    [[nodiscard]] PagedKVCache* backend_kv_cache() noexcept;
    [[nodiscard]] const PagedKVCache* backend_kv_cache() const noexcept;
    [[nodiscard]] std::uint32_t backend_kv_valid(const SequenceState&) const noexcept;
    [[nodiscard]] PagedKVCacheView text_kv_view(const SequenceState&) const;
    [[nodiscard]] PagedKVCacheView mtp_kv_view(const SequenceState&) const;
    [[nodiscard]] PrefillProgress wrap_prefill(std::uint32_t lane, runtime::PrefillStepResult);
    [[nodiscard]] PendingBatch wrap_pending(std::span<const std::uint32_t>,
                                            const runtime::BatchedGeneratedRound&);
    [[nodiscard]] runtime::PrefillStepResult advance_prefill_raw(std::uint32_t,
                                                                 runtime::ExecutionTiming*);
    [[nodiscard]] runtime::ExecutionTiming resolve_prefill_raw(std::uint32_t, bool,
                                                               runtime::ExecutionTiming*);
    [[nodiscard]] runtime::ExecutionTiming
    resolve_pending_raw(std::span<const std::uint32_t>, std::span<const std::uint32_t>,
                        std::span<const std::uint8_t>, std::span<const std::uint8_t>,
                        std::span<const std::optional<std::uint32_t>>, runtime::ExecutionTiming*);
    void start_context_transfer_timer(runtime::ContextResourceClass);
    void stop_context_transfer_timer(runtime::ContextResourceClass);
    [[nodiscard]] runtime::ContextTransferObservation
        context_transfer_observation(runtime::ContextResourceClass,
                                     runtime::ContextTransferDirection, TransferWork, std::uint32_t,
                                     std::uint64_t) const;
    [[nodiscard]] runtime::BatchedGeneratedRound decode_raw(std::span<const std::uint32_t>,
                                                            std::span<const runtime::RoundBudget>,
                                                            runtime::ExecutionTiming*,
                                                            runtime::TokenMaskProvider*);
    void prepare_graphs();
    // P4.3'': Strata's `ple_stage_token` at the graph boundary. The engine stages the PLE window
    // from the Host before a captured body is recorded or replayed, and releases it after the
    // launch, so no Host work has to happen inside the capture.
    void stage_ordinary_ple_window(std::span<const std::uint32_t> lanes);
    void release_ordinary_ple_window();
    void install_sampling(SequenceState& sequence, RequestControl& request,
                          const ops::SamplingConfig& config);
    void set_device_i32(Tensor& tensor, std::int32_t value);
    void copy_tail(SequenceState& sequence, const Tensor& source);
    void copy_round_token();
    void
    commit_generated_prefix_identity(SequenceState& sequence, std::uint32_t base_ledger_frontier,
                                     std::span<const TokenId> accepted_tokens,
                                     std::optional<std::uint32_t> prefix_execution_split_after);
    [[nodiscard]] runtime::ExecutionTiming
    resolve_non_speculative_pending(SequenceState& sequence, RequestControl& request,
                                    std::uint32_t accepted_tokens, bool terminal,
                                    std::optional<std::uint32_t> prefix_execution_split_after,
                                    runtime::ExecutionTiming* failed_timing);
    [[nodiscard]] runtime::PrefillStepResult
    advance_prefill(SequenceState& sequence, RequestControl& request,
                    runtime::ExecutionTiming* failed_timing);
    // Q67/S1: how many prompt tokens this lane still has to prefill, 0 when it is not prefilling.
    // The batch container needs it to decide what a merged pass would be padded to; the cursor lives
    // here, not in the engine's request record.
    [[nodiscard]] std::uint32_t prefill_remaining(std::uint32_t lane) const;
    // Backend width ceiling of one merged prefill row (0 = merged prefill unavailable for the
    // active backend). task46: the adaptive width bounds a row instead of a fixed DFlash2 1024 cap.
    // The engine uses this for the fit/report candidate set, so the cost model prices the rows
    // advance_prefill_batch() can actually select.
    [[nodiscard]] std::uint32_t prefill_merged_row_cap() const;
    // task40: the lanes a merged pass can carry this turn, in priority order. Lanes that cannot be
    // a row (a capture in flight, a Vision/MTP-only lane, a capture-frontier step) are skipped
    // instead of zeroing the whole candidate set; `single_lane_turn_needed` says one of them must
    // be served by the single-lane path first, so the merged executor declines this pass.
    [[nodiscard]] std::size_t prefill_merge_candidates(
        std::span<execution::PrefillMergeCandidate> out, bool& single_lane_turn_needed) const;
    // Row counts advance_prefill_batch() would price this pass: priority order, the adaptive
    // per-row width, narrow-path checks and the capture-boundary clamp. Lanes that cannot be a row
    // are skipped; only a backend with no merged sink at all returns 0.
    [[nodiscard]] std::size_t prefill_merge_candidate_counts(std::span<std::uint32_t> out) const;
    [[nodiscard]] bool prefill_merge_needs_single_lane_turn() const;
    // port (sm_89): the live KV residency bound (0 = every logical page is resident) and how far a
    // lane's KV has actually grown. ensure_sequence_kv_mapped() refuses against the first of these;
    // the Runtime asks the pair before it grants a unit, so a request that can never fit under the
    // contract never enters the pause/replay path.
    [[nodiscard]] std::uint32_t kv_residency_token_limit() const noexcept;
    // P8: the page-in leg as the Program can actually run it - the request (on by default, with
    // NINFER_KV_PAGE_IN / NINFER_KV_NO_PAGE_IN as the explicit override and opt-out) AND a Host KV
    // tier to copy a page back from. `kv_arena_tiered()` says whether a page can be absent at all, so
    // every step-path caller asks both.
    [[nodiscard]] bool page_in_active() const noexcept;
    [[nodiscard]] std::uint32_t sequence_execution_frontier(SequenceHandle) const noexcept;
    [[nodiscard]] std::uint32_t kv_residency_step_growth() const noexcept;
    [[nodiscard]] std::uint32_t residency_device_page_capacity() const noexcept;
    // port (sm_89): the aggregate half of the residency contract. `lane_tokens` is one live lane's
    // demand - its execution frontier, or the whole prompt while it prefills or replays, plus one
    // Decode step of growth - rounded UP to whole pages, because each lane's address owns whole pages
    // of the shared pool; `kv_residency_budget()` sums those and reports the live pool edge.
    [[nodiscard]] std::uint32_t residency_lane_tokens(std::uint32_t lane,
                                                     std::uint32_t growth) const noexcept;
    [[nodiscard]] Program::KvResidencyBudget kv_residency_budget() const noexcept;
    [[nodiscard]] std::uint32_t kv_residency_request_tokens(std::uint32_t prompt_tokens) const noexcept;
    // port (sm_89, V10-84): the read-set price of one STEP. With the page-in leg on and an eviction
    // window installed, the pages a step addresses are sink + the newest window + the selector's
    // keep set (the predicate `page_in_addressed_pages()` uses), plus the pages this lane's own
    // unit is about to write and the pages its mapping already covers past the committed frontier;
    // that set - not the lane's history - is what the shared Device pool has to hold. 0 means "not
    // in force, price the history as before": the leg is off, the arena is fully resident, no
    // window is installed, the selector keeps a RATIO rather than a page count,
    // NINFER_KV_EVICT_DEFER leaves a prefilling row's block table whole, or the KV storage's
    // kernels do not honour absent pages. `..._lane_pages` prices a live lane;
    // `..._request_pages` a request that is not live yet (its read set plus its first chunk).
    [[nodiscard]] std::uint32_t read_set_fixed_pages() const noexcept;
    [[nodiscard]] std::uint32_t residency_unit_growth_pages(std::uint32_t lane) const noexcept;
    [[nodiscard]] std::uint32_t residency_pending_mapping_pages(std::uint32_t lane) const noexcept;
    [[nodiscard]] std::uint32_t read_set_lane_pages(std::uint32_t lane) const noexcept;
    [[nodiscard]] std::uint32_t read_set_lane_tokens(std::uint32_t lane) const noexcept;
    [[nodiscard]] std::uint32_t read_set_request_pages(std::uint32_t prompt_tokens) const noexcept;
    [[nodiscard]] std::uint32_t read_set_request_tokens(std::uint32_t prompt_tokens) const noexcept;
    // Q67/S1 step 1: name each lane's place in a merged pass - its own KV address row, its absolute
    // base, how many prompt tokens it contributes, and the state slots it reads and writes. Builds
    // only; nothing executes until advance_prefill_batch exists.
    std::size_t prefill_batch_rows(std::span<const std::uint32_t> lanes,
                                   std::span<execution::PrefillRow> out);
    // Prints the rows a merged pass would use. Lives here so the row type stays out of the engine's
    // headers; the engine only passes lane ids.
        void report_prefill_rows(std::span<const std::uint32_t> lanes);
    // Q67/S1 step 2: run one merged pass over the lanes that still have an interior chunk (a chunk
    // that does not finish their prompt). Interior chunks only, deliberately: the final chunk is what
    // produces a request's pending token, and that path stays exactly as it is. Returns true when a
    // merged pass ran, so the caller skips the single-lane dispatch.
    [[nodiscard]] std::optional<Program::MergedPrefillResult> advance_prefill_batch();
    void enqueue_dflash_context_append(std::span<const std::uint32_t> lanes,
                                       std::span<const std::uint32_t> starts,
                                       std::span<const std::uint32_t> counts);
    void validate_licensed_tokens(std::span<const TokenId> tokens) const;
    void mark_workspace_usage(std::size_t phase_bytes) noexcept;
    [[nodiscard]] runtime::BatchedGeneratedRound decode_ordinary_batch(
        std::span<const std::uint32_t> lanes, std::span<const runtime::RoundBudget> budgets,
        runtime::ExecutionTiming* failed_timing, runtime::TokenMaskProvider* masks);
    [[nodiscard]] runtime::BatchedGeneratedRound
    decode_mtp_batch(std::span<const std::uint32_t> lanes,
                     std::span<const runtime::RoundBudget> budgets,
                     runtime::ExecutionTiming* failed_timing, runtime::TokenMaskProvider* masks);
    [[nodiscard]] runtime::BatchedGeneratedRound
    decode_dflash_batch(std::span<const std::uint32_t> lanes,
                        std::span<const runtime::RoundBudget> budgets,
                        runtime::ExecutionTiming* failed_timing, runtime::TokenMaskProvider* masks);
};
} // namespace ninfer::models::text_arch::detail
