#pragma once

#include "core/lmcache_sidecar.h"
#include "core/lmcache_publish_policy.h"
#include "core/prefetch.h"
#include "models/common/ple.h"
#include "models/common/text_arch/program/storage/loop_checkpoint_sidecar.h"
#include "runtime/contract/resources.h"
#include "runtime/engine/context_cache/context_cost.h"
#include "runtime/engine/context_cache/checkpoint_prefetch.h"
#include "runtime/engine/context_cache/joint_planning.h"
#include "runtime/engine/context_cache/prefix_index.h"
#include "runtime/engine/context_cache/retained_quota.h"
#include "runtime/engine/context_cache/types.h"
#include "runtime/engine/host_arena_budget.h"
#include "runtime/engine/tier_budget.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ninfer::runtime {

// task-36 (#8817): before a conversation-cache restore imports Device pages, check the WDDM
// restore floor (256 MiB free on *any* Windows card, host_arena_budget.h:wddm_restore_vram_ok).
// A skipped restore is an ordinary cache miss that falls through to prefill; it must never fail
// the request. Query errors / CPU-only host tests leave the restore allowed (unknown != tight).
namespace wddm_restore_admission_detail {
inline bool allowed(const char* reason_tag) {
#if defined(_WIN32)
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices <= 0) {
        (void)cudaGetLastError();
        return true;
    }
    int original = -1;
    if (cudaGetDevice(&original) != cudaSuccess) {
        (void)cudaGetLastError();
        original = -1;
    }
    bool ok = true;
    for (int d = 0; d < devices; ++d) {
        if (cudaSetDevice(d) != cudaSuccess) {
            (void)cudaGetLastError();
            continue;
        }
        std::size_t free_bytes = 0, total_bytes = 0;
        if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
            (void)cudaGetLastError();
            continue;
        }
        if (!wddm_restore_vram_ok(static_cast<std::uint64_t>(free_bytes), true)) {
            // task-58: actual restore-skip event for /control/state.tiers.policy.fallbacks.
            tier_policy_events::note_restore_skipped_low_vram();
            std::fprintf(stderr,
                         "[lmcache] restore declined: WDDM admission %s (device=%d free=%llu MiB "
                         "< %llu MiB)\n",
                         reason_tag != nullptr ? reason_tag : "before restore", d,
                         static_cast<unsigned long long>(free_bytes >> 20),
                         static_cast<unsigned long long>(kWddmRestoreVramFloorBytes >> 20));
            std::fflush(stderr);
            ok = false;
            break;
        }
    }
    if (original >= 0 && cudaSetDevice(original) != cudaSuccess) { (void)cudaGetLastError(); }
    return ok;
#else
    (void)reason_tag;
    return true;
#endif
}
} // namespace wddm_restore_admission_detail

// Policy owns bounded logical continuations. Native owns checkpoint contents and every byte.
template <class Model>
class ResourceManager {
public:
    using Program    = typename Model::Program;
    using Base       = typename Model::RequestBasePlan;
    using Handle     = typename Model::CheckpointHandle;
    using Source     = typename Model::SourceCandidate;
    using SessionKey = typename Model::CacheSessionKey;
    using OwnerToken = ContinuationOwnerToken;

    using DemandKey =
        typename decltype(std::declval<const Base&>().prefix_shortlist_key(0))::value_type;

    // Optional writes carry only their own demand evidence. Necessary execution has no
    // admission restriction. The request owns base for the lifetime of the reclaim decision.
    struct Admission {
        CacheRetentionPriority priority;
        CacheRetentionPriority demand;
        const Base* base       = nullptr;
        std::uint32_t frontier = 0;
        std::optional<Handle> checkpoint;
        std::vector<Handle> sources;
    };

    struct ReclaimCursor {
        struct Victim {
            Handle handle;
            CacheRetentionPriority priority;
            CacheRetentionPriority demand;
        };

        struct OwnerProtection {
            OwnerToken owner;
            CacheRetentionPriority priority;
            std::uint32_t proven_frontier;
            std::vector<Handle> points;
        };

        // Fixed membership, order and writeback rights for one decision. Native residency
        // supplies progress; a history may still have other pages needed by a later shortage.
        std::vector<Victim> victims;
        std::vector<OwnerProtection> owners;
        // V10-02: prefixes the retention policy would rather keep. They stay in `victims` and are
        // only ranked last, because an exclusion would make a pool that is entirely retained
        // unsatisfiable (measured: an isolated request could not reserve one legal unit).
        std::vector<Handle> retained;
        // True when this cursor already offers the optional retained prefixes (the relaxed pass).
        // Kept on the cursor so a retry cannot recurse forever.
        bool relaxed = false;
        std::optional<Admission> admission;
        std::optional<std::uint64_t> gain_limit;
        std::uint64_t sacrificed = 0;
        ReclaimRights rights;
    };

    struct SourceChoice {
        Source source;
        OwnerToken owner           = 0;
        std::uint64_t shared_entry = 0;
        bool take_over             = false;
        std::optional<OwnerToken> resume_owner;
        bool session_hint               = false;
        std::uint64_t publication_order = 0;
        std::uint64_t ordinal           = 0;
    };

    struct PrefetchClaim {
        CheckpointPrefetchCache::Key key;
        CheckpointPrefetchCache::EntryPtr lease;
    };

    struct CheckpointPrefetchWait {
        bool pending             = false;
        bool v1_fallback_started = false;
        std::uint64_t v1_fallback_bytes = 0;
    };

    // The backend is optional and only consulted when the local pool yields no candidate; an
    // empty one keeps every existing path byte-identical.
    // How many publishes may be in flight, and how many bytes they may hold between them.
    //
    // The queue is bounded by ITEM, not by a read-ahead window. A publish arrives with its payload
    // already exported into memory, so charging a byte window again for it refuses the job for a
    // memory cost the caller has already paid. That was not hypothetical: one 163k prefix exports
    // to 2545 MiB, and the old 1024 MiB window refused every such publish
    // (`[publish] timing: enqueue REFUSED 0.000 s (2545 MiB)`), so the serving lane either stored
    // it synchronously (84 s of boundary, every queued request starved) or, since 67d4acc2, lost
    // the checkpoint and with it the prefix that the next request would have matched.
    //
    // The two bounds that do matter are kept: at most kPublishQueueItems payloads (one running plus
    // two waiting), and at most publish_queue_bytes() resident between them. The default ceiling
    // holds three 163k checkpoints (3 x 2545 MiB = 7.5 GiB); that is the most this queue may ever
    // hold, not an amount it tries to fill.
    static constexpr std::size_t kPublishQueueItems = 3;

    [[nodiscard]] static std::size_t publish_queue_bytes() {
        constexpr std::size_t kDefault = 8ULL * 1024 * 1024 * 1024;
        // NINFER_PUBLISH_WINDOW_MB keeps working so an existing A/B script still has a knob; it now
        // means the hard ceiling on resident publishes rather than a per-window allowance.
        for (const char* name : {"NINFER_PUBLISH_QUEUE_MB", "NINFER_PUBLISH_WINDOW_MB"}) {
            const char* value = std::getenv(name);
            if (value == nullptr || *value == '\0') { continue; }
            const long parsed = std::strtol(value, nullptr, 10);
            if (parsed <= 0) { continue; }
            return static_cast<std::size_t>(parsed) * 1024ULL * 1024ULL;
        }
        return kDefault;
    }

    // task-95: explicit retained-cache quota. Default 512 MiB total physical footprint across
    // shared prefixes and finished owners' private points; NINFER_RETAINED_CACHE_BUDGET_MB
    // overrides (0 disables the quota and restores the legacy unlimited retention for A/B).
    // Read once in the constructor: a run's budget is a property of the manager, not a live knob.
    [[nodiscard]] static std::size_t retained_cache_budget_requested() {
        constexpr std::size_t kDefaultBytes = std::size_t{512} << 20;
        const char* value = std::getenv("NINFER_RETAINED_CACHE_BUDGET_MB");
        if (value == nullptr || *value == '\0') { return kDefaultBytes; }
        if (*value == '-') { return kDefaultBytes; }
        char* end = nullptr;
        const unsigned long long mib = std::strtoull(value, &end, 10);
        if (end == value) { return kDefaultBytes; }
        if (mib == 0) { return 0; }
        if (mib > (~std::size_t{0} >> 20)) {
            return ~std::size_t{0};
        }
        return static_cast<std::size_t>(mib) << 20;
    }

    explicit ResourceManager(bool enabled, ContextMachineCostModel costs,
                             std::shared_ptr<CheckpointCacheBackend> checkpoint_cache = nullptr,
                             std::uint32_t max_concurrency = 0)
        : enabled_(enabled), costs_(std::move(costs)),
          checkpoint_cache_(std::move(checkpoint_cache)),
          prefix_retention_(prefix_retention_requested()),
          retained_cache_budget_bytes_(retained_cache_budget_requested()) {
        // Publishing costs about 1.5 s of transport for a 640-token prefix, on the path that just
        // finished capturing. Exporting stays on the calling thread (it touches Program), the
        // transfer does not.
        if (checkpoint_cache_ != nullptr) {
            publish_worker_ = std::make_unique<core::Prefetcher>(
                /*budget_bytes=*/0, /*min_usefulness=*/0.10, kPublishQueueItems,
                publish_queue_bytes());
        }
        // Async external restore: one bounded staging entry per lane the plan can have resident.
        // The capacity and worker count are the configured maximum concurrency C (not a lane count
        // measured once and written here). Zero keeps the historical synchronous path, which is
        // what tests and callers that do not know C get when they omit the argument.
        if (enabled_ && checkpoint_cache_ != nullptr && max_concurrency != 0) {
            checkpoint_prefetch_ = std::make_unique<CheckpointPrefetchCache>(
                prefetch_capacity(max_concurrency),
                [cache = checkpoint_cache_](std::span<const TokenId> tokens,
                                            std::uint64_t loop_key,
                                            std::optional<std::uint32_t> destination_slot,
                                            CheckpointFetchObserver* observer) {
                    return cache->fetch(tokens, loop_key, destination_slot, observer);
                });
            std::fprintf(stderr,
                         "[prefetch] external checkpoint staging: depth=%zu (max_concurrency %u)\n",
                         checkpoint_prefetch_->capacity(), max_concurrency);
            std::fflush(stderr);
        }
    }

    [[nodiscard]] static std::size_t prefetch_capacity(std::uint32_t max_concurrency) noexcept {
        return std::max<std::size_t>(1, max_concurrency);
    }

    // V10-02 (T156/T157, retention half): the explicit opt-in for `retained_prefixes()` below.
    //
    // Off unless NINFER_PREFIX_RETENTION names a true value; unset, empty, "0", "off", "false" and
    // "no" all mean off. Read once, in the constructor, unlike the numeric override further down
    // (which is read where each decision is taken): the policy is a property of this manager for
    // the whole run, so an A/B is "start the process with the variable", never "the policy changed
    // underneath a live cache". Nothing in this class reads it again.
    [[nodiscard]] static bool prefix_retention_requested() {
        const char* value = std::getenv("NINFER_PREFIX_RETENTION");
        if (value == nullptr || *value == '\0') { return false; }
        return std::strcmp(value, "0") != 0 && std::strcmp(value, "off") != 0 &&
               std::strcmp(value, "false") != 0 && std::strcmp(value, "no") != 0;
    }

    [[nodiscard]] std::vector<SourceChoice>
    candidates(Program& program, const Base& base, std::uint32_t maximum_frontier = UINT32_MAX,
               std::optional<OwnerToken> own_resume = std::nullopt, std::uint64_t request = 0,
               std::uint64_t publication_order = UINT64_MAX,
               std::optional<std::uint32_t> destination_slot = std::nullopt,
               bool* checkpoint_prefetch_pending = nullptr) {
        if (checkpoint_prefetch_pending != nullptr) { *checkpoint_prefetch_pending = false; }
        prune(program);
        std::vector<SourceChoice> result;
        // Qwen4Exp keeps its PLE n-gram history outside the StateImage (Program::has_ple_history),
        // so a resumed prefix would continue a convolution whose past it does not have. Refuse
        // every reuse candidate and let the request prefill cold - correct, just not cached.
        const bool ple_history = program.has_ple_history();
        // Q54: the external LMCache path carries the PLE + QSA sidecars in the state object once
        // NINFER_TIER_PLE is on (same gate as the DiskKvTier side; default off). Off keeps the
        // historical refusal: a record without a sidecar would resume with stale side state.
        static const bool external_sidecars = [] {
            const char* value = std::getenv("NINFER_TIER_PLE");
            return value != nullptr && *value != '\0' && std::strcmp(value, "0") != 0;
        }();
        if (ple_history && !ple_history_told_) {
            ple_history_told_ = true;
            std::fprintf(stderr,
                         "[prefix] PLE history sidecar enabled: local checkpoints carry the "
                         "nine-column n-gram state and hash tail; external %s\n",
                         external_sidecars ? "tier/LMCache restore carries it (NINFER_TIER_PLE=1)"
                                           : "tier restore stays off");
            std::fflush(stderr);
        }
        if (enabled_) {
            for (const auto handle : index_.matches(program, base)) {
                if (program.checkpoint_metadata(handle).frontier > maximum_frontier) { continue; }
                for (const auto& owner : owners_) {
                    const auto point =
                        std::find_if(owner.points.begin(), owner.points.end(),
                                     [&](const auto& p) { return p.handle == handle; });
                    if (point == owner.points.end()) { continue; }
                    const auto& advice = base.context_cache();
                    const bool take =
                        own_resume
                            ? *own_resume == owner.token
                            : !owner.active && owner.publication_order <= publication_order &&
                                  (!owner.session || (advice.update_session_index &&
                                                      advice.session_key == owner.session));
                    result.push_back(
                        {.source            = Source{.checkpoint = handle},
                         .owner             = owner.token,
                         .take_over         = take,
                         .resume_owner      = own_resume,
                         .session_hint      = owner.session && owner.session == advice.session_key,
                         .publication_order = owner.publication_order,
                         .ordinal           = owner.token});
                }
                for (const auto& shared : shared_) {
                    if (shared.handle != handle) { continue; }
                    result.push_back({.source       = Source{.checkpoint = handle},
                                      .shared_entry = shared.ordinal,
                                      .resume_owner = own_resume,
                                      .ordinal      = shared.ordinal});
                }
            }
        }
        result.push_back({.source = Source{}, .resume_owner = own_resume});
        if (const auto* waiting = find_waiting(request);
            waiting && waiting->choice.source.checkpoint &&
            contains(waiting->held, *waiting->choice.source.checkpoint)) {
            result.push_back(waiting->choice);
        }
        // Only when the local pool has nothing reusable. candidates() always appends an empty source
        // (the prefill choice) just above, so "no candidates" is never the question -- the question
        // is whether any candidate actually carries a checkpoint.
        const bool local_checkpoint =
            std::any_of(result.begin(), result.end(),
                        [](const SourceChoice& c) { return c.source.checkpoint.has_value(); });
        // The submit-time prefetch cannot know whether a local candidate will win. Release its claim
        // as soon as a local source is selected so the entry does not stay pinned for the request's
        // whole generation; an in-flight fetch may still finish, but nothing waits for it here.
        if (local_checkpoint && request != 0) { drop_prefetch(request); }
        if ((!ple_history || external_sidecars) && enabled_ && checkpoint_cache_ != nullptr &&
            !local_checkpoint) {
            bool pending = false;
            if (auto restored =
                    restore_from_cache(program, base, destination_slot, request, &pending)) {
                result.push_back(std::move(*restored));
            } else if (pending && checkpoint_prefetch_pending != nullptr) {
                *checkpoint_prefetch_pending = true;
            }
        }
        std::erase_if(
            result, [&](auto& choice) { return !prepare_source(program, base, choice, request); });
        const auto cost = [&](const Source& source) {
            const auto transfer = price_context_transfer_requirements(costs_, source.transfers);
            const auto prefill  = costs_.prefill_ns(source.remaining_work);
            return transfer > UINT64_MAX - prefill ? UINT64_MAX : transfer + prefill;
        };
        const auto bytes = [](const Source& source) {
            std::uint64_t total = 0;
            for (const auto& transfer : source.transfers) {
                total = transfer.work.payload_bytes > UINT64_MAX - total
                            ? UINT64_MAX
                            : total + transfer.work.payload_bytes;
            }
            return total;
        };
        std::stable_sort(result.begin(), result.end(), [&](const auto& a, const auto& b) {
            const auto left = cost(a.source), right = cost(b.source);
            if (left != right) { return left < right; }
            if (bytes(a.source) != bytes(b.source)) { return bytes(a.source) < bytes(b.source); }
            if (a.source.reused_tokens != b.source.reused_tokens) {
                return a.source.reused_tokens > b.source.reused_tokens;
            }
            if (a.session_hint != b.session_hint) { return a.session_hint; }
            if (bool(a.owner) != bool(b.owner)) { return bool(a.owner); }
            if (a.publication_order != b.publication_order) {
                return a.publication_order > b.publication_order;
            }
            return a.ordinal < b.ordinal;
        });
        // Equal handles are the same Native contents. Independently computed states with equal
        // semantic keys remain separate candidates; Native must not splice their KV and state.
        std::vector<SourceChoice> unique;
        for (auto& choice : result) {
            const auto duplicate =
                std::any_of(unique.begin(), unique.end(), [&](const auto& prior) {
                    return prior.source.checkpoint == choice.source.checkpoint &&
                           prior.source.consume_source == choice.source.consume_source &&
                           prior.source.private_points == choice.source.private_points;
                });
            if (!duplicate) { unique.push_back(std::move(choice)); }
        }
        return unique;
    }

    // External restore can be staged asynchronously at submission. The same gates as the inline
    // path below are repeated here so a request that the worker would decline is not fetched only
    // to be thrown away. They are const reads of the live Program.
    [[nodiscard]] static bool loop_restore_enabled(std::uint64_t loop_key) {
        if (loop_key < 2) { return true; }
        const char* tier_ple = std::getenv("NINFER_TIER_PLE");
        return tier_ple != nullptr && *tier_ple != '\0' && std::strcmp(tier_ple, "0") != 0;
    }

    // Called on the submitting thread (outside the engine worker) for request_id. If another
    // request already asked for the same key + destination slot this joins its entry instead of
    // starting a second retrieve; the returned shared_ptr is an independent lease. Capacity is
    // prefetch_capacity(max_concurrency) entries, and a lease keeps its entry alive after the
    // bounded lookup map has evicted it.
    bool start_prefetch(std::uint64_t request_id, std::span<const TokenId> tokens,
                        std::uint64_t loop_key,
                        std::optional<std::uint32_t> destination_slot = std::nullopt) {
        if (checkpoint_prefetch_ == nullptr || request_id == 0 || tokens.empty()) { return false; }
        CheckpointPrefetchCache::Key key{
            .tokens           = std::vector<TokenId>(tokens.begin(), tokens.end()),
            .loop_key         = loop_key,
            .destination_slot = destination_slot,
        };
        std::lock_guard lock(prefetch_mutex_);
        if (prefetch_claims_.find(request_id) != prefetch_claims_.end()) { return true; }
        auto lease = checkpoint_prefetch_->request(key);
        if (!lease) { return false; }
        prefetch_claims_.emplace(request_id, PrefetchClaim{std::move(key), std::move(lease)});
        return true;
    }

    // Releases this request's claim; other requests that joined the same key keep their own
    // leases. The fetch itself is not cancellable once started (the backend has no cancel call),
    // so it is no longer tied to this request and its bounded entry simply finishes or is evicted.
    void drop_prefetch(std::uint64_t request_id) noexcept {
        if (checkpoint_prefetch_ == nullptr || request_id == 0) { return; }
        std::lock_guard lock(prefetch_mutex_);
        prefetch_claims_.erase(request_id);
    }

    // Observability for the local-hit path: a request that selected a local checkpoint must have
    // released its staged external claim (so it neither waits for nor consumes a ready result).
    [[nodiscard]] std::size_t prefetch_claim_count() const noexcept {
        if (checkpoint_prefetch_ == nullptr) { return 0; }
        std::lock_guard lock(prefetch_mutex_);
        return prefetch_claims_.size();
    }

    // Admission policy input: while this request's staged retrieve is still Pending, report
    // whether the backend has left the cheap v2-primary phase and committed to the expensive v1
    // whole-object fallback (plus the geometry-only bytes it announced). An entry that is already
    // Ready/Failed reports pending=false; the normal ready/fallback path handles it.
    [[nodiscard]] CheckpointPrefetchWait
    prefetch_wait_info(std::uint64_t request_id) const {
        CheckpointPrefetchWait out;
        if (checkpoint_prefetch_ == nullptr || request_id == 0) { return out; }
        std::lock_guard lock(prefetch_mutex_);
        const auto claimed = prefetch_claims_.find(request_id);
        if (claimed == prefetch_claims_.end()) { return out; }
        if (checkpoint_prefetch_->state_of(claimed->second.lease) !=
            CheckpointPrefetchCache::State::Pending) {
            return out;
        }
        const auto progress = checkpoint_prefetch_->progress_of(claimed->second.lease);
        out.pending             = true;
        out.v1_fallback_started = progress.v1_fallback_started;
        out.v1_fallback_bytes   = progress.v1_fallback_bytes;
        return out;
    }

    // Stop waiting for this request's staged retrieve without cancelling the backend read: drop
    // the claim and ask the bounded cache to materialise the streamed fill in the background when
    // the worker finishes (so v1->v2 migration still runs and a later import can reuse the bytes).
    // Other requests sharing the entry keep their own leases.
    void abandon_prefetch(std::uint64_t request_id) noexcept {
        if (checkpoint_prefetch_ == nullptr || request_id == 0) { return; }
        CheckpointPrefetchCache::EntryPtr lease;
        {
            std::lock_guard lock(prefetch_mutex_);
            const auto claimed = prefetch_claims_.find(request_id);
            if (claimed == prefetch_claims_.end()) { return; }
            lease = std::move(claimed->second.lease);
            prefetch_claims_.erase(claimed);
        }
        try {
            checkpoint_prefetch_->request_background_fill(lease);
        } catch (...) {
        }
    }

    void set_prefetch_ready_callback(std::function<void()> callback) {
        if (checkpoint_prefetch_ != nullptr) {
            checkpoint_prefetch_->set_on_complete(std::move(callback));
        }
    }

    void stop_prefetch() noexcept {
        if (checkpoint_prefetch_ != nullptr) { checkpoint_prefetch_->stop(); }
    }

    // Fetches a checkpoint from the external cache and imports it as a candidate. Called only when
    // the local pool has nothing; a miss, a malformed payload or an import that the layout refuses
    // all mean the same thing to the caller -- prefill as before.
    //
    // With async prefetch configured this never calls CheckpointCacheBackend::fetch on the calling
    // (engine worker) thread: it consults the request's claim and either returns a ready result or
    // reports *prefetch_pending. Only the historical constructor path (max_concurrency omitted)
    // still fetches inline, unchanged for existing callers.
    [[nodiscard]] std::optional<SourceChoice>
    restore_from_cache(Program& program, const Base& base,
                       std::optional<std::uint32_t> destination_slot = std::nullopt,
                       std::uint64_t request_id = 0, bool* prefetch_pending = nullptr) {
        if (prefetch_pending != nullptr) { *prefetch_pending = false; }
        // Loop A: external LMCache byte records carry the loop pass>=1 sidecars (LoopState blob
        // in the version-2 sidecar) only when NINFER_TIER_PLE=1 is on. Env off keeps the measured
        // safe miss for T>=2 (cold prefill); its local checkpoints remain reusable.
        if (!loop_restore_enabled(base.loop_key())) { return std::nullopt; }
        const auto tokens = base.prompt_tokens();
        if (tokens.empty()) { return std::nullopt; }
        // task-36 (#8817): a low-VRAM Windows card skips the restore before any transfer so the
        // post-restore graph capture keeps its 256 MiB headroom. A skip is a normal cache miss.
        if (!wddm_restore_admission_detail::allowed("before conversation-cache restore")) {
            return std::nullopt;
        }
        // Refuse before the transfer, not after it: a speculative-backend engine has no address space
        // to bind the record's main KV to (the payload carries no draft KV), so fetching the prefix
        // only to decline it costs the whole block in bandwidth and answers nothing. Said once, because
        // on a long conversation this is every request.
        if (!program.accepts_byte_records()) {
            static bool told = false;
            if (!told) {
                told = true;
                std::fprintf(stderr,
                             "[lmcache] restore off: a byte record carries no draft/backend KV and "
                             "this engine runs one; requests prefill cold\n");
                std::fflush(stderr);
            }
            return std::nullopt;
        }
        std::optional<CachedCheckpoint> cached;
        if (checkpoint_prefetch_ != nullptr) {
            CheckpointPrefetchCache::EntryPtr lease;
            bool pending = false;
            {
                std::lock_guard lock(prefetch_mutex_);
                if (request_id != 0) {
                    auto claimed = prefetch_claims_.find(request_id);
                    if (claimed != prefetch_claims_.end()) {
                        // The claim is keyed by the identity known at submission. If the plan's
                        // real Loop identity (or the token sequence, or a lane-specific hint) has
                        // since changed, that staged record must not be imported: drop it and
                        // stage the actual key below.
                        const auto& claim_key = claimed->second.key;
                        const bool same_tokens =
                            claim_key.tokens.size() == tokens.size() &&
                            std::equal(claim_key.tokens.begin(), claim_key.tokens.end(),
                                       tokens.begin());
                        const bool same_loop = claim_key.loop_key == base.loop_key();
                        const bool compatible_slot =
                            !claim_key.destination_slot ||
                            claim_key.destination_slot == destination_slot;
                        if (!same_tokens || !same_loop || !compatible_slot) {
                            prefetch_claims_.erase(claimed);
                            claimed = prefetch_claims_.end();
                        }
                    }
                    if (claimed == prefetch_claims_.end()) {
                        CheckpointPrefetchCache::Key key{
                            .tokens = std::vector<TokenId>(tokens.begin(), tokens.end()),
                            .loop_key = base.loop_key(),
                            .destination_slot = destination_slot,
                        };
                        auto entry = checkpoint_prefetch_->request(key);
                        if (entry) {
                            claimed = prefetch_claims_
                                          .emplace(request_id,
                                                   PrefetchClaim{std::move(key), std::move(entry)})
                                          .first;
                        }
                    }
                    if (claimed != prefetch_claims_.end()) {
                        const auto state =
                            checkpoint_prefetch_->state_of(claimed->second.lease);
                        if (state == CheckpointPrefetchCache::State::Ready) {
                            lease = std::move(claimed->second.lease);
                            prefetch_claims_.erase(claimed);
                        } else if (state == CheckpointPrefetchCache::State::Pending) {
                            pending = true;
                        } else {
                            // Failed/consumed: the request falls back to cold prefill. Drop the
                            // claim so it does not pin an entry that can never be consumed.
                            prefetch_claims_.erase(claimed);
                        }
                    }
                } else {
                    // Direct (non-request) callers of this API still get the bounded cache, but
                    // without a request-scoped claim. This is used by focused host tests.
                    CheckpointPrefetchCache::Key key{
                        .tokens = std::vector<TokenId>(tokens.begin(), tokens.end()),
                        .loop_key = base.loop_key(),
                        .destination_slot = destination_slot,
                    };
                    lease = checkpoint_prefetch_->request(key);
                    if (lease) {
                        const auto state = checkpoint_prefetch_->state_of(lease);
                        if (state == CheckpointPrefetchCache::State::Pending) {
                            pending = true;
                            lease.reset();
                        } else if (state != CheckpointPrefetchCache::State::Ready) {
                            lease.reset();
                        }
                    }
                }
            }
            if (!lease) {
                if (pending && prefetch_pending != nullptr) { *prefetch_pending = true; }
                return std::nullopt;
            }
            // consume() takes the final lease move path, or copies if another independent lease
            // is still waiting. The lease stays alive through this import either way.
            cached = checkpoint_prefetch_->consume(lease);
        } else {
            cached = checkpoint_cache_->fetch(tokens, base.loop_key(), destination_slot);
        }
        // What the async path moved off this worker is CheckpointCacheBackend::fetch itself: the
        // LMCache state header / whole payload trip. A streamed record's remaining `fill` callback
        // is still invoked by import_checkpoint_current_layout below, on this worker, at import
        // time. Materialising that KV run in the prefetch worker would require a second
        // whole-prefix host copy per entry (2.5 GiB at 163k) and is left to a destination-staging
        // follow-up; the bounded C entries hold only header-sized payloads in the default stream
        // path.
        if (!cached || cached->page_bytes == 0) { return std::nullopt; }
        // A streamed record carries no byte vector by design; its producer fills the extent instead.
        if (!cached->fill && cached->kv_bytes.empty()) { return std::nullopt; }
        // Q54: PLE n-gram history + QSA tail/index/streamed blocks, outside StateImage/KV. A model
        // that has that state refuses a record without the sidecar; a malformed blob is a miss.
        std::optional<ninfer::core::lmcache::CheckpointSidecar> sidecar;
        if (!cached->sidecar.empty()) {
            sidecar = ninfer::core::lmcache::decode_sidecar(cached->sidecar);
            if (!sidecar) {
                std::fprintf(stderr,
                             "[lmcache] restore declined: malformed PLE/QSA sidecar (%zu B)\n",
                             cached->sidecar.size());
                std::fflush(stderr);
                return std::nullopt;
            }
        }
        if (program.has_checkpoint_sidecars() && !sidecar) {
            std::fprintf(stderr,
                         "[lmcache] restore declined: record carries no PLE/QSA sidecar\n");
            std::fflush(stderr);
            return std::nullopt;
        }

        typename Model::CheckpointExport kv;
        kv.page_bytes = cached->page_bytes;
        kv.page_count = cached->page_count != 0
                            ? cached->page_count
                            : static_cast<std::uint32_t>(cached->kv_bytes.size() /
                                                         cached->page_bytes);
        if (kv.page_count == 0) { return std::nullopt; }
        // A restored checkpoint holds Device pages for as long as it exists (import reserves them and
        // the Host-only copy is promoted lazily), so a restore that takes the last free page does not
        // fail here -- it fails later, in a request that then has nowhere to put its prompt, and that
        // request has no fallback. A miss is free; a starved request is not. So the restore declines
        // when it would eat into the reserve.
        const auto headroom = program.checkpoint_pool_headroom();
        if (headroom.capacity_pages != 0) {
            const std::uint32_t reserve = restore_reserve_pages(headroom.capacity_pages);
            const std::uint32_t need    = kv.page_count + reserve;
            if (headroom.available_pages < need) {
                std::fprintf(stderr,
                             "[lmcache] restore declined: %u page(s) + %u reserved, %u of %u free "
                             "(NINFER_LMCACHE_RESTORE_RESERVE_PAGES)\n",
                             kv.page_count, reserve, headroom.available_pages,
                             headroom.capacity_pages);
                return std::nullopt;
            }
        }
        // One of the two travels on: bytes already in hand, or the producer that will write them.
        if (std::getenv("NINFER_KVT_DEBUG") != nullptr) {
            std::fprintf(stderr, "[lmcache] cached: fill=%d pages=%u bytes=%zu\n",
                         static_cast<bool>(cached->fill) ? 1 : 0, cached->page_count,
                         cached->kv_bytes.size());
            std::fflush(stderr);
        }
        kv.kv_bytes = std::move(cached->kv_bytes);
        kv.fill     = std::move(cached->fill);
        if (std::getenv("NINFER_KVT_DEBUG") != nullptr) {
            std::fprintf(stderr, "[lmcache] export: fill=%d pages=%u\n",
                         static_cast<bool>(kv.fill) ? 1 : 0, kv.page_count);
            std::fflush(stderr);
        }
        // The cache stores bytes and the page count, not coverage history. A restored page has no
        // local content epoch, so zero is the honest value; it only feeds the "did this page change
        // under me" check, which cannot apply to bytes that were just written.
        kv.epochs.assign(kv.page_count, 0);
        // The frontier is what the record actually covers, reported by the cache: a lookup addresses
        // whole chunks, so a 410-token prompt resolves to 384. Filling in the prompt length here
        // would describe a prefix that does not exist, and inspect_source re-checks
        // checkpoint_matches -- the candidate would simply be filtered out and the request would
        // prefill as if nothing had been restored.
        kv.frontier = cached->frontier;
        // A record that covers the WHOLE prompt would put the request on the zero-suffix path, whose
        // first token is sampled from the checkpoint's tail hidden. A byte record carries the state
        // image, not the last activation, so that binding fails later with "zero-suffix reuse has no
        // target tail hidden" - a 500 on a hit. A record that stops short is an ordinary prefix and
        // is what this path can serve; anything else is a miss.
        if (kv.frontier >= base.summary().prompt_tokens) {
            std::fprintf(stderr,
                         "[lmcache] restore declined: record covers %u of %u token(s); a byte record "
                         "has no tail hidden\n",
                         kv.frontier, base.summary().prompt_tokens);
            std::fflush(stderr);
            return std::nullopt;
        }

        // Q54: hand the sidecar back to the exporter-shaped state; the importer validates its
        // geometry against the live model and refuses a record that does not fit.
        typename Model::CheckpointStateExport state_side;
        if (sidecar) {
            kv.qsa_index              = sidecar->qsa_index;
            kv.qsa_index_pages        = sidecar->qsa_index_pages;
            kv.qsa_stream_kv          = sidecar->qsa_stream_kv;
            kv.qsa_stream_index       = sidecar->qsa_stream_index;
            kv.qsa_stream_blocks      = sidecar->qsa_stream_blocks;
            kv.qsa_stream_source_row  = sidecar->qsa_stream_source_row;
            state_side.qsa_tail       = sidecar->qsa_tail;
            if (sidecar->ple_valid) {
                auto ple = std::make_shared<::ninfer::models::ple::PleSlotSnapshot>();
                ple->history = sidecar->ple_history;
                ple->tail = {sidecar->ple_tail[0], sidecar->ple_tail[1]};
                ple->started = sidecar->ple_started;
                ple->valid   = true;
                state_side.ple = std::move(ple);
            }
        }
        // Loop adapter (T>=2): the version-2 sidecar carries pass>=1 KV runs, extra StateImage
        // bytes, extra QSA tails and the all-pass streamed-QSA rows. T=1 records must not carry
        // them (a loop payload must never alias a T1 hit); T>=2 records must have them.
        if (base.loop_key() >= 2) {
            if (!sidecar || sidecar->loop_passes == 0) {
                std::fprintf(stderr,
                             "[lmcache] restore declined: loop T>=2 record carries no loop sidecar\n");
                std::fflush(stderr);
                return std::nullopt;
            }
            const std::size_t loop_passes = sidecar->loop_passes;
            const std::size_t kv_stride =
                static_cast<std::size_t>(kv.page_bytes) * kv.page_count;
            if (kv_stride == 0 || sidecar->loop_kv.size() != loop_passes * kv_stride ||
                sidecar->loop_state_images.size() % loop_passes != 0 ||
                sidecar->loop_qsa_tails.size() != loop_passes * sidecar->loop_qsa_tail_one) {
                std::fprintf(stderr,
                             "[lmcache] restore declined: loop sidecar sizes do not match the "
                             "record (passes=%zu kv=%zu state=%zu tails=%zu one=%u)\n",
                             loop_passes, sidecar->loop_kv.size(),
                             sidecar->loop_state_images.size(), sidecar->loop_qsa_tails.size(),
                             sidecar->loop_qsa_tail_one);
                std::fflush(stderr);
                return std::nullopt;
            }
            kv.loop_kv_bytes.resize(loop_passes);
            for (std::size_t pass = 0; pass < loop_passes; ++pass) {
                const auto* begin = sidecar->loop_kv.data() + pass * kv_stride;
                kv.loop_kv_bytes[pass].assign(begin, begin + kv_stride);
            }
            auto loop_state =
                std::make_shared<ninfer::models::text_arch::detail::LoopStateSidecar>();
            loop_state->base_slots = sidecar->loop_base_slots;
            loop_state->passes.resize(loop_passes);
            loop_state->qsa_tails.resize(loop_passes);
            const std::size_t image_stride = sidecar->loop_state_images.size() / loop_passes;
            for (std::size_t pass = 0; pass < loop_passes; ++pass) {
                const auto* image = sidecar->loop_state_images.data() + pass * image_stride;
                loop_state->passes[pass].assign(image, image + image_stride);
                const auto* tail =
                    sidecar->loop_qsa_tails.data() + pass * sidecar->loop_qsa_tail_one;
                loop_state->qsa_tails[pass].assign(
                    tail, tail + sidecar->loop_qsa_tail_one);
            }
            kv.loop_state = std::move(loop_state);
            if (sidecar->loop_qsa_passes != 0) {
                if (sidecar->loop_qsa_passes != loop_passes + 1U ||
                    sidecar->loop_qsa_stream_kv.size() % sidecar->loop_qsa_passes != 0 ||
                    sidecar->loop_qsa_stream_index.size() % sidecar->loop_qsa_passes != 0 ||
                    sidecar->loop_qsa_blocks == 0) {
                    std::fprintf(stderr,
                                 "[lmcache] restore declined: loop streamed-QSA sidecar is "
                                 "incomplete\n");
                    std::fflush(stderr);
                    return std::nullopt;
                }
                auto rows = std::make_shared<
                    ninfer::models::text_arch::detail::LoopQsaStreamSidecar>();
                rows->blocks = sidecar->loop_qsa_blocks;
                rows->kv.resize(sidecar->loop_qsa_passes);
                rows->index.resize(sidecar->loop_qsa_passes);
                const std::size_t kv_each =
                    sidecar->loop_qsa_stream_kv.size() / sidecar->loop_qsa_passes;
                const std::size_t index_each =
                    sidecar->loop_qsa_stream_index.size() / sidecar->loop_qsa_passes;
                for (std::uint32_t pass = 0; pass < sidecar->loop_qsa_passes; ++pass) {
                    const auto* kbegin = sidecar->loop_qsa_stream_kv.data() + pass * kv_each;
                    rows->kv[pass].assign(kbegin, kbegin + kv_each);
                    const auto* ibegin = sidecar->loop_qsa_stream_index.data() + pass * index_each;
                    rows->index[pass].assign(ibegin, ibegin + index_each);
                }
                kv.qsa_stream_rows = std::move(rows);
            }
        } else if (sidecar && (sidecar->loop_passes != 0 || !sidecar->loop_kv.empty() ||
                               sidecar->loop_state_images.size() != 0 ||
                               sidecar->loop_qsa_tails.size() != 0 ||
                               sidecar->loop_qsa_stream_kv.size() != 0)) {
            std::fprintf(stderr,
                         "[lmcache] restore declined: loop sidecar on a T=1 request\n");
            std::fflush(stderr);
            return std::nullopt;
        }

        std::string error;
        // Without this key the record is readable and never matchable: checkpoint_matches compares
        // identity_tag and digests against it, and an empty key fails both. That failure is silent --
        // the restore works once (as this candidate) and then the prefix index never returns it
        // again, which reads as "the cache stopped working".
        const auto shortlist = base.prefix_shortlist_key(kv.frontier);
        // pin_pages=false, deliberately. The default (true) keeps the creator's page reference AND
        // sets a checkpoint requirement on the address, which makes every restored page look shared:
        // measured on a 163k restore, 2557 of 2558 pages were counted as unreleasable, so the prefix
        // could never be given back and a second long request was refused with the pool 3998 of 4000
        // full. The record does not need that pin here: the import runs on this thread and
        // `choice.source.private_points` registers the owner immediately below, which is what keeps
        // prune() from reclaiming it. The authoritative bytes are on the cache server anyway.
        //
        // Role: this is a reusable prefix record, not the single-use continuation that
        // detach_checkpoint() publishes for a finished lane. A Continuation point is not carried by
        // inspect_source() across adoption, so after the request that restored it finished the
        // shorter prefix would disappear and the next identical prompt would go back to LMCache.
        // LongAnchor is the local role that survives adoption in the owner's carried points.
        // prepare_source() now also keeps the explicit private_points supplied here.
        const auto handle = program.import_checkpoint_current_layout(
            kv, cached->state_shards, base.capture_backing(),
            shortlist ? &*shortlist : nullptr, &error, /*pin_pages=*/false, &state_side,
            CheckpointRole::LongAnchor);
        if (!handle) {
            std::fprintf(stderr, "[lmcache] restore failed: %s\n", error.c_str());
            return std::nullopt;
        }

        SourceChoice choice;
        choice.source.checkpoint = *handle;
        // Both of these are required, and neither is obvious from the candidate's shape:
        //   * private_points is what actually holds the record. Without it the new owner has no
        //     points and prune() reclaims a freshly restored checkpoint out from under the request.
        //   * reused_tokens is what tells adopt() this candidate carries evidence; at zero it skips
        //     the branch that registers the owner at all.
        choice.source.private_points.push_back(*handle);
        choice.source.reused_tokens = kv.frontier;
        choice.owner                = 0;
        choice.ordinal              = ++ordinal_;
        return choice;
    }

    // Evaluation grants consumption rights but does not retire anything. Native checks the
    // complete binding before applying these grants in its ownership handoff.
    [[nodiscard]] bool prepare_source(Program& program, const Base& base, SourceChoice& choice,
                                      std::uint64_t request                   = 0,
                                      std::optional<ReclaimRights> revocation = std::nullopt) {
        const auto selected = choice.source.checkpoint;
        if (selected && !program.valid_checkpoint(*selected)) { return false; }
        auto* owner = find_owner(choice.owner);
        if (choice.take_over && (!owner || owner->publication_order != choice.publication_order ||
                                 (owner->active && choice.resume_owner != choice.owner))) {
            choice.take_over = false;
        }
        std::vector<Handle> retired;
        if (choice.take_over && selected && owner) {
            const auto frontier = program.checkpoint_metadata(*selected).frontier;
            for (const auto& point : owner->points) {
                if (point.handle == *selected || !program.valid_checkpoint(point.handle)) {
                    continue;
                }
                const auto summary = program.checkpoint_metadata(point.handle);
                if (summary.frontier > frontier && !summary.leased &&
                    consumable(point.handle, owner->token, request, revocation)) {
                    retired.push_back(point.handle);
                }
            }
        }
        auto carried = points(choice.resume_owner.value_or(choice.owner));
        // An external restore has no owner yet; its reusable point travels in
        // source.private_points. The old code consulted only the owner's points, so the restored
        // record was never carried through inspect_source()/adopt() and vanished from the local
        // index as soon as the request finished. Preserve the explicit points for that owner-less
        // case (local owner/shared candidates already carry their points above).
        if (choice.owner == 0) {
            for (const auto point : choice.source.private_points) {
                if (!contains(carried, point)) { carried.push_back(point); }
            }
        }
        if (const auto* waiting = find_waiting(request);
            waiting && waiting->choice.source.checkpoint == selected) {
            carried = waiting->choice.source.private_points;
            std::erase_if(carried, [&](auto point) { return !contains(waiting->held, point); });
        }
        const auto private_owner =
            choice.resume_owner.value_or(choice.take_over ? choice.owner : 0);
        const bool consume = selected && consumable(*selected, private_owner, request, revocation);
        auto inspected     = program.inspect_source(base, selected, consume, carried, retired);
        if (!inspected) { return false; }
        inspected->take_private =
            std::all_of(inspected->private_points.begin(), inspected->private_points.end(),
                        [&](auto point) { return consumable(point, private_owner, request); });
        choice.source = std::move(*inspected);
        return true;
    }

    // Two chunks at the default 128 tokens: below that the cache cannot address the prefix at all,
    // so an export would cost 77 MB and buy nothing.
    static constexpr std::uint32_t kMinimumCacheableFrontier = 256;

    // Pages a restore must leave behind. A restored checkpoint holds its Device pages for its whole
    // life, and the pool is shared with live requests, so a burst of restores that ignores this can
    // consume the working set -- after which a request fails to allocate with nothing to fall back
    // on. The default is an eighth of the pool, at least four pages: at 128 pages that is 16, more
    // than two 410-token prompts. NINFER_LMCACHE_RESTORE_RESERVE_PAGES overrides it, and 0 restores
    // the previous behaviour, which is what an A/B needs.
    [[nodiscard]] static std::uint32_t restore_reserve_pages(std::uint32_t capacity) {
        if (const char* value = std::getenv("NINFER_LMCACHE_RESTORE_RESERVE_PAGES")) {
            const long parsed = std::strtol(value, nullptr, 10);
            if (parsed >= 0) {
                return std::min(capacity, static_cast<std::uint32_t>(parsed));
            }
        }
        return std::min(capacity, std::max<std::uint32_t>(4, capacity / 8));
    }

    // Hands a freshly captured checkpoint to the external cache.
    //
    // Synchronous, and that is a cost: exporting costs a full copy of the prefix plus the state
    // image (77 MB at 640 tokens) and the transport adds about 1.5 s, on the path that just finished
    // capturing. Two guards keep it off the common case: nothing happens without a backend, and
    // nothing happens below two chunks -- a prefix the cache cannot even address is not worth a
    // 77 MB export.
    void publish_to_cache(Program& program, const Base& base, Handle handle,
                          OwnerToken owner = 0) {
        const bool probe = std::getenv("NINFER_PUBLISH_PROBE") != nullptr;
        if (checkpoint_cache_ == nullptr) {
            if (probe) { std::fprintf(stderr, "[publish] sink: no cache backend\n"); }
            return;
        }
        if (!program.valid_checkpoint(handle)) {
            if (probe) { std::fprintf(stderr, "[publish] sink: handle is stale\n"); }
            return;
        }
        const auto summary = program.checkpoint_metadata(handle);
        if (summary.frontier < kMinimumCacheableFrontier) {
            if (probe) {
                std::fprintf(stderr, "[publish] sink: frontier %u below the %u minimum\n",
                             summary.frontier,
                             static_cast<unsigned>(kMinimumCacheableFrontier));
            }
            return;
        }
        const auto tokens = base.prompt_tokens();
        const std::uint64_t loop_key = base.loop_key();
        if (tokens.empty()) {
            if (probe) { std::fprintf(stderr, "[publish] sink: no tokens\n"); }
            return;
        }
        // A request offers a checkpoint twice by design: the prompt-frontier capture and the
        // finish-time record. Those are often the same prefix (measured: frontier 1729 from both),
        // and exporting it a second time costs about 85 ms of the response path plus another whole
        // payload on the wire for a key the cache already holds. Publishers are monotone per owner
        // - a later frontier supersedes an earlier one - so an equal-or-shorter frontier is already
        // covered. "Covered" now means accepted: claim_frontier() below runs only when the payload
        // was queued or stored, so a refused publish leaves the owner free and the finish-time
        // offer becomes the retry that gets the prefix into the cache. Printed, because a silent
        // skip here would look exactly like the bug this call was added to fix.
        if (owner != 0) {
            const auto seen = published_frontiers_.find(owner);
            if (seen != published_frontiers_.end() && seen->second >= summary.frontier) {
                if (probe) {
                    std::fprintf(stderr,
                                 "[publish] sink: frontier %u already published for owner %llu\n",
                                 summary.frontier, static_cast<unsigned long long>(owner));
                    std::fflush(stderr);
                }
                return;
            }
        }
        // Streamed-QSA finish records (role Continuation) are detached after decoding and cover
        // MORE tokens than the prompt, while the store key is still the original prompt. If a
        // capture record was already published for this owner, overwriting it with the finish
        // record would make the same prompt's restore decline (frontier >= prompt) and lose a
        // usable capture. The finish record is only a retry when the capture publish never
        // happened; checkpoint_export.cpp supplies its streamed rows from the detach snapshot.
        // The old guard skipped every finish record after building the sidecar; this avoids the
        // misleading "has no row-bound stream state" line while keeping the capture record.
        if (program.kv_streamed_qsa() && summary.role == runtime::CheckpointRole::Continuation &&
            owner != 0 && published_frontiers_.find(owner) != published_frontiers_.end()) {
            if (probe) {
                std::fprintf(stderr,
                             "[publish] finish record retained the published capture (frontier "
                             "%u was already accepted)\n",
                             summary.frontier);
                std::fflush(stderr);
            }
            return;
        }

        // task-35: decide publishability BEFORE exporting anything. A byte record cannot serve a
        // zero-suffix restore: it has no final hidden activation. Publishing a record whose
        // committed length is the whole prompt overwrites a shorter, usable capture at the same
        // key and makes the next identical request decline it. The default slot-major path can
        // reach this after restoring a suffix and capturing the full prompt; skip it so a real
        // suffix record survives.
        //
        // The check used to run after export_checkpoint()/export_state(). export_state()
        // materialises a Host replica for a Device-only checkpoint (keep_source_replica=true) even
        // though the payload was then discarded, so every skipped finish record left its
        // Continuation state as Device+Host; the next admission's low-slot cleanup then dropped
        // that redundant Device replica (the "dropped 1 host-backed checkpoint device replica(s)"
        // line after task-20's 658/64 repeat). export_state() reports valid_tokens ==
        // record.frontier == summary.frontier, so the same test can be made here and avoids both
        // exports (and the 64 MB state copy) with no behavior change for accepted records.
        const std::uint32_t effective_valid = summary.frontier;
        if (!ninfer::core::lmcache::lmcache_publishable_prefix(effective_valid, tokens.size())) {
            std::fprintf(stderr,
                         "[lmcache] publish skipped: record covers %u of %zu token(s); a byte "
                         "record needs a suffix\n",
                         effective_valid, tokens.size());
            // task-70: a record covering the whole prompt (finish/continuation frontier >
            // prompt, or a prompt-frontier capture == prompt) cannot seed the byte cache; only a
            // mid-prompt capture with frontier < prompt is publishable. When no such capture
            // reaches this cache the prefix never gets stored and every request re-prefills the
            // whole prompt. That is the live C8 auto/performance scene: the recipe default sets
            // NINFER_PREFILL_KEEP_TAIL_CAPTURE=0 and prefill merge folds the near-tail capture
            // group (request_plan.cpp near-tail fold), leaving only finish records here. Say so
            // once (bounded) so the log names the cause instead of only the symptom.
            static std::atomic<std::uint32_t> skipped_hint_prints{0};
            if (skipped_hint_prints.fetch_add(1, std::memory_order_relaxed) < 3) {
                const char* const role =
                    summary.role == runtime::CheckpointRole::Continuation
                        ? "finish/continuation"
                        : "prompt-frontier/other";
                std::fprintf(stderr,
                             "[lmcache] note: skipped %s record frontier=%u >= prompt=%zu; if no "
                             "record with frontier < prompt reaches the cache, nothing is stored. "
                             "A publishable record is a mid-prompt capture; with prefill merge the "
                             "near-tail capture group is folded while "
                             "NINFER_PREFILL_KEEP_TAIL_CAPTURE=0 (C8 auto/performance recipe "
                             "default). Set NINFER_PREFILL_KEEP_TAIL_CAPTURE=1 (explicit env wins "
                             "over the recipe) to keep the near-tail capture\n",
                             role, effective_valid, tokens.size());
                std::fflush(stderr);
            }
            std::fflush(stderr);
            return;
        }

        // Where the capture's wall time goes. The boundary phase of a 163k request measured 1m24.5s
        // on this box (throughput line: `phases boundary 1m24.5s`), and that phase runs on the lane,
        // so every queued request behind it waits. Split it before optimising anything.
        const auto export_started = std::chrono::steady_clock::now();
        auto kv = program.export_checkpoint(handle);
        const auto export_done = std::chrono::steady_clock::now();
        if (probe) {
            std::fprintf(stderr, "[publish] timing: export_checkpoint %.3f s\n",
                         std::chrono::duration<double>(export_done - export_started).count());
            std::fflush(stderr);
        }
        if (!kv || kv->page_count == 0 || kv->page_bytes == 0) {
            if (probe) {
                std::fprintf(stderr, "[publish] sink: export_checkpoint produced nothing (%d)\n",
                             kv ? 1 : 0);
            }
            return;
        }
        const auto state_started = std::chrono::steady_clock::now();
        auto state = program.export_state(handle);
        if (probe) {
            std::fprintf(stderr, "[publish] timing: export_state %.3f s (%zu B)\n",
                         std::chrono::duration<double>(std::chrono::steady_clock::now() - state_started)
                             .count(),
                         state ? state->bytes.size() : 0U);
            std::fflush(stderr);
        }
        if (!state || state->bytes.empty()) {
            if (probe) { std::fprintf(stderr, "[publish] sink: export_state produced nothing\n"); }
            return;
        }
        // Diagnostics only: write the exact image that would go on the wire, so a compression ratio
        // can be measured on real bytes instead of a guess about their shape.
        if (const char* dump_dir = std::getenv("NINFER_STATE_DUMP")) {
            const std::string path = std::string(dump_dir) + "\\state-" +
                                     std::to_string(summary.frontier) + ".bin";
            if (FILE* file = std::fopen(path.c_str(), "wb")) {
                std::fwrite(state->bytes.data(), 1, state->bytes.size(), file);
                std::fclose(file);
                std::fprintf(stderr, "[publish] dumped state %zu B -> %s\n", state->bytes.size(),
                             path.c_str());
                std::fflush(stderr);
            } else {
                std::fprintf(stderr, "[publish] state dump failed: %s\n", path.c_str());
                std::fflush(stderr);
            }
        }
        if (probe) {
            std::fprintf(stderr, "[publish] sink: %u frontier, %zu page(s), %zu KV byte(s)\n",
                         summary.frontier, static_cast<std::size_t>(kv->page_count),
                         kv->kv_bytes.size());
            std::fflush(stderr);
        }
        // The frontier is claimed only when the payload is actually accepted (queued or stored).
        // Claiming it here, on export alone, marked a *refused* publish as published: the payload
        // was dropped, the finish-time offer then matched the claim and was skipped as "already
        // published", and the prefix never reached the cache. That is how a 2545 MiB checkpoint
        // disappeared while the log only showed `enqueue REFUSED`.
        const auto claim_frontier = [&] {
            if (owner == 0) { return; }
            auto& published = published_frontiers_[owner];
            published       = std::max(published, summary.frontier);
        };

        CachedCheckpoint out;
        out.frontier   = kv->frontier;
        out.page_bytes = kv->page_bytes;
        // L7-b: the committed length, not the page bound. A transport that carries it can put the
        // partial tail page back on the far side instead of truncating to whole chunks.
        out.valid_tokens = state->valid_tokens;
        out.kv_bytes   = std::move(kv->kv_bytes);
        // One element: the image travels whole (v6 1n).
        out.state_shards.emplace_back(reinterpret_cast<const char*>(state->bytes.data()),
                                      state->bytes.size());
        // Q54: PLE/QSA sidecars for the external cache. Empty on models without them; the LMCache
        // state object carries this blob in its registered sidecar region (or refuses the store
        // when it does not fit). The DiskKvTier path builds its own optional spans from the same
        // export fields. Env off leaves CachedCheckpoint.sidecar empty and the wire object unchanged.
        static const bool sidecars_enabled = [] {
            const char* value = std::getenv("NINFER_TIER_PLE");
            return value != nullptr && *value != '\0' && std::strcmp(value, "0") != 0;
        }();
        if (sidecars_enabled) {
            ninfer::core::lmcache::CheckpointSidecar sc;
            if (state->ple) {
                sc.ple_history = state->ple->history;
                sc.ple_tail[0] = state->ple->tail[0];
                sc.ple_tail[1] = state->ple->tail[1];
                sc.ple_started = state->ple->started;
                sc.ple_valid   = state->ple->valid;
            }
            sc.qsa_tail               = state->qsa_tail;
            sc.qsa_index              = kv->qsa_index;
            sc.qsa_index_pages        = kv->qsa_index_pages;
            sc.qsa_stream_kv          = kv->qsa_stream_kv;
            sc.qsa_stream_index       = kv->qsa_stream_index;
            sc.qsa_stream_blocks      = kv->qsa_stream_blocks;
            sc.qsa_stream_source_row  = kv->qsa_stream_source_row;
            // Loop adapter (T>=2): pass>=1 KV page runs, extra StateImage bytes + QSA tails, and
            // the all-pass streamed-QSA rows. Same information the tier's LoopState span carries.
            if (!kv->loop_kv_bytes.empty() && kv->loop_state) {
                const std::size_t passes = kv->loop_kv_bytes.size();
                sc.loop_passes     = static_cast<std::uint32_t>(passes);
                sc.loop_base_slots = static_cast<std::uint32_t>(kv->loop_state->base_slots);
                sc.loop_qsa_tail_one = kv->loop_state->qsa_tails.empty()
                                           ? 0U
                                           : static_cast<std::uint32_t>(
                                                 kv->loop_state->qsa_tails.front().size());
                for (const auto& run : kv->loop_kv_bytes) {
                    sc.loop_kv.insert(sc.loop_kv.end(), run.begin(), run.end());
                }
                for (const auto& image : kv->loop_state->passes) {
                    sc.loop_state_images.insert(sc.loop_state_images.end(), image.begin(),
                                                image.end());
                }
                for (const auto& tail : kv->loop_state->qsa_tails) {
                    sc.loop_qsa_tails.insert(sc.loop_qsa_tails.end(), tail.begin(), tail.end());
                }
                if (kv->qsa_stream_rows) {
                    sc.loop_qsa_passes =
                        static_cast<std::uint32_t>(kv->qsa_stream_rows->kv.size());
                    sc.loop_qsa_blocks = kv->qsa_stream_rows->blocks;
                    for (const auto& row : kv->qsa_stream_rows->kv) {
                        sc.loop_qsa_stream_kv.insert(sc.loop_qsa_stream_kv.end(), row.begin(),
                                                     row.end());
                    }
                    for (const auto& row : kv->qsa_stream_rows->index) {
                        sc.loop_qsa_stream_index.insert(sc.loop_qsa_stream_index.end(), row.begin(),
                                                       row.end());
                    }
                }
            }
            // A finish-time export of a streamed-QSA checkpoint has no row bound any more (the
            // request's KV address was released), so its stream blocks cannot be exported. Storing
            // that record would overwrite the capture record at the same key with a sidecar-less
            // state and every restore would be a miss. Skip it; the capture record stays.
            if (program.kv_streamed_qsa() && sc.qsa_stream_blocks == 0) {
                std::fprintf(stderr,
                             "[publish] skipped: streamed-QSA checkpoint frontier %u has no "
                             "row-bound stream state\n",
                             kv->frontier);
                std::fflush(stderr);
                return;
            }
            if (!sc.empty()) { out.sidecar = ninfer::core::lmcache::encode_sidecar(sc); }
            if (std::getenv("NINFER_KVT_DEBUG") != nullptr) {
                std::fprintf(stderr,
                             "[publish] sidecar: ple=%zu qsa_tail=%zu qsa_index=%zu/%u "
                             "stream_kv=%zu stream_index=%zu blocks=%u row=%u\n",
                             sc.ple_history.size(), sc.qsa_tail.size(), sc.qsa_index.size(),
                             sc.qsa_index_pages, sc.qsa_stream_kv.size(),
                             sc.qsa_stream_index.size(), sc.qsa_stream_blocks,
                             sc.qsa_stream_source_row);
                std::fflush(stderr);
            }
        }

        // Exporting above touches Program and has to stay on this thread. The transfer does not, and
        // it is the expensive part (~1.5 s for 640 tokens), so it goes to the worker. The queue is
        // bounded by item and by a hard ceiling on resident bytes, never by a read-ahead window: the
        // payload is already materialised, so refusing it would save no memory (see
        // publish_queue_bytes()).
        const std::size_t bytes = out.kv_bytes.size() + state->bytes.size();
        auto payload            = std::make_shared<CachedCheckpoint>(std::move(out));
        std::vector<TokenId> kept(tokens.begin(), tokens.end());
        auto backend = checkpoint_cache_;
        const auto enqueue_started = std::chrono::steady_clock::now();
        const bool queued = publish_worker_ != nullptr &&
                            publish_worker_->enqueue_item(
                                [captured_backend = backend, captured_tokens = kept,
                                 captured_loop_key = loop_key,
                                 captured_payload = payload]() {
                                    captured_backend->store(captured_tokens, *captured_payload,
                                                            captured_loop_key);
                                    return true;
                                },
                                bytes, /*due=*/1, /*now=*/0);
        if (probe) {
            std::fprintf(stderr,
                         "[publish] timing: enqueue %s %.3f s (%.0f MiB); queue %zu item(s), "
                         "%.0f MiB resident\n",
                         queued ? "accepted" : "REFUSED",
                         std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                                       enqueue_started)
                             .count(),
                         static_cast<double>(bytes) / (1024.0 * 1024.0),
                         publish_worker_ ? publish_worker_->pending() : 0U,
                         publish_worker_ ? static_cast<double>(publish_worker_->pending_bytes()) /
                                               (1024.0 * 1024.0)
                                         : 0.0);
            std::fflush(stderr);
        }
        if (queued) {
            claim_frontier();
            return;
        }
        // A large payload must never be stored on the caller's thread. This is the lane, and the
        // transport runs at ~5 MiB/s on this box: measured, a 2.5 GiB publish that fell back here
        // cost `phases boundary 1m24.5s` while every queued request starved behind it (the probes
        // died with queue-timeout). The payload is already materialised either way, so dropping it
        // costs one future cache miss - which is far cheaper than a minute of the only lane.
        // Small payloads still fall through: at a few MiB the synchronous store is milliseconds.
        constexpr std::size_t kSyncStoreLimitBytes = 64ULL << 20U;
        if (bytes > kSyncStoreLimitBytes) {
            if (std::getenv("NINFER_PUBLISH_PROBE") != nullptr) {
                std::fprintf(stderr,
                             "[publish] sink: queue refused %.0f MiB, DROPPED (a synchronous store "
                             "would hold the lane for minutes); frontier left unclaimed so the "
                             "finish-time publish remains a retry\n",
                             static_cast<double>(bytes) / (1024.0 * 1024.0));
                std::fflush(stderr);
            }
            return;
        }
        if (std::getenv("NINFER_PUBLISH_PROBE") != nullptr) {
            std::fprintf(stderr,
                         "[publish] sink: queue refused %zu B, storing synchronously on this thread\n",
                         bytes);
            std::fflush(stderr);
        }
        backend->store(kept, *payload, loop_key);
        claim_frontier();
    }

    void retain_source(Program& program, std::uint64_t request, const SourceChoice& choice) {
        std::vector<Handle> held;
        if (choice.source.checkpoint) { held.push_back(*choice.source.checkpoint); }
        for (const auto point : choice.source.private_points) {
            if (!contains(held, point)) { held.push_back(point); }
        }
        if (std::getenv("NINFER_KV_LIFECYCLE_PROBE") != nullptr) {
            static int printed = 0;
            if (printed < 16) {
                ++printed;
                std::fprintf(stderr, "[wait-probe] retain request=%llu held=%zu checkpoint=%d\n",
                             static_cast<unsigned long long>(request), held.size(),
                             choice.source.checkpoint ? 1 : 0);
                std::fflush(stderr);
            }
        }
        auto* waiting = find_waiting(request);
        if (!waiting) {
            if (held.empty()) { return; }
            waiting_.push_back({.request = request, .choice = choice, .held = std::move(held)});
            return;
        }
        auto old        = std::move(waiting->held);
        waiting->choice = choice;
        waiting->held   = std::move(held);
        for (const auto point : old) { release_unreferenced(program, point); }
    }

    [[nodiscard]] std::optional<SourceChoice> retained_source(std::uint64_t request) const {
        const auto* waiting = find_waiting(request);
        if (!waiting || !waiting->choice.source.checkpoint ||
            !contains(waiting->held, *waiting->choice.source.checkpoint)) {
            return std::nullopt;
        }
        return waiting->choice;
    }

    [[nodiscard]] bool has_source_record(std::uint64_t request) const {
        return find_waiting(request) != nullptr;
    }

    [[nodiscard]] bool can_transfer_private(OwnerToken owner, std::uint64_t request) const {
        const auto carried = points(owner);
        return std::all_of(carried.begin(), carried.end(),
                           [&](auto point) { return consumable(point, owner, request); });
    }

    [[nodiscard]] std::uint32_t source_revocations(std::uint64_t request) const {
        const auto* waiting = find_waiting(request);
        return waiting ? waiting->revocations : 0;
    }

    void binding_started(std::uint64_t request, std::span<const Handle> retired,
                         std::optional<Handle> consumed) {
        if (std::getenv("NINFER_KV_LIFECYCLE_PROBE") != nullptr) {
            static int printed = 0;
            if (printed < 16) {
                ++printed;
                std::size_t held = 0;
                if (const auto* waiting = find_waiting(request)) { held = waiting->held.size(); }
                std::fprintf(stderr,
                             "[wait-probe] binding_started request=%llu retired=%zu consumed=%d "
                             "held=%zu\n",
                             static_cast<unsigned long long>(request), retired.size(),
                             consumed ? 1 : 0, held);
                std::fflush(stderr);
            }
        }
        if (auto* waiting = find_waiting(request)) { waiting->binding = true; }
        for (const auto handle : retired) { forget(handle); }
        if (consumed) {
            for (auto& waiting : waiting_) {
                if (waiting.request != request && std::erase(waiting.held, *consumed)) {
                    ++waiting.revocations;
                }
            }
        }
    }

    void release_source(Program& program, std::uint64_t request) {
        const auto found = std::find_if(waiting_.begin(), waiting_.end(), [=](const auto& entry) {
            return entry.request == request;
        });
        if (std::getenv("NINFER_KV_LIFECYCLE_PROBE") != nullptr) {
            static int printed = 0;
            if (printed < 16) {
                ++printed;
                std::fprintf(stderr, "[wait-probe] release_source request=%llu found=%d held=%zu\n",
                             static_cast<unsigned long long>(request),
                             found == waiting_.end() ? 0 : 1,
                             found == waiting_.end() ? 0U : found->held.size());
                std::fflush(stderr);
            }
        }
        if (found == waiting_.end()) { return; }
        auto held = std::move(found->held);
        waiting_.erase(found);
        for (const auto handle : held) { release_unreferenced(program, handle); }
    }

    // Called exactly once after Native's irreversible bind commit. The choice preserves logical
    // ownership even when Native consumed its original checkpoint handle during that commit.
    [[nodiscard]] OwnerToken adopt(Program& program, const SourceChoice& choice, const Base& base,
                                   std::uint64_t publication_order, std::uint64_t now_ms,
                                   std::span<const Handle> carried = {},
                                   std::span<const Handle> retired = {}) {
        for (const auto handle : retired) { forget(handle); }
        if (!enabled_ || !base.summary().publish_continuation) {
            for (const auto handle : carried) { release_unreferenced(program, handle); }
            return 0;
        }
        OwnerToken token = 0;
        CacheRetentionPriority priority;
        std::uint32_t proven_frontier = 0;
        if (choice.resume_owner) {
            token = *choice.resume_owner;
            if (!find_owner(token)) { throw std::logic_error("resume lost continuation owner"); }
        } else {
            if (choice.source.reused_tokens) {
                const auto used_at = ++clock_;
                if (const auto key = base.prefix_shortlist_key(choice.source.reused_tokens)) {
                    remember_demand(*key, 0,
                                    CacheRetentionPriority{.reused = true, .last_demand = used_at});
                }
                if (auto* owner = find_owner(choice.owner)) {
                    priority        = {.reused = true, .last_demand = used_at};
                    proven_frontier = choice.source.reused_tokens;
                    // Consuming a branch replaces its proof. A shallower independent
                    // Fork has its own new evidence and leaves its donor's pair intact.
                    if (choice.take_over || proven_frontier >= owner->proven_frontier) {
                        owner->priority        = priority;
                        owner->proven_frontier = proven_frontier;
                    }
                    if (choice.take_over) { token = owner->token; }
                } else if (auto* shared = find_shared(choice.shared_entry)) {
                    shared->priority = {.reused = true, .last_demand = used_at};
                    // appendix HX (9b): being asked for is exactly what makes an entry not idle, so
                    // this refresh IS the hysteresis: an entry that is used cannot be swept, and a
                    // swept entry that gets fetched back is refreshed by this same line.
                    shared->last_touch_ms = now_ms;
                }
            }
            if (!token) {
                token = ++ordinal_;
                owners_.push_back({.token           = token,
                                   .priority        = priority,
                                   .proven_frontier = proven_frontier,
                                   .retained_at     = ++clock_,
                                   .last_touch_ms   = now_ms});
            }
        }
        auto* owner              = find_owner(token);
        owner->active            = true;
        owner->last_touch_ms     = now_ms;
        owner->publication_order = publication_order;
        replace_points(program, *owner, carried);
        prune(program);
        balance_reused(program);
        if (std::getenv("NINFER_KV_LIFECYCLE_PROBE") != nullptr) {
            static int printed = 0;
            if (printed < 16) {
                ++printed;
                std::fprintf(stderr,
                             "[own-probe] adopt token=%llu points=%zu carried=%zu take_over=%d "
                             "source_ckpt=%d\n",
                             static_cast<unsigned long long>(token), owner->points.size(),
                             carried.size(), choice.take_over ? 1 : 0,
                             choice.source.checkpoint ? 1 : 0);
                std::fflush(stderr);
            }
        }
        return token;
    }

    void publish(Program& program, OwnerToken token, Handle handle, std::uint64_t now_ms) {
        // A checkpoint record can be released outside the resource manager (the state-slot-major
        // low-slot / active-shrink cleanup drops unreferenced DeviceOnly records directly). Forget
        // such stale points before inspecting owner->points below; otherwise checkpoint_metadata()
        // throws "checkpoint handle is stale" from the capture publish path and the worker exits.
        prune(program);
        if (std::getenv("NINFER_PUBLISH_PROBE") != nullptr) {
            std::fprintf(stderr,
                         "[publish] finish: valid=%d enabled=%d token=%llu frontier=%u\n",
                         program.valid_checkpoint(handle) ? 1 : 0, enabled_ ? 1 : 0,
                         static_cast<unsigned long long>(token),
                         program.valid_checkpoint(handle)
                             ? program.checkpoint_metadata(handle).frontier
                             : 0U);
            std::fflush(stderr);
        }
        if (!program.valid_checkpoint(handle)) { return; }
        const auto summary = program.checkpoint_metadata(handle);
        if (!enabled_ || !token) {
            release_unreferenced(program, handle);
            return;
        }
        if (auto* publisher_owner = find_owner(token)) {
            publisher_owner->last_touch_ms = now_ms;
        }
        std::optional<Handle> newest_shared;
        if (summary.role == CheckpointRole::SharedPrefix) {
            if (std::none_of(shared_.begin(), shared_.end(),
                             [&](const auto& entry) { return entry.handle == handle; })) {
                shared_.push_back(
                    {.handle   = handle,
                     .ordinal  = ++ordinal_,
                     .priority = demand_priority(program.checkpoint_key(handle, summary.frontier)),
                     .retained_at = ++clock_,
                     .last_touch_ms = now_ms,
                     .publisher = token});
                index_.insert(program, handle, summary.frontier);
                newest_shared = handle;
            }
        } else {
            auto* owner = find_owner(token);
            if (!owner) {
                throw std::logic_error("checkpoint publication lost continuation owner");
            }
            const auto observed = demand_priority(program.checkpoint_key(handle, summary.frontier));
            if (summary.role == CheckpointRole::InputReplay && observed.reused &&
                (!owner->priority.reused || observed.last_demand > owner->priority.last_demand)) {
                owner->priority        = observed;
                owner->proven_frontier = summary.frontier;
            }
            if (std::none_of(owner->points.begin(), owner->points.end(),
                             [&](const auto& p) { return p.handle == handle; })) {
                std::optional<Handle> replace;
                std::size_t anchors = 0;
                std::optional<Handle> oldest_anchor;
                for (const auto& point : owner->points) {
                    if (point.role != summary.role) { continue; }
                    if (summary.role != CheckpointRole::LongAnchor) {
                        replace = point.handle;
                        break;
                    }
                    ++anchors;
                    if (!oldest_anchor) { oldest_anchor = point.handle; }
                    if (program.checkpoint_metadata(point.handle).frontier == summary.frontier) {
                        replace = point.handle;
                    }
                }
                if (!replace && anchors >= 4) { replace = oldest_anchor; }
                if (replace && !remove_point(program, *owner, *replace)) {
                    // Optional replacement never turns a legitimate request into a failure.
                    release_unreferenced(program, handle);
                    return;
                }
                owner->points.push_back({handle, summary.role});
                index_.insert(program, handle, summary.frontier);
            }
        }
        balance_reused(program);
        enforce_retained_quota(program, newest_shared, "publish");
    }

    void finish(Program& program, OwnerToken token, const Base& base,
                std::uint64_t publication_order) {
        published_frontiers_.erase(token);
        auto* owner = find_owner(token);
        if (!owner) { return; }
        owner->active            = false;
        owner->publication_order = publication_order;
        const auto& advice       = base.context_cache();
        if (advice.update_session_index && advice.session_key) {
            const auto newer = std::any_of(owners_.begin(), owners_.end(), [&](const auto& other) {
                return other.token != token && other.session == advice.session_key &&
                       other.publication_order > publication_order;
            });
            if (!newer) {
                for (auto& other : owners_) {
                    if (other.session == advice.session_key) { other.session.reset(); }
                }
                owner->session = advice.session_key;
            }
        }
        prune(program);
        balance_reused(program);
        enforce_retained_quota(program, std::nullopt, "finish");
    }

    void abandon(Program& program, OwnerToken token) {
        published_frontiers_.erase(token);
        auto* owner = find_owner(token);
        if (!owner) { return; }
        const auto old = points(token);
        if (std::getenv("NINFER_KV_LIFECYCLE_PROBE") != nullptr) {
            static int printed = 0;
            if (printed < 16) {
                ++printed;
                std::fprintf(stderr, "[own-probe] abandon token=%llu points=%zu\n",
                             static_cast<unsigned long long>(token), old.size());
                std::fflush(stderr);
            }
        }
        std::erase_if(owners_, [&](const auto& entry) { return entry.token == token; });
        for (const auto handle : old) { release_unreferenced(program, handle); }
    }

    [[nodiscard]] std::vector<Handle> points(OwnerToken token) const {
        std::vector<Handle> out;
        if (const auto* owner = find_owner(token)) {
            for (const auto& point : owner->points) { out.push_back(point.handle); }
        }
        return out;
    }

    [[nodiscard]] CacheRetentionPriority retention(OwnerToken token) const {
        const auto* owner = find_owner(token);
        return owner ? owner->priority : CacheRetentionPriority{};
    }

    // appendix HX (plan item 9b): the retained entries nobody has asked for within `threshold_ms`.
    // Only `shared_` is considered, by decision: those are the SharedPrefix retentions a later
    // request can actually reuse (appendix HU.1), so demoting one keeps a capability while freeing
    // the device. Private continuations and paused snapshots are deliberately out of scope.
    [[nodiscard]] std::vector<Handle> idle_shared(std::uint64_t now_ms,
                                                  std::uint64_t threshold_ms) const {
        std::vector<Handle> out;
        if (threshold_ms == 0) { return out; }
        for (const auto& shared : shared_) {
            if (now_ms >= shared.last_touch_ms &&
                now_ms - shared.last_touch_ms >= threshold_ms) {
                out.push_back(shared.handle);
            }
        }
        return out;
    }

    // What a demotion has to cover: whatever the MODEL reports as evictable for those checkpoints.
    // Asking the model instead of inventing a number keeps this consistent with every other reclaim.
    //
    // appendix IA: ONE KV class per request, and never `state_slots`. `quote_demotion` routes on
    // `state_slots ? State : main ? MainKV : BackendKV`, so a non-zero `state_slots` sends the quote
    // down the State path and no KV page is ever considered; and `DemotionBatch` (reclaim.cpp:836-847)
    // rejects any batch carrying `state_slots` or `host_bytes` outright. Main KV is asked for first
    // because it is the footprint that matters; the backend draft KV is the fallback.
    [[nodiscard]] ContextResourceUsage idle_shortage(Program& program,
                                                     std::span<const Handle> handles) const {
        ContextResourceUsage main;
        ContextResourceUsage backend;
        for (const auto handle : handles) {
            if (!program.valid_checkpoint(handle)) { continue; }
            const auto summary = program.checkpoint_summary(handle);
            main.main_kv_pages += summary.evictable_resources.main_kv_pages;
            backend.backend_kv_pages += summary.evictable_resources.backend_kv_pages;
        }
        return main.main_kv_pages != 0 ? main : backend;
    }

    enum class IdleDemotion : std::uint8_t { Nothing, Started, Blocked, Deferred };

    // appendix HX (plan item 9b): demote the evictable device replicas of specific idle retentions.
    // The demotion itself is the existing mechanism, unchanged - plan_reclaim -> begin_kv_batch ->
    // start_demote; only the SELECTION is new, which is the whole point of the item. `Execution`
    // rights with no admission are what make it legal with no request driving it: `may_revoke` then
    // refuses only when an in-flight *binding* holds one of the handles, i.e. "do not disturb a
    // transfer already in progress". Nothing here releases a checkpoint: a demotion keeps the bytes
    // in the Host arena (`ContextDemotion::host_bytes`), so the prefix is still reusable by fetching
    // - measured in appendix HW (h2d 49 pages, `cache 46,283 (100.0%)`, TTFT 119 ms vs 19.9 s).
    [[nodiscard]] IdleDemotion demote_idle(Program& program, std::span<const Handle> idle) {
        if (!enabled_ || idle.empty() || program.has_context_transaction()) {
            return IdleDemotion::Nothing;
        }
        prune(program);
        std::vector<Handle> allowed;
        for (const auto handle : idle) {
            if (!references(handle) || !program.valid_checkpoint(handle)) { continue; }
            if (!contains(allowed, handle)) { allowed.push_back(handle); }
            // appendix IC: the points the SAME owner published alongside this one. Without them the
            // model rejects every page group that they co-cover (reclaim.cpp:247-250), which cost all
            // but one page of the prefix in appendix IB.
            if (const auto* shared = find_shared_by_handle(handle)) {
                if (const auto* owner = find_owner(shared->publisher)) {
                    for (const auto& point : owner->points) {
                        if (references(point.handle) && program.valid_checkpoint(point.handle) &&
                            !contains(allowed, point.handle)) {
                            allowed.push_back(point.handle);
                        }
                    }
                }
            }
        }
        if (allowed.empty()) { return IdleDemotion::Nothing; }
        const auto shortage = idle_shortage(program, allowed);
        if (shortage.state_slots == 0 && shortage.main_kv_pages == 0 &&
            shortage.backend_kv_pages == 0) {
            return IdleDemotion::Nothing;  // nothing evictable is not a refusal
        }
        // appendix IE (criterion 5): stand down while the arena is under capacity pressure.
        // Pressure is read off the arena itself, never off a scheduler ledger: `paused_` only
        // records a PAUSE, and the tight-arena arm of appendix ID (occupancy pinned at
        // capacity, pages being recycled) never paused anyone, so the sweep still fired there.
        // The magnitude compared against the free space is the IDLE set's own footprint, never
        // the co-holder-augmented demand: one capture publishes InputReplay AND SharedPrefix over
        // the SAME history (HS: roles=2), and `checkpoint_summary` counts the pages of a single
        // checkpoint's own address space (checkpoints.cpp:262-280), so the augmented sum reports
        // those pages twice. Not academic: with it every sweep in the roomy arm deferred
        // (measured 1448 against a real footprint of 724, with exactly 1448 device pages free).
        // The test then needs no magic number: compare the free space of the class the model
        // actually quoted (appendix IA) with the footprint this demotion would free. If the
        // device pool cannot already spare what the demotion would give back, the retained
        // prefix is load-bearing for the capacity path - which would pick exactly this prefix -
        // so the capacity path keeps the decision and the sweep defers. Measured: free 226 < 724
        // in the tight arm (defer), free 1448 >= 724 in the roomy one (act).
        const auto footprint = idle_shortage(program, idle);
        const auto& measure  = footprint.main_kv_pages != 0 ? footprint : shortage;
        const bool by_main   = measure.main_kv_pages != 0;
        const std::uint32_t needed = by_main ? measure.main_kv_pages : measure.backend_kv_pages;
        const auto usage = program.physical_usage();
        const std::uint32_t held =
            by_main ? usage.occupied.main_kv_pages : usage.occupied.backend_kv_pages;
        const std::uint32_t total =
            by_main ? usage.capacity.main_kv_pages : usage.capacity.backend_kv_pages;
        if (held >= total || total - held < needed) { return IdleDemotion::Deferred; }
        auto cursor = reclaim_order(program);
        std::erase_if(cursor.victims, [&](const auto& victim) {
            return !contains(allowed, victim.handle);
        });
        cursor.rights = ReclaimRights{.purpose = ReclaimPurpose::Execution};
        return reclaim(program, shortage, {}, cursor) == ReclaimProgress::Blocked
                   ? IdleDemotion::Blocked
                   : IdleDemotion::Started;
    }

    bool recycle_input(Program& program, OwnerToken token) {
        auto* owner = find_owner(token);
        if (!owner) { return false; }
        const auto point =
            std::find_if(owner->points.begin(), owner->points.end(),
                         [](const auto& p) { return p.role == CheckpointRole::InputReplay; });
        if (point == owner->points.end()) { return false; }
        const auto handle = point->handle;
        if (program.valid_checkpoint(handle) && program.checkpoint_metadata(handle).leased) {
            return false;
        }
        return remove_point(program, *owner, handle);
    }

    // The caller supplies each request's strictly advancing, non-overlapping committed
    // prefill ranges. Replay and preparation never call this; one candidate is crossed at
    // most once by a request, including when other requests commit between its chunks.
    void observe_committed(const Base& base, std::uint64_t request_id, std::uint32_t begin,
                           std::uint32_t end) {
        if (!enabled_ || begin >= end) { return; }
        for (const auto frontier : base.capture_frontiers()) {
            if (frontier <= begin || frontier > end) { continue; }
            const auto key = base.prefix_shortlist_key(frontier);
            if (!key) { continue; }
            remember_demand(*key, request_id);
        }
    }

    [[nodiscard]] Admission capture_admission(Program&, OwnerToken owner, const Base& base,
                                              std::uint32_t frontier,
                                              bool inherit_private = true) const {
        const auto demand = demand_priority(base.prefix_shortlist_key(frontier));
        // A recurrent continuation's heat can rank its owner, but a new optional point
        // has not itself demonstrated repeat demand. Its added coverage remains bounded.
        auto priority = demand;
        if (!demand.reused && inherit_private) { priority = retention(owner); }
        return {.priority = priority, .demand = demand, .base = &base, .frontier = frontier};
    }

    [[nodiscard]] ReclaimCursor begin_reclaim(Program& program,
                                              std::optional<Admission> admission = std::nullopt,
                                              ReclaimRights rights               = {},
                                              bool relax_retention               = false) {
        prune(program);
        balance_reused(program);
        auto cursor      = reclaim_order(program, relax_retention);
        cursor.relaxed   = relax_retention;
        cursor.admission = admission;
        cursor.rights    = admission ? ReclaimRights{ReclaimPurpose::OptionalWrite} : rights;
        if (admission && !admission->demand.reused) {
            cursor.gain_limit = recovery_gain(program, *admission, surviving(program, {}));
        }
        return cursor;
    }

    [[nodiscard]] std::optional<std::vector<Handle>>
    host_victims(Program& program, std::size_t bytes, std::optional<Handle> incoming,
                 std::span<const Handle> later_snapshots = {},
                 std::span<const Handle> excluded        = {},
                 std::optional<Admission> admission      = std::nullopt,
                 const ReclaimCursor* decision = nullptr, ReclaimRights rights = {}) {
        prune(program);
        Evaluation evaluation;
        if (decision) {
            return host_victims_in_order(program, bytes, incoming, later_snapshots, excluded,
                                         decision->admission, *decision, evaluation);
        }
        auto cursor   = reclaim_order(program);
        cursor.rights = admission ? ReclaimRights{ReclaimPurpose::OptionalWrite} : rights;
        return host_victims_in_order(program, bytes, incoming, later_snapshots, excluded, admission,
                                     cursor, evaluation);
    }

    void commit_host_victims(Program& program, std::span<const Handle> handles,
                             ReclaimCursor& cursor) {
        commit_release(program, handles, cursor);
    }

    bool erase(Program& program, Handle handle, ReclaimRights rights = {}) {
        if (!references(handle)) { return false; }
        if (!may_revoke({&handle, 1}, rights)) { return false; }
        if (program.valid_checkpoint(handle) && !program.release_checkpoint(handle)) {
            return false;
        }
        forget(handle, "erase");
        prune(program);
        return true;
    }

    [[nodiscard]] ReclaimProgress reclaim(Program& program, ContextResourceUsage shortage,
                                          std::span<const Handle> excluded = {}) {
        if (program.has_context_transaction()) { return ReclaimProgress::Transferring; }
        auto cursor      = begin_reclaim(program);
        const auto first = reclaim(program, shortage, excluded, cursor);
        if (first != ReclaimProgress::Blocked || !prefix_retention_) { return first; }
        // A pool that cannot answer from its ordinary victims must not fail the request just to
        // honour a retention preference. The optional retained prefixes become candidates again
        // (a pinned one never does; it is still withheld by `reclaim_order`).
        auto relaxed = begin_reclaim(program, std::nullopt, {}, /*relax_retention=*/true);
        return reclaim(program, shortage, excluded, relaxed);
    }

    [[nodiscard]] ReclaimProgress reclaim(Program& program, ContextResourceUsage shortage,
                                          std::span<const Handle> excluded, ReclaimCursor& cursor) {
        if (program.has_context_transaction()) { return ReclaimProgress::Transferring; }
        // Diagnostics for the "a retained prefix and a long request do not both fit" case: how many
        // victims the order produced and whether they are still valid handles. Read-only.
        if (std::getenv("NINFER_KV_LIFECYCLE_PROBE") != nullptr) {
            static int printed = 0;
            if (printed < 12) {
                ++printed;
                std::size_t stale = 0;
                std::string frontiers;
                for (const auto& victim : cursor.victims) {
                    if (!program.valid_checkpoint(victim.handle)) {
                        ++stale;
                        continue;
                    }
                    frontiers += std::to_string(program.checkpoint_metadata(victim.handle).frontier);
                    frontiers += ' ';
                }
                std::fprintf(stderr,
                             "[rc-probe] reclaim main=%u state=%u victims=%zu stale=%zu relaxed=%d "
                             "frontiers=[%s]\n",
                             shortage.main_kv_pages, shortage.state_slots, cursor.victims.size(),
                             stale, cursor.relaxed ? 1 : 0, frontiers.c_str());
                std::fflush(stderr);
            }
        }
        // Everything this pool could give back is retained: the caller is about to fail a request
        // that a relaxed pass could still satisfy. Offer the optional retained prefixes now; a
        // pinned one stays withheld by `reclaim_order`. One retry per cursor, so a pool that is all
        // pinned still reports Blocked instead of looping.
        if (std::getenv("NINFER_KV_LIFECYCLE_PROBE") != nullptr) {
            static int printed = 0;
            if (printed < 4) {
                ++printed;
                program.debug_checkpoint_table("reclaim");
            }
        }
        if (prefix_retention_ && !cursor.relaxed && cursor.victims.empty()) {
            auto relaxed = begin_reclaim(program, cursor.admission, cursor.rights,
                                         /*relax_retention=*/true);
            return reclaim(program, shortage, excluded, relaxed);
        }
        prune(program);
        if (shortage.host_bytes && program.release_redundant_host(excluded)) {
            return ReclaimProgress::Changed;
        }
        std::vector<Handle> allowed;
        for (const auto& victim : cursor.victims) {
            // A candidate must still be one this manager holds: dropping the catalog check let a group
            // partner through that the commit-time re-validation then rejected with "quoted cache
            // release changed before commit" (HTTP 500 - worse than the 400 it replaced). The partner
            // case needs the owner bookkeeping fixed first, not this filter loosened.
            if (references(victim.handle) && program.valid_checkpoint(victim.handle) &&
                !contains(excluded, victim.handle)) {
                allowed.push_back(victim.handle);
            }
        }
        auto plans = program.plan_reclaim(allowed, excluded, shortage);
        Evaluation evaluation{.native = &plans};
        using Demotion = typename decltype(plans.demotions)::value_type;
        using Release  = typename decltype(plans.releases)::value_type;

        struct Action {
            std::optional<Demotion> demotion;
            std::optional<Release> release;
            std::vector<Handle> host_victims;
            std::optional<Admission> preservation;
            ActionRank rank;
        };

        const auto usage     = program.physical_usage();
        const auto free_host = usage.capacity.host_bytes - usage.occupied.host_bytes;
        const bool needs_host_cleanup =
            std::any_of(plans.demotions.begin(), plans.demotions.end(),
                        [&](const auto& plan) { return plan.host_bytes > free_host; });
        const bool existing_host_destination =
            std::any_of(plans.demotions.begin(), plans.demotions.end(),
                        [](const auto& plan) { return plan.host_bytes == 0; });
        // Redundant-replica cleanup is a distinct capacity change. Quotes below are read
        // only and never observe side effects from evaluating another candidate.
        if (needs_host_cleanup && !existing_host_destination &&
            program.release_redundant_host(excluded)) {
            return ReclaimProgress::Changed;
        }

        std::vector<Action> actions;
        actions.reserve(plans.demotions.size() + plans.releases.size());
        for (auto& plan : plans.demotions) {
            const auto units = useful(plan.released, shortage);
            if (!units) { continue; }
            auto facts = action_facts(program, plan.sources, cursor, evaluation);
            if (!admits(program, plan.sources, facts, cursor.admission, cursor, evaluation, true)) {
                continue;
            }
            auto protected_sources = std::vector<Handle>(excluded.begin(), excluded.end());
            protected_sources.insert(protected_sources.end(), plan.sources.begin(),
                                     plan.sources.end());
            auto preservation =
                preservation_admission(program, plan.sources, cursor, facts.priority);
            auto victims =
                host_victims_in_order(program, plan.host_bytes, preservation.checkpoint, {},
                                      protected_sources, preservation, cursor, evaluation);
            if (!victims) { continue; }
            auto rank       = rank_action(program, plan.sources, facts, units, evaluation, true);
            auto host_facts = action_facts(program, *victims, cursor, evaluation);
            const auto host_rank = rank_action(program, *victims, host_facts, units, evaluation);
            rank.loss            = host_rank.loss;
            rank.waiting         = host_rank.waiting;
            rank.order           = std::max(rank.order, host_rank.order);
            if (host_rank.priority.reused &&
                (!rank.priority.reused ||
                 host_rank.priority.last_demand > rank.priority.last_demand)) {
                rank.priority = host_rank.priority;
            }
            actions.push_back({.demotion     = std::move(plan),
                               .host_victims = std::move(*victims),
                               .preservation = std::move(preservation),
                               .rank         = rank});
        }
        for (auto& plan : plans.releases) {
            const auto units = useful(plan.released, shortage);
            if (!units) { continue; }
            auto facts = action_facts(program, plan.sources, cursor, evaluation);
            if (!admits(program, plan.sources, facts, cursor.admission, cursor, evaluation)) {
                continue;
            }
            auto rank = rank_action(program, plan.sources, facts, units, evaluation);
            actions.push_back({.release = std::move(plan), .rank = rank});
        }
        std::stable_sort(actions.begin(), actions.end(),
                         [](const auto& a, const auto& b) { return less_rank(a.rank, b.rank); });
        for (std::size_t index = 0; index < actions.size(); ++index) {
            const auto& action = actions[index];
            if (action.demotion) {
                if (!shortage.state_slots && action.host_victims.empty()) {
                    // Preserve the ranked action order. Independent KV groups can share
                    // one transfer transaction while every holder keeps its own rights.
                    auto builder           = plans.begin_kv_batch(shortage);
                    std::size_t components = 0;
                    std::uint64_t released = 0;
                    const auto needed =
                        shortage.main_kv_pages ? shortage.main_kv_pages : shortage.backend_kv_pages;
                    for (std::size_t next = index; next < actions.size() && released < needed;
                         ++next) {
                        const auto& candidate = actions[next];
                        if (!candidate.demotion) {
                            // These are alternative ways to reclaim physical resources.
                            // A delete covered by earlier migrations adds no pages to this
                            // deficit; keep it in actions for failure fallback, not the batch.
                            if (builder.covers(*candidate.release)) { continue; }
                            break;
                        }
                        if (!candidate.host_victims.empty()) { break; }
                        if (!builder.append(*candidate.demotion)) { break; }
                        ++components;
                        released += useful(candidate.demotion->released, shortage);
                    }
                    if (components > 1) {
                        if (const auto batch = builder.finish()) {
                            auto facts = action_facts(program, batch->sources, cursor, evaluation);
                            if (admits(program, batch->sources, facts, cursor.admission, cursor,
                                       evaluation, true) &&
                                program.start_demote(*batch)) {
                                return program.has_context_transaction()
                                           ? ReclaimProgress::Transferring
                                           : ReclaimProgress::Changed;
                            }
                        }
                        // A combined reservation may fail without changing any replica.
                        // The original first action remains the next legal choice.
                    }
                }
                const auto& plan       = *action.demotion;
                auto protected_sources = std::vector<Handle>(excluded.begin(), excluded.end());
                protected_sources.insert(protected_sources.end(), plan.sources.begin(),
                                         plan.sources.end());
                const auto current = host_victims_in_order(
                    program, plan.host_bytes, action.preservation->checkpoint, {},
                    protected_sources, action.preservation, cursor, evaluation);
                if (!current || *current != action.host_victims) { continue; }
                commit_release(program, action.host_victims, cursor, action.rank.loss);
                if (program.start_demote(plan)) {
                    return program.has_context_transaction() ? ReclaimProgress::Transferring
                                                             : ReclaimProgress::Changed;
                }
                if (!action.host_victims.empty()) { return ReclaimProgress::Changed; }
                continue;
            }
            // Native quoted every holder required for this actual physical release.
            commit_release(program, action.release->sources, cursor, action.rank.loss);
            return ReclaimProgress::Changed;
        }
        // A strict order can hold victims that yield nothing: measured on 2x163k, one checkpoint of a
        // restored prefix was offered while the other (the optional retained one) was withheld, so
        // the release quote could only cover the page above the other's frontier - victims=1,
        // releases=0, "nothing can be reclaimed" with 2558 pages sitting in that prefix. The
        // relaxation used to be gated on an EMPTY victim list, which one such victim could satisfy,
        // keeping the optional set out of reach for good. Offer it whenever the strict order produced
        // no action at all; `relaxed` on the fresh cursor stops this from looping.
        if (prefix_retention_ && !cursor.relaxed) {
            auto relaxed = begin_reclaim(program, cursor.admission, cursor.rights,
                                         /*relax_retention=*/true);
            const auto progress = reclaim(program, shortage, excluded, relaxed);
            if (progress != ReclaimProgress::Blocked) { return progress; }
        }
        // Lifecycle fallback (docs/design-kv-address-lifecycle.md): the quote machinery can only reach
        // pages it can price, and a checkpoint whose pages are shared with another one never prices
        // well - measured on a restored 163k prefix, two slots of 2558 pages each produced a quote of
        // one page and "nothing can be reclaimed". So release the group for real: drop the slots, let
        // the addresses retire, reclaim, and MEASURE what came back. `release_checkpoint` is the only
        // authority that can refuse (a pinned checkpoint), and it does so on its own.
        {
            const auto pinned = retained_prefixes(program).pinned;
            std::vector<Handle> group;
            const auto add = [&](Handle handle) {
                if (!program.valid_checkpoint(handle) || contains(excluded, handle) ||
                    contains(pinned, handle) || contains(group, handle)) {
                    return;
                }
                group.push_back(handle);
            };
            for (const auto& victim : cursor.victims) {
                add(victim.handle);
                for (const auto sibling : program.checkpoints_sharing_pages(victim.handle)) {
                    add(sibling);
                }
            }
            if (!group.empty()) {
                const auto freed = program.retire_checkpoint_group(group);
                prune(program);
                if (freed != 0) { return ReclaimProgress::Changed; }
            }
        }
        return ReclaimProgress::Blocked;
    }

    void release_all(Program& program) noexcept {
        const auto handles = victims();
        index_.clear();
        owners_.clear();
        shared_.clear();
        waiting_.clear();
        demand_.clear();
        for (const auto handle : handles) {
            if (program.valid_checkpoint(handle)) { (void)program.release_checkpoint(handle); }
        }
    }

    // R4b: a StateImage lane change that crosses a QSA compact-index bucket changes the physical
    // index-row geometry. Retained prefix checkpoints from the old geometry must not be reused;
    // release the cache entries while keeping active owner tokens and any handle still held by a
    // waiting (not yet bound) request. Active owners lose their retained points and will publish
    // fresh ones under the new geometry; finished owners and shared entries are removed.
    void release_retained_cache_for_geometry(Program& program) noexcept {
        const auto held_by_waiting = [&](Handle handle) {
            for (const auto& waiting : waiting_) {
                if (contains(std::span<const Handle>(waiting.held), handle)) return true;
            }
            return false;
        };
        std::vector<Handle> handles;
        const auto add = [&](Handle handle) {
            if (held_by_waiting(handle)) return;
            if (std::find(handles.begin(), handles.end(), handle) == handles.end()) {
                handles.push_back(handle);
            }
        };
        for (const auto& owner : owners_) {
            for (const auto& point : owner.points) add(point.handle);
        }
        for (const auto& shared : shared_) add(shared.handle);
        for (const auto handle : handles) {
            index_.erase(handle);
            if (program.valid_checkpoint(handle)) { (void)program.release_checkpoint(handle); }
        }
        std::erase_if(owners_, [](const Owner& owner) { return !owner.active; });
        for (auto& owner : owners_) owner.points.clear();
        std::erase_if(shared_, [&](const Shared& shared) {
            return !held_by_waiting(shared.handle);
        });
    }

    // task-62: idle state-tail cleanup needs to know whether retained context checkpoint handles
    // exist (owners/shared prefixes or waiting leases). release_all() drops exactly these
    // handles; the caller holds the full idle contract and has already tried dropping host-backed
    // Device replicas first so Host replicas remain reusable when that is enough.
    [[nodiscard]] bool has_retained_checkpoints() const noexcept {
        return !owners_.empty() || !shared_.empty() || !waiting_.empty();
    }
    // Forget references whose checkpoint record was released directly by Program/StateStore
    // cleanup (low-slot / active-shrink drops). Keeps owner->points free of stale handles.
    void prune_invalid(Program& program) { prune(program); }

private:
    struct WaitingSource {
        std::uint64_t request;
        SourceChoice choice;
        std::vector<Handle> held;
        std::uint32_t revocations = 0;
        bool binding              = false;
    };

    WaitingSource* find_waiting(std::uint64_t request) {
        const auto found = std::find_if(waiting_.begin(), waiting_.end(),
                                        [=](const auto& item) { return item.request == request; });
        return found == waiting_.end() ? nullptr : &*found;
    }

    const WaitingSource* find_waiting(std::uint64_t request) const {
        const auto found = std::find_if(waiting_.begin(), waiting_.end(),
                                        [=](const auto& item) { return item.request == request; });
        return found == waiting_.end() ? nullptr : &*found;
    }

    bool consumable(Handle handle, OwnerToken owner, std::uint64_t request,
                    std::optional<ReclaimRights> revocation = std::nullopt) const {
        std::size_t allowed = 0;
        if (const auto* entry = find_owner(owner)) {
            allowed = std::count_if(entry->points.begin(), entry->points.end(),
                                    [&](const auto& point) { return point.handle == handle; });
        }
        if (catalog_reference_count(handle) != allowed) { return false; }
        for (const auto& waiting : waiting_) {
            if (!contains(waiting.held, handle)) { continue; }
            if (waiting.binding) { return false; }
            if (waiting.request != request &&
                (!revocation || revocation->purpose == ReclaimPurpose::OptionalWrite ||
                 (revocation->purpose == ReclaimPurpose::FreshAdmission &&
                  waiting.request <= revocation->request))) {
                return false;
            }
            ++allowed;
        }
        return allowed != 0;
    }

    [[nodiscard]] std::uint64_t waiting_ticket(std::span<const Handle> handles) const {
        std::uint64_t oldest = 0;
        for (const auto& waiting : waiting_) {
            if (std::any_of(handles.begin(), handles.end(),
                            [&](auto handle) { return contains(waiting.held, handle); })) {
                oldest = oldest ? std::min(oldest, waiting.request) : waiting.request;
            }
        }
        return oldest;
    }

    bool may_revoke(std::span<const Handle> handles, ReclaimRights rights) const {
        for (const auto& waiting : waiting_) {
            if (!std::any_of(handles.begin(), handles.end(),
                             [&](auto handle) { return contains(waiting.held, handle); })) {
                continue;
            }
            if (waiting.binding || rights.purpose == ReclaimPurpose::OptionalWrite ||
                (rights.purpose == ReclaimPurpose::FreshAdmission &&
                 waiting.request <= rights.request)) {
                return false;
            }
        }
        return true;
    }

    struct Demand {
        DemandKey key;
        std::uint64_t request_id;
        CacheRetentionPriority priority;
        std::uint64_t observed_at;
    };

    void remember_demand(const DemandKey& key, std::uint64_t request_id,
                         std::optional<CacheRetentionPriority> adopted = std::nullopt) {
        auto found = std::find_if(demand_.begin(), demand_.end(),
                                  [&](const auto& entry) { return entry.key == key; });
        if (found != demand_.end()) {
            if (!adopted && found->request_id == request_id) { return; }
            found->request_id = request_id;
            found->priority =
                adopted.value_or(CacheRetentionPriority{.reused = true, .last_demand = clock_ + 1});
            if (!adopted) { ++clock_; }
            found->observed_at = clock_;
            return;
        }
        if (demand_.size() == kDemandCapacity) {
            const auto oldest =
                std::min_element(demand_.begin(), demand_.end(), [](const auto& a, const auto& b) {
                    return a.observed_at < b.observed_at;
                });
            demand_.erase(oldest);
        }
        demand_.push_back({key, request_id, adopted.value_or(CacheRetentionPriority{}), ++clock_});
    }

    [[nodiscard]] CacheRetentionPriority demand_priority(std::optional<DemandKey> key) const {
        if (!key) { return {}; }
        const auto found = std::find_if(demand_.begin(), demand_.end(),
                                        [&](const auto& entry) { return entry.key == *key; });
        return found == demand_.end() ? CacheRetentionPriority{} : found->priority;
    }

    struct Point {
        Handle handle;
        CheckpointRole role;
    };

    struct Owner {
        OwnerToken token;
        CacheRetentionPriority priority;
        std::uint32_t proven_frontier   = 0;
        std::uint64_t retained_at       = 0;
        // task-95: engine monotonic ms of the last adopt/publish; used as the LRU key for
        // finished owners' private points (same clock unit as Shared::last_touch_ms).
        std::uint64_t last_touch_ms     = 0;
        std::uint64_t publication_order = 0;
        bool active                     = false;
        std::optional<SessionKey> session;
        std::vector<Point> points;
    };

    struct Shared {
        Handle handle;
        std::uint64_t ordinal;
        CacheRetentionPriority priority;
        std::uint64_t retained_at;
        // appendix HX (plan item 9b): when this retained entry was last touched, on the ENGINE's
        // monotonic millisecond clock. The policy layer has no clock of its own - `last_demand` is
        // a logical tick (appendix HN.1) and cannot express "idle for N milliseconds" - so the
        // value is supplied by the caller, which also keeps this unit testable without a clock.
        std::uint64_t last_touch_ms = 0;
        // appendix IC: the owner that published this entry. One capture publishes several points
        // (InputReplay + SharedPrefix) over one history, and the model only permits a page group
        // when EVERY checkpoint covering it is allowed - so the co-holders must be allowed too.
        OwnerToken publisher = 0;
    };

    static bool contains(std::span<const Handle> handles, Handle handle) {
        return std::find(handles.begin(), handles.end(), handle) != handles.end();
    }

    Owner* find_owner(OwnerToken token) {
        const auto it = std::find_if(owners_.begin(), owners_.end(),
                                     [&](const auto& owner) { return owner.token == token; });
        return it == owners_.end() ? nullptr : &*it;
    }

    const Owner* find_owner(OwnerToken token) const {
        const auto it = std::find_if(owners_.begin(), owners_.end(),
                                     [&](const auto& owner) { return owner.token == token; });
        return it == owners_.end() ? nullptr : &*it;
    }

    Shared* find_shared(std::uint64_t ordinal) {
        const auto it = std::find_if(shared_.begin(), shared_.end(),
                                     [&](const auto& entry) { return entry.ordinal == ordinal; });
        return it == shared_.end() ? nullptr : &*it;
    }

    // appendix IC: `find_shared` is keyed by the entry ordinal; the idle sweep works from handles.
    Shared* find_shared_by_handle(Handle handle) {
        const auto it = std::find_if(shared_.begin(), shared_.end(),
                                     [&](const auto& entry) { return entry.handle == handle; });
        return it == shared_.end() ? nullptr : &*it;
    }

    std::size_t catalog_reference_count(Handle handle) const {
        std::size_t count = 0;
        for (const auto& owner : owners_) {
            count += std::count_if(owner.points.begin(), owner.points.end(),
                                   [&](const auto& point) { return point.handle == handle; });
        }
        count += std::count_if(shared_.begin(), shared_.end(),
                               [&](const auto& entry) { return entry.handle == handle; });
        return count;
    }

    std::size_t reference_count(Handle handle) const {
        auto count = catalog_reference_count(handle);
        for (const auto& waiting : waiting_) { count += contains(waiting.held, handle); }
        return count;
    }

    bool references(Handle handle) const { return reference_count(handle) != 0; }

    bool remove_point(Program& program, Owner& owner, Handle handle) {
        if (reference_count(handle) == 1 && program.valid_checkpoint(handle) &&
            !program.release_checkpoint(handle)) {
            return false;
        }
        std::erase_if(owner.points, [&](const auto& point) { return point.handle == handle; });
        if (!catalog_reference_count(handle)) { index_.erase(handle); }
        return true;
    }

    void forget(Handle handle, const char* why = "") {
        // Diagnostics: forgetting is not releasing. A checkpoint erased here while the Program still
        // validates the handle is one nothing will ever drop, and its KV address lives on with it.
        if (std::getenv("NINFER_KV_LIFECYCLE_PROBE") != nullptr) {
            static int printed = 0;
            if (printed < 16) {
                ++printed;
                std::fprintf(stderr,
                             "[forget-probe] handle %u via=%s owners=%zu waiting=%zu\n",
                             handle.index, why[0] != '\0' ? why : "?", owner_point_count(handle),
                             waiting_count(handle));
                std::fflush(stderr);
            }
        }
        index_.erase(handle);
        for (auto& owner : owners_) {
            std::erase_if(owner.points, [&](const auto& point) { return point.handle == handle; });
        }
        std::erase_if(shared_, [&](const auto& entry) { return entry.handle == handle; });
        for (auto& waiting : waiting_) {
            if (std::erase(waiting.held, handle) && !waiting.binding) { ++waiting.revocations; }
        }
    }

    [[nodiscard]] std::size_t owner_point_count(Handle handle) const {
        std::size_t count = 0;
        for (const auto& owner : owners_) {
            count += std::count_if(owner.points.begin(), owner.points.end(),
                                   [&](const auto& point) { return point.handle == handle; });
        }
        return count;
    }

    [[nodiscard]] std::size_t waiting_count(Handle handle) const {
        std::size_t count = 0;
        for (const auto& entry : waiting_) { count += contains(entry.held, handle); }
        return count;
    }

    void release_unreferenced(Program& program, Handle handle) {
        if (!catalog_reference_count(handle)) { index_.erase(handle); }
        if (references(handle)) {
            // Diagnostics: a handle that never reaches zero references is a checkpoint nobody releases,
            // and with it the address it owns. Name the three places that can hold it.
            if (std::getenv("NINFER_KV_LIFECYCLE_PROBE") != nullptr) {
                static int printed = 0;
                if (printed < 12) {
                    ++printed;
                    std::string owners;
                    for (const auto& owner : owners_) {
                        for (const auto& point : owner.points) {
                            if (point.handle == handle) {
                                owners += std::to_string(owner.token) + " ";
                            }
                        }
                    }
                    std::size_t waiting = 0, shared = 0;
                    for (const auto& entry : waiting_) { waiting += contains(entry.held, handle); }
                    for (const auto& entry : shared_) { shared += entry.handle == handle; }
                    std::fprintf(stderr,
                                 "[ref-probe] handle %u still referenced: owners=[%s] waiting=%zu "
                                 "shared=%zu valid=%d\n",
                                 handle.index, owners.c_str(), waiting, shared,
                                 program.valid_checkpoint(handle) ? 1 : 0);
                    std::fflush(stderr);
                }
            }
            return;
        }
        if (program.valid_checkpoint(handle) && !program.release_checkpoint(handle)) {
            throw std::logic_error("Native could not release an unreferenced checkpoint owner");
        }
    }

    void replace_points(Program& program, Owner& owner, std::span<const Handle> carried) {
        std::vector<Handle> old;
        for (const auto& point : owner.points) { old.push_back(point.handle); }
        owner.points.clear();
        for (const auto handle : carried) {
            if (!program.valid_checkpoint(handle)) { continue; }
            const auto summary = program.checkpoint_metadata(handle);
            if (summary.role == CheckpointRole::SharedPrefix) {
                throw std::logic_error("Native carried a public point as a private continuation");
            }
            owner.points.push_back({handle, summary.role});
            index_.insert(program, handle, summary.frontier);
        }
        for (const auto handle : old) { release_unreferenced(program, handle); }
    }

    void prune(Program& program) {
        std::vector<Handle> stale;
        const auto inspect = [&](Handle handle) {
            if (!program.valid_checkpoint(handle) && !contains(stale, handle)) {
                stale.push_back(handle);
            }
        };
        for (const auto& owner : owners_) {
            for (const auto& point : owner.points) { inspect(point.handle); }
        }
        for (const auto& shared : shared_) { inspect(shared.handle); }
        for (const auto& waiting : waiting_) {
            for (const auto handle : waiting.held) { inspect(handle); }
        }
        for (const auto handle : stale) { forget(handle, "prune"); }
        std::erase_if(owners_,
                      [](const auto& owner) { return !owner.active && owner.points.empty(); });
    }

    CacheRetentionPriority priority_for(Handle handle) const {
        CacheRetentionPriority result;
        const auto include = [&](CacheRetentionPriority priority) {
            if (priority.reused && (!result.reused || priority.last_demand > result.last_demand)) {
                result = priority;
            }
        };
        for (const auto& owner : owners_) {
            if (std::any_of(owner.points.begin(), owner.points.end(),
                            [&](const auto& point) { return point.handle == handle; })) {
                include(owner.priority);
            }
        }
        for (const auto& shared : shared_) {
            if (shared.handle == handle) { include(shared.priority); }
        }
        return result;
    }

    std::vector<Handle> victims() const {
        struct Ranked {
            Handle handle;
            CacheRetentionPriority priority;
            std::uint64_t age;
        };

        std::vector<Ranked> ranked;
        const auto add = [&](Handle handle, CacheRetentionPriority priority, std::uint64_t age) {
            const auto it = std::find_if(ranked.begin(), ranked.end(),
                                         [&](const auto& entry) { return entry.handle == handle; });
            if (it == ranked.end()) {
                ranked.push_back({handle, priority, age});
            } else if ((priority.reused && !it->priority.reused) ||
                       (priority.reused == it->priority.reused &&
                        (priority.reused ? priority.last_demand > it->priority.last_demand
                                         : age > it->age))) {
                *it = {handle, priority, age};
            }
        };
        for (const auto& owner : owners_) {
            for (const auto& point : owner.points) {
                add(point.handle, owner.priority, owner.retained_at);
            }
        }
        for (const auto& shared : shared_) {
            add(shared.handle, shared.priority, shared.retained_at);
        }
        for (const auto& waiting : waiting_) {
            for (const auto handle : waiting.held) { add(handle, {}, waiting.request); }
        }
        std::stable_sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
            if (a.priority.reused != b.priority.reused) { return !a.priority.reused; }
            return (a.priority.reused ? a.priority.last_demand : a.age) <
                   (b.priority.reused ? b.priority.last_demand : b.age);
        });
        std::vector<Handle> out;
        for (const auto& entry : ranked) { out.push_back(entry.handle); }
        return out;
    }

    [[nodiscard]] ReclaimCursor reclaim_order(Program& program, bool relax_optional = false) const {
        ReclaimCursor cursor;
        const auto retained = retained_prefixes(program);
        cursor.retained     = retained.optional;
        std::vector<Handle> offered;
        const auto offer = [&](Handle handle) {
            if (!program.valid_checkpoint(handle)) { return; }
            // V10-02: two different promises. A pinned prefix is in flight - a request is holding
            // it or Native has leased it - and is never offered. An optional retained prefix is
            // withheld while the pool can still answer from ordinary victims, and offered again in
            // a relaxed pass when it cannot: withholding it absolutely turned a satisfiable request
            // into "cannot reserve its first legal unit" (measured on prefix_real and dense_real).
            if (contains(retained.pinned, handle)) { return; }
            if (!relax_optional && contains(retained.optional, handle)) { return; }
            if (std::find(offered.begin(), offered.end(), handle) != offered.end()) { return; }
            offered.push_back(handle);
            const auto frontier = program.checkpoint_metadata(handle).frontier;
            cursor.victims.push_back({handle, priority_for(handle),
                                      demand_priority(program.checkpoint_key(handle, frontier))});
        };
        for (const auto handle : victims()) {
            offer(handle);
            // A KV history's pages are only reachable when every checkpoint covering them is
            // offered together: a release quote can only reach the suffix above another
            // checkpoint's frontier, which on a restored 163k prefix measured 1 page out of 2558
            // and turned the whole prefix into "nothing can be reclaimed". Siblings obey the same
            // retention rules, so a pinned or still-withheld sibling keeps the group out.
            for (const auto sibling : program.checkpoints_sharing_history(handle)) { offer(sibling); }
            // Same pages, different history: a fork copies the directory, so the source checkpoint and
            // the fork's own checkpoint hold every page twice. Releasing one of them returns nothing
            // and leaves the other's references in place, which also keeps movable() false forever -
            // every later reuse then copies the whole prefix again. Group them too.
            for (const auto sibling : program.checkpoints_sharing_pages(handle)) { offer(sibling); }
        }
        for (const auto& owner : owners_) {
            cursor.owners.push_back(
                {owner.token, owner.priority, owner.proven_frontier, points(owner.token)});
        }
        return cursor;
    }

    // V10-02: the retained prefix set, in the units `select_prefix_checkpoints` ranks.
    //
    // Called from `reclaim_order`, the single place every release and demotion decision takes its
    // candidate list. Two strengths, because two different promises are involved:
    //
    //   pinned    a source a request is still holding (`waiting_.held`) or a checkpoint Native has
    //             leased. Never offered: dropping one would break a request that is already
    //             running. A pinned set that alone exceeds the budget throws instead.
    //   optional  published continuations and shared prefixes that compete for the budget by the
    //             policy's ranking. Offered last, not withheld, so a pool under real pressure still
    //             gives them back - a retention policy must never turn a satisfiable request into
    //             "cannot reserve its first legal unit".
    //
    // Both pool classes are budgeted (Main KV pages and Host bytes). Sizing by one class let a set
    // that fits the Host budget pin every Main KV page; that is what made prefix_real and
    // dense_real fail with main_kv=0 under NINFER_PREFIX_RETENTION=1.
    struct RetainedSet {
        std::vector<Handle> pinned;   // in flight: never offered
        std::vector<Handle> optional; // ranked behind every ordinary victim
    };

    [[nodiscard]] RetainedSet retained_prefixes(const Program& program) const {
        if (!enabled_ || !prefix_retention_) { return {}; }

        struct Entry {
            Handle handle;
            bool pinned = false;
        };

        std::vector<Entry> entries;
        const auto add = [&](Handle handle, bool in_flight) {
            if (!program.valid_checkpoint(handle)) { return; }
            const bool pinned = in_flight || program.checkpoint_metadata(handle).leased;
            const auto found = std::find_if(entries.begin(), entries.end(), [&](const auto& entry) {
                return entry.handle == handle;
            });
            if (found == entries.end()) {
                entries.push_back({handle, pinned});
            } else {
                found->pinned = found->pinned || pinned;
            }
        };
        for (const auto& owner : owners_) {
            for (const auto& point : owner.points) { add(point.handle, false); }
        }
        for (const auto& shared : shared_) { add(shared.handle, false); }
        for (const auto& waiting : waiting_) {
            for (const auto handle : waiting.held) { add(handle, true); }
        }
        if (entries.empty()) { return {}; }

        std::vector<Handle> handles;
        handles.reserve(entries.size());
        for (const auto& entry : entries) { handles.push_back(entry.handle); }

        // Both pool classes are budgeted, not just the one the set fills the larger share of.
        // Sizing by a single class let a set that fits the Host budget pin every Main KV page, and
        // the pool then could not reserve its first legal unit (measured: prefix_real and
        // dense_real under NINFER_PREFIX_RETENTION=1 both died with "main_kv=0"). Each class now
        // keeps the same waterline the demotion path uses, so no constant is introduced here
        // either.
        const auto usage       = program.physical_usage();
        const auto main_budget = usage.capacity.main_kv_pages == 0
                                     ? std::numeric_limits<std::uint64_t>::max()
                                     : protected_pool_budget(usage.capacity.main_kv_pages);
        const auto host_budget = usage.capacity.host_bytes == 0
                                     ? std::numeric_limits<std::uint64_t>::max()
                                     : protected_pool_budget(usage.capacity.host_bytes);
        if (main_budget == std::numeric_limits<std::uint64_t>::max() &&
            host_budget == std::numeric_limits<std::uint64_t>::max()) {
            return {}; // nothing to account the set against
        }
        const auto footprint = [&](std::span<const Handle> subset) {
            return program.checkpoint_footprint(subset);
        };
        const auto fits = [&](std::span<const Handle> subset) {
            const auto used = footprint(subset);
            return static_cast<std::uint64_t>(used.main_kv_pages) <= main_budget &&
                   static_cast<std::uint64_t>(used.host_bytes) <= host_budget;
        };
        // Ranking happens in Host bytes: that is the class a demoted prefix lands in, and the one
        // the policy's own byte figure names. Main KV is enforced as a ceiling in `fits`.
        const auto cost = [&](std::span<const Handle> subset) -> std::uint64_t {
            return static_cast<std::uint64_t>(footprint(subset).host_bytes);
        };

        // `PrefixCandidate::handle` is a plain ordinal, not a model handle: CheckpointHandle is
        // model-owned and carries an owner pointer, so the selection addresses entries by position
        // and the mapping back is `handles`.
        std::vector<Handle> pinned_handles;
        std::vector<context_cache::PrefixCandidate> candidates;
        candidates.reserve(entries.size());
        for (std::size_t index = 0; index < entries.size(); ++index) {
            const auto priority = priority_for(entries[index].handle);
            candidates.push_back(
                {.handle      = static_cast<std::uint64_t>(index),
                 .frontier    = program.checkpoint_metadata(entries[index].handle).frontier,
                 .bytes       = cost({&entries[index].handle, 1}),
                 .reused      = priority.reused,
                 .last_demand = priority.last_demand,
                 .pinned      = entries[index].pinned});
            if (entries[index].pinned) { pinned_handles.push_back(entries[index].handle); }
        }

        const auto picked =
            context_cache::select_prefix_checkpoints(std::move(candidates), host_budget);
        // `over_budget` is decided on the deduped footprint below, which is authoritative for both
        // the refusal and the trimming; a per-holder sum counts aliases twice.
        const auto pinned_footprint =
            pinned_handles.empty() ? ContextResourceUsage{} : footprint(pinned_handles);
        if (static_cast<std::uint64_t>(pinned_footprint.main_kv_pages) > main_budget ||
            static_cast<std::uint64_t>(pinned_footprint.host_bytes) > host_budget) {
            throw std::runtime_error(
                "pinned prefix retention exceeds the checkpoint pool budget: " +
                std::to_string(pinned_footprint.main_kv_pages) + " of " +
                std::to_string(main_budget) + " main-KV pages, " +
                std::to_string(pinned_footprint.host_bytes) + " of " + std::to_string(host_budget) +
                " Host bytes (NINFER_PREFIX_RETENTION)");
        }

        std::vector<Handle> kept;
        kept.reserve(picked.handles.size());
        for (const auto index : picked.handles) {
            kept.push_back(handles[static_cast<std::size_t>(index)]);
        }
        // Trim from the tail - the policy's own lowest-ranked optional entries - so the kept set is
        // "pinned plus the best of the rest that really fits", never "whatever summed small enough
        // per holder". `fits` is what decides, because the selection ranks Host bytes only.
        while (!kept.empty() && !fits(kept)) {
            std::size_t drop = kept.size();
            for (std::size_t index = kept.size(); index != 0; --index) {
                if (!contains(pinned_handles, kept[index - 1])) {
                    drop = index - 1;
                    break;
                }
            }
            if (drop == kept.size()) { break; } // only pinned left, and it fits
            kept.erase(kept.begin() + static_cast<std::ptrdiff_t>(drop));
        }
        RetainedSet result;
        result.pinned.reserve(pinned_handles.size());
        for (const auto handle : kept) {
            if (contains(pinned_handles, handle)) {
                result.pinned.push_back(handle);
            } else {
                result.optional.push_back(handle);
            }
        }
        return result;
    }

    static std::uint64_t useful(ContextResourceUsage released, ContextResourceUsage shortage) {
        if (shortage.state_slots) { return std::min(released.state_slots, shortage.state_slots); }
        if (shortage.main_kv_pages) {
            return std::min(released.main_kv_pages, shortage.main_kv_pages);
        }
        if (shortage.backend_kv_pages) {
            return std::min(released.backend_kv_pages, shortage.backend_kv_pages);
        }
        return std::min(released.host_bytes, shortage.host_bytes);
    }

    // The share of one pool class a protected set may occupy before the rest loses protection.
    // One definition because there are two callers: `balance_reused`'s demotion waterline (which
    // had this arithmetic inline) and the prefix-retention budget in `retained_prefixes`. Keeping
    // them equal is the point - a retention policy that protected more than the demotion waterline
    // would fight it.
    [[nodiscard]] static constexpr std::uint64_t
    protected_pool_budget(std::uint64_t capacity) noexcept {
        return capacity * 3ULL / 4ULL;
    }

    [[nodiscard]] std::vector<Handle> surviving(Program& program,
                                                std::span<const Handle> removed) const {
        // Only advertised entries can replace a future cache lookup. Waiting-only
        // checkpoints remain physical holders, but are not a caller's lookup fallback.
        std::vector<Handle> kept;
        const auto include = [&](Handle handle) {
            if (!contains(removed, handle) && program.valid_checkpoint(handle) &&
                !contains(kept, handle)) {
                kept.push_back(handle);
            }
        };
        for (const auto& owner : owners_) {
            for (const auto& point : owner.points) { include(point.handle); }
        }
        for (const auto& shared : shared_) { include(shared.handle); }
        return kept;
    }

    using NativeReclaimPlan = decltype(std::declval<Program&>().plan_reclaim(
        std::span<const Handle>{}, std::span<const Handle>{}, ContextResourceUsage{}));

    // These facts live only until this synchronous evaluation mutates resources or yields.
    // The fixed victim cursor may outlive them; newly published points still count as fallback.
    struct Evaluation {
        const NativeReclaimPlan* native = nullptr;
        std::optional<std::vector<Handle>> retained;
    };

    struct ActionFacts {
        CacheRetentionPriority priority;
        std::size_t order = 0;
        std::optional<std::vector<Handle>> kept;
        std::optional<std::uint64_t> loss;
    };

    [[nodiscard]] std::span<const Handle> retained(Program& program, Evaluation& evaluation) const {
        if (!evaluation.retained) { evaluation.retained = surviving(program, {}); }
        return *evaluation.retained;
    }

    [[nodiscard]] std::uint64_t recovery_loss(Program& program, std::span<const Handle> removed,
                                              std::span<const Handle> kept,
                                              const Evaluation& evaluation) const {
        if (removed.empty()) { return 0; }
        return evaluation.native ? evaluation.native->recovery_loss(removed, kept)
                                 : program.checkpoint_recovery_loss(removed, kept);
    }

    [[nodiscard]] std::span<const Handle> action_survivors(Program& program,
                                                           std::span<const Handle> sources,
                                                           ActionFacts& facts,
                                                           Evaluation& evaluation) const {
        if (!facts.kept) {
            facts.kept.emplace();
            const auto all = retained(program, evaluation);
            facts.kept->reserve(all.size());
            for (const auto handle : all) {
                if (!contains(sources, handle)) { facts.kept->push_back(handle); }
            }
        }
        return *facts.kept;
    }

    [[nodiscard]] std::uint64_t action_loss(Program& program, std::span<const Handle> sources,
                                            ActionFacts& facts, Evaluation& evaluation) const {
        if (!facts.loss) {
            facts.loss = sources.empty()
                             ? 0
                             : recovery_loss(program, sources,
                                             action_survivors(program, sources, facts, evaluation),
                                             evaluation);
        }
        return *facts.loss;
    }

    [[nodiscard]] CacheRetentionPriority action_priority(Program& program,
                                                         std::span<const Handle> sources,
                                                         const ReclaimCursor& cursor,
                                                         const Evaluation& evaluation) const {
        CacheRetentionPriority priority;
        if (sources.empty()) { return priority; }
        const auto include = [&](CacheRetentionPriority candidate) {
            if (candidate.reused &&
                (!priority.reused || candidate.last_demand > priority.last_demand)) {
                priority = candidate;
            }
        };
        for (const auto& victim : cursor.victims) {
            if (!contains(sources, victim.handle)) { continue; }
            const auto private_owner =
                std::any_of(cursor.owners.begin(), cursor.owners.end(), [&](const auto& owner) {
                    return contains(owner.points, victim.handle);
                });
            if (!private_owner) { include(victim.priority); }
        }
        for (const auto& proof : cursor.owners) {
            if (!proof.priority.reused) { continue; }
            const auto* owner = find_owner(proof.owner);
            bool affected     = false;
            bool covered      = owner != nullptr;
            for (const auto handle : proof.points) {
                if (!contains(sources, handle)) { continue; }
                affected      = true;
                bool fallback = false;
                if (owner) {
                    const auto frontier = program.checkpoint_metadata(handle).frontier;
                    for (const auto& point : owner->points) {
                        if (contains(sources, point.handle) ||
                            !program.valid_checkpoint(point.handle)) {
                            continue;
                        }
                        const auto candidate = program.checkpoint_metadata(point.handle).frontier;
                        if (candidate < proof.proven_frontier || candidate > frontier) { continue; }
                        const auto loss =
                            recovery_loss(program, {&handle, 1}, {&point.handle, 1}, evaluation);
                        if (loss == frontier - candidate) {
                            fallback = true;
                            break;
                        }
                    }
                }
                covered = covered && fallback;
            }
            // The hot grant protects already adopted progress. A later exact same-owner
            // checkpoint can cover that proof while an unproven suffix is reclaimed.
            if (affected && !covered) { include(proof.priority); }
        }
        return priority;
    }

    [[nodiscard]] ActionFacts action_facts(Program& program, std::span<const Handle> sources,
                                           const ReclaimCursor& cursor,
                                           const Evaluation& evaluation) const {
        ActionFacts facts{.priority = action_priority(program, sources, cursor, evaluation)};
        if (!sources.empty()) {
            for (std::size_t i = 0; i < cursor.victims.size(); ++i) {
                if (contains(sources, cursor.victims[i].handle)) { facts.order = i; }
            }
        }
        return facts;
    }

    struct ActionRank {
        CacheRetentionPriority priority;
        std::uint64_t loss    = 0;
        std::uint64_t units   = 0;
        std::size_t order     = 0;
        std::uint64_t waiting = 0;
    };

    [[nodiscard]] ActionRank rank_action(Program& program, std::span<const Handle> sources,
                                         ActionFacts& facts, std::uint64_t units,
                                         Evaluation& evaluation, bool preserving = false) const {
        return {.priority = facts.priority,
                .loss     = preserving ? 0 : action_loss(program, sources, facts, evaluation),
                .units    = units,
                .order    = facts.order,
                .waiting  = preserving ? 0 : waiting_ticket(sources)};
    }

    static bool less_rank(const ActionRank& left, const ActionRank& right) {
        if (bool(left.waiting) != bool(right.waiting)) { return !left.waiting; }
        if (left.waiting != right.waiting) { return left.waiting > right.waiting; }
        if (left.priority.reused != right.priority.reused) { return !left.priority.reused; }
        if (left.priority.reused && left.priority.last_demand != right.priority.last_demand) {
            return left.priority.last_demand < right.priority.last_demand;
        }
        if (!left.priority.reused) {
            // Compare loss/unit ratios through their exact cross products.
            const int compared =
                wide_mul_compare(left.loss, right.units, right.loss, left.units);
            if (compared != 0) { return compared < 0; }
        }
        return left.order < right.order;
    }

    [[nodiscard]] Admission preservation_admission(Program& program,
                                                   std::span<const Handle> sources,
                                                   const ReclaimCursor& cursor,
                                                   CacheRetentionPriority priority) const {
        Admission result{.priority = priority,
                         .sources  = std::vector<Handle>(sources.begin(), sources.end())};
        std::uint32_t deepest = 0;
        for (const auto handle : sources) {
            const auto frontier = program.checkpoint_metadata(handle).frontier;
            if (!result.checkpoint || frontier > deepest) {
                result.checkpoint = handle;
                deepest           = frontier;
            }
            const auto found =
                std::find_if(cursor.victims.begin(), cursor.victims.end(),
                             [&](const auto& victim) { return victim.handle == handle; });
            const auto demand =
                found == cursor.victims.end() ? CacheRetentionPriority{} : found->demand;
            if (demand.reused &&
                (!result.demand.reused || demand.last_demand > result.demand.last_demand)) {
                result.demand = demand;
            }
        }
        if (result.demand.reused) { result.priority = result.demand; }
        return result;
    }

    [[nodiscard]] std::uint64_t recovery_gain(Program& program, const Admission& admission,
                                              std::span<const Handle> kept,
                                              const Evaluation& evaluation = {}) const {
        if (admission.base) {
            std::uint32_t fallback = 0;
            for (const auto handle : kept) {
                fallback = std::max(fallback, program.checkpoint_recovery_frontier(
                                                  handle, *admission.base, admission.frontier));
            }
            return admission.frontier - fallback;
        }
        if (admission.checkpoint && program.valid_checkpoint(*admission.checkpoint)) {
            auto sources = admission.sources;
            if (sources.empty()) { sources.push_back(*admission.checkpoint); }
            auto other = std::vector<Handle>(kept.begin(), kept.end());
            std::erase_if(other, [&](auto handle) { return contains(sources, handle); });
            return recovery_loss(program, sources, other, evaluation);
        }
        return 0;
    }

    [[nodiscard]] bool admits(Program& program, std::span<const Handle> removed, ActionFacts& facts,
                              const std::optional<Admission>& admission,
                              const ReclaimCursor& cursor, Evaluation& evaluation,
                              bool preserving = false) const {
        if (!preserving && !may_revoke(removed, cursor.rights)) { return false; }
        if (!admission) { return true; }
        const auto victim = facts.priority;
        if (victim.reused && (!admission->priority.reused ||
                              victim.last_demand >= admission->priority.last_demand)) {
            return false;
        }
        const auto loss = preserving ? 0 : action_loss(program, removed, facts, evaluation);
        // This outer budget also covers Host victims of a preservation transfer. A hot
        // migration source cannot lend its permissions to the capture that requested space.
        if (cursor.gain_limit && (cursor.sacrificed >= *cursor.gain_limit ||
                                  loss >= *cursor.gain_limit - cursor.sacrificed)) {
            return false;
        }
        if (admission->demand.reused) { return true; }
        const auto kept = preserving ? retained(program, evaluation)
                                     : action_survivors(program, removed, facts, evaluation);
        return recovery_gain(program, *admission, kept, evaluation) > loss;
    }

    void commit_release(Program& program, std::span<const Handle> handles, ReclaimCursor& cursor,
                        std::optional<std::uint64_t> quoted_loss = std::nullopt) {
        if (handles.empty()) { return; }
        if (!may_revoke(handles, cursor.rights)) {
            throw std::logic_error("cache release lacks waiting-source revocation rights");
        }
        const auto loss =
            cursor.gain_limit
                ? (quoted_loss
                       ? *quoted_loss
                       : program.checkpoint_recovery_loss(handles, surviving(program, handles)))
                : 0;
        for (const auto handle : handles) {
            if (!erase(program, handle, cursor.rights)) {
                throw std::logic_error("quoted cache release changed before commit");
            }
        }
        cursor.sacrificed =
            loss > UINT64_MAX - cursor.sacrificed ? UINT64_MAX : cursor.sacrificed + loss;
    }

    [[nodiscard]] std::optional<std::vector<Handle>>
    host_victims_in_order(Program& program, std::size_t bytes, std::optional<Handle> incoming,
                          std::span<const Handle> later_snapshots, std::span<const Handle> excluded,
                          std::optional<Admission> admission, const ReclaimCursor& cursor,
                          Evaluation& evaluation, bool bytes_are_shortage = false) const {
        const auto usage    = program.physical_usage();
        const auto free     = usage.capacity.host_bytes - usage.occupied.host_bytes;
        const auto required = bytes_are_shortage ? bytes : (bytes > free ? bytes - free : 0);
        if (!required) { return std::vector<Handle>{}; }
        if (!bytes_are_shortage && bytes > usage.capacity.host_bytes) { return std::nullopt; }
        if (!admission && incoming) {
            admission = preservation_admission(
                program, {&*incoming, 1}, cursor,
                action_priority(program, {&*incoming, 1}, cursor, evaluation));
        }
        std::vector<Handle> allowed;
        for (const auto& victim : cursor.victims) {
            const auto handle = victim.handle;
            if (incoming != handle && !contains(excluded, handle) && references(handle) &&
                program.valid_checkpoint(handle)) {
                allowed.push_back(handle);
            }
        }
        // Paused snapshots are offered only by required recovery and keep their explicit
        // Engine order; ordinary optional writes cannot acquire these rights.
        if (!admission) {
            for (const auto handle : later_snapshots) {
                if (!contains(excluded, handle) && !contains(allowed, handle) &&
                    program.valid_checkpoint(handle)) {
                    allowed.push_back(handle);
                }
            }
        }
        auto actions = program.plan_releases(allowed, excluded, {.host_bytes = required});
        std::vector<Handle> selected;
        std::size_t released = 0;
        while (released < required) {
            std::optional<std::size_t> best;
            std::vector<Handle> best_union;
            std::size_t best_bytes = 0;
            ActionRank best_rank;
            std::size_t best_snapshot_order = 0;
            for (std::size_t i = 0; i < actions.size(); ++i) {
                auto combined = selected;
                for (const auto handle : actions[i].sources) {
                    if (!contains(combined, handle)) { combined.push_back(handle); }
                }
                const auto amount = program.host_bytes_released(combined);
                if (amount <= released) { continue; }
                auto facts = action_facts(program, combined, cursor, evaluation);
                // A migration must satisfy both its own preservation rights and the
                // optional capture that requested space. Source heat cannot grant the
                // outer capture permission to erase unrelated hot Host history.
                if (!admits(program, combined, facts, admission, cursor, evaluation) ||
                    !admits(program, combined, facts, cursor.admission, cursor, evaluation)) {
                    continue;
                }
                const auto rank            = rank_action(program, combined, facts,
                                                         std::min<std::size_t>(amount, required), evaluation);
                std::size_t snapshot_order = 0;
                for (std::size_t snapshot = 0; snapshot < later_snapshots.size(); ++snapshot) {
                    if (contains(combined, later_snapshots[snapshot])) {
                        snapshot_order = snapshot + 1;
                    }
                }
                // Ordinary history is exhausted before Engine-owned paused snapshots.
                // Snapshot candidates retain the Engine's explicit youngest-first order.
                if (!best || snapshot_order < best_snapshot_order ||
                    (snapshot_order == best_snapshot_order && less_rank(rank, best_rank))) {
                    best                = i;
                    best_union          = std::move(combined);
                    best_bytes          = amount;
                    best_rank           = rank;
                    best_snapshot_order = snapshot_order;
                }
            }
            if (!best) { return std::nullopt; }
            selected = std::move(best_union);
            released = best_bytes;
            actions.erase(actions.begin() + *best);
        }
        return selected;
    }

    void balance_reused(Program& program) {
        const auto amounts = [](ContextResourceUsage r) {
            return std::array<std::uint64_t, 4>{r.state_slots, r.main_kv_pages, r.backend_kv_pages,
                                                r.host_bytes};
        };

        struct ProtectedEntry {
            CacheRetentionPriority* priority;
            std::uint64_t* retained_at;
            std::uint64_t ordinal;
            std::vector<Handle> handles;
            std::optional<std::array<std::uint64_t, 4>> footprint;
        };

        std::vector<ProtectedEntry> entries;
        for (auto& owner : owners_) {
            if (!owner.priority.reused) { continue; }
            std::vector<Handle> handles;
            handles.reserve(owner.points.size());
            for (const auto& point : owner.points) { handles.push_back(point.handle); }
            entries.push_back(
                {&owner.priority, &owner.retained_at, owner.token, std::move(handles)});
        }
        for (auto& shared : shared_) {
            if (shared.priority.reused) {
                entries.push_back(
                    {&shared.priority, &shared.retained_at, shared.ordinal, {shared.handle}});
            }
        }
        if (entries.empty()) { return; }
        const auto capacities = amounts(program.physical_usage().capacity);
        std::vector<Handle> reused;
        for (;;) {
            reused.clear();
            for (const auto& entry : entries) {
                if (!entry.priority->reused) { continue; }
                for (const auto handle : entry.handles) {
                    if (!contains(reused, handle)) { reused.push_back(handle); }
                }
            }
            if (reused.empty()) { return; }
            // Shared physical objects still count once in the whole protected set.
            const auto usage       = amounts(program.checkpoint_footprint(reused));
            ProtectedEntry* demote = nullptr;
            for (std::size_t resource = 0; resource < usage.size() && !demote; ++resource) {
                if (usage[resource] <= protected_pool_budget(capacities[resource])) { continue; }
                ProtectedEntry* newest = nullptr;
                ProtectedEntry* oldest = nullptr;
                for (auto& entry : entries) {
                    if (!entry.priority->reused) { continue; }
                    // This loop only changes protection priority, never Native contents.
                    if (!entry.footprint) {
                        entry.footprint = amounts(program.checkpoint_footprint(entry.handles));
                    }
                    if (!(*entry.footprint)[resource]) { continue; }
                    if (!newest || entry.priority->last_demand > newest->priority->last_demand ||
                        (entry.priority->last_demand == newest->priority->last_demand &&
                         entry.ordinal > newest->ordinal)) {
                        newest = &entry;
                    }
                    if (!oldest || entry.priority->last_demand < oldest->priority->last_demand ||
                        (entry.priority->last_demand == oldest->priority->last_demand &&
                         entry.ordinal < oldest->ordinal)) {
                        oldest = &entry;
                    }
                }
                if (oldest != newest) { demote = oldest; }
            }
            if (!demote) { return; }
            demote->priority->reused = false;
            *demote->retained_at     = ++clock_;
        }
    }

    // task-95: total physical footprint estimate for one retained checkpoint, in bytes:
    //   state_slots * state_image_bytes
    // + (main_kv_pages + backend_kv_pages) * page_bytes
    // + host_bytes (Host-arena state/KV replicas)
    // + spilled_kv_bytes (SSD spill file replica)
    // Dedup across handles is not applied to the sum of holders (a conservative upper bound:
    // shared pages can make the true union smaller). The newest shared entry is protected from
    // eviction unless it alone exceeds the budget; protected (owner/waiting/lease-referenced)
    // entries are never evicted.
    [[nodiscard]] std::uint64_t checkpoint_retained_bytes(
        const Program& program, Handle handle,
        const decltype(std::declval<const Program&>().checkpoint_geometry())& geometry) const {
        const auto footprint = program.checkpoint_footprint(std::span<const Handle>(&handle, 1));
        const auto summary   = program.checkpoint_summary(handle);
        const auto sat_add   = [](std::uint64_t a, std::uint64_t b) {
            return a > std::numeric_limits<std::uint64_t>::max() - b
                       ? std::numeric_limits<std::uint64_t>::max()
                       : a + b;
        };
        const auto sat_mul = [&](std::uint64_t a, std::uint64_t b) {
            if (a != 0 && b > std::numeric_limits<std::uint64_t>::max() / a) {
                return std::numeric_limits<std::uint64_t>::max();
            }
            return a * b;
        };
        std::uint64_t bytes = footprint.host_bytes;
        bytes = sat_add(bytes, sat_mul(static_cast<std::uint64_t>(footprint.state_slots),
                                       static_cast<std::uint64_t>(geometry.state_image_bytes)));
        bytes = sat_add(bytes, sat_mul(static_cast<std::uint64_t>(footprint.main_kv_pages),
                                       static_cast<std::uint64_t>(geometry.page_bytes)));
        bytes = sat_add(bytes, sat_mul(static_cast<std::uint64_t>(footprint.backend_kv_pages),
                                       static_cast<std::uint64_t>(geometry.page_bytes)));
        bytes = sat_add(bytes, static_cast<std::uint64_t>(summary.spilled_kv_bytes));
        return bytes;
    }

    void enforce_retained_quota(Program& program, std::optional<Handle> newest_shared,
                                const char* where) {
        if (!enabled_ || retained_cache_budget_bytes_ == 0) { return; }
        prune(program);
        const auto geometry = program.checkpoint_geometry();
        struct Item {
            bool shared = false;
            Handle handle{};
            OwnerToken owner_token = 0;
            std::uint64_t ordinal = 0;
            std::uint64_t last_touch_ms = 0;
            std::uint64_t bytes = 0;
            bool evictable = false;
        };
        std::vector<Item> items;
        std::optional<std::uint64_t> newest_id;
        for (const auto& shared : shared_) {
            if (!program.valid_checkpoint(shared.handle)) { continue; }
            const auto meta = program.checkpoint_metadata(shared.handle);
            Item item;
            item.shared        = true;
            item.handle        = shared.handle;
            item.ordinal       = shared.ordinal;
            item.last_touch_ms = shared.last_touch_ms;
            item.bytes         = checkpoint_retained_bytes(program, shared.handle, geometry);
            // reference_count counts this shared entry itself + owner points + waiting holders.
            // Evict only when the shared entry is the sole holder and the checkpoint is not leased.
            item.evictable     = !meta.leased && reference_count(shared.handle) == 1;
            if (newest_shared && shared.handle == *newest_shared) {
                newest_id = items.size();
            }
            items.push_back(item);
        }
        for (const auto& owner : owners_) {
            if (owner.active) { continue; }
            for (const auto& point : owner.points) {
                if (!program.valid_checkpoint(point.handle)) { continue; }
                const auto meta = program.checkpoint_metadata(point.handle);
                Item item;
                item.shared        = false;
                item.handle        = point.handle;
                item.owner_token   = owner.token;
                item.ordinal       = owner.token;
                item.last_touch_ms = owner.last_touch_ms;
                item.bytes         = checkpoint_retained_bytes(program, point.handle, geometry);
                item.evictable     = !meta.leased && reference_count(point.handle) == 1;
                items.push_back(item);
            }
        }
        if (items.empty()) { return; }
        std::vector<context_cache::RetainedQuotaEntry> entries;
        entries.reserve(items.size());
        for (std::size_t index = 0; index < items.size(); ++index) {
            entries.push_back({.id            = static_cast<std::uint64_t>(index),
                               .bytes         = items[index].bytes,
                               .last_touch_ms = items[index].last_touch_ms,
                               .ordinal       = items[index].ordinal,
                               .evictable     = items[index].evictable});
        }
        const auto plan = context_cache::plan_retained_quota(
            entries, static_cast<std::uint64_t>(retained_cache_budget_bytes_),
            newest_id.value_or(~std::uint64_t{0}));
        if (plan.total_bytes <= retained_cache_budget_bytes_) { return; }
        std::uint64_t evicted_bytes = 0;
        std::size_t   evicted_count = 0;
        for (const auto id : plan.evict_ids) {
            auto& item = items[static_cast<std::size_t>(id)];
            if (item.shared) {
                const auto erased = std::erase_if(
                    shared_, [&](const auto& entry) { return entry.handle == item.handle; });
                if (erased == 0) { continue; }
                if (catalog_reference_count(item.handle) == 0) { index_.erase(item.handle); }
                release_unreferenced(program, item.handle);
                evicted_bytes += item.bytes;
                ++evicted_count;
            } else {
                auto* owner = find_owner(item.owner_token);
                if (owner == nullptr || owner->active) { continue; }
                if (!remove_point(program, *owner, item.handle)) { continue; }
                evicted_bytes += item.bytes;
                ++evicted_count;
            }
        }
        if (evicted_count != 0) { prune(program); }
        std::fprintf(stderr,
                     "[retained-quota] where=%s total_before=%.1f MiB retained=%.1f MiB "
                     "budget=%.0f MiB evicted=%zu (%.1f MiB released) newest_over_budget=%d "
                     "entries(shared=%zu owner_points=%zu)\n",
                     where, static_cast<double>(plan.total_bytes) / 1048576.0,
                     static_cast<double>(plan.remaining_bytes) / 1048576.0,
                     static_cast<double>(retained_cache_budget_bytes_) / 1048576.0,
                     evicted_count, static_cast<double>(evicted_bytes) / 1048576.0,
                     plan.newest_over_budget ? 1 : 0, shared_.size(),
                     [&] {
                         std::size_t count = 0;
                         for (const auto& owner : owners_) {
                             if (!owner.active) { count += owner.points.size(); }
                         }
                         return count;
                     }());
        std::fflush(stderr);
    }

    bool enabled_;
    ContextMachineCostModel costs_;
    std::shared_ptr<CheckpointCacheBackend> checkpoint_cache_;
    // Bounded async external-checkpoint staging. Declared after checkpoint_cache_ so it is stopped
    // (workers joined) before the backend it calls is destroyed. Null when no backend is attached or
    // the historical constructor path (max_concurrency omitted) was used.
    std::unique_ptr<CheckpointPrefetchCache> checkpoint_prefetch_;
    mutable std::mutex prefetch_mutex_;
    std::unordered_map<std::uint64_t, PrefetchClaim> prefetch_claims_;
    // Highest prefix length already handed to the backend, per continuation owner. A request
    // publishes both its prompt-frontier capture and its finish-time record, and those are usually
    // the same prefix; the map keeps the second export from repeating the first. Entries are dropped
    // in finish(), so this never outlives the request that owns it.
    std::unordered_map<OwnerToken, std::uint32_t> published_frontiers_;
    // V10-02: fixed at construction from NINFER_PREFIX_RETENTION, never re-read (see the reader).
    bool prefix_retention_ = false;
    // task-95: retained-cache budget in bytes (0 = legacy unlimited; default 512 MiB).
    std::size_t retained_cache_budget_bytes_ = 0;
    bool                                          ple_history_told_ = false;
    std::unique_ptr<core::Prefetcher> publish_worker_;
    PrefixIndex<Model> index_;
    std::vector<Owner> owners_;
    std::vector<Shared> shared_;
    std::vector<WaitingSource> waiting_;
    static constexpr std::size_t kDemandCapacity = 256;
    std::vector<Demand> demand_;
    std::uint64_t clock_   = 0;
    std::uint64_t ordinal_ = 0;
};
} // namespace ninfer::runtime
