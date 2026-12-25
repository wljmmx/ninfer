#pragma once

// Bounded asynchronous staging for external checkpoint retrieval.
//
// The admission path used to call CheckpointCacheBackend::fetch inline: a 1.3 s LMCache trip per
// request on the single engine worker meant a burst of C requests paid C trips before the first
// token, and every lane was idle while it paid them. This cache moves only the retrieve off the
// worker. Requests obtain an independent lease on an entry at submission; the worker later asks
// whether that entry is Pending, Ready or Failed, and never calls the backend itself.
//
// The staging capacity and the number of fetch workers are both the plan's configured maximum
// concurrency C (the engine's options.max_concurrency). A burst of C distinct prompts therefore
// has C fetches in flight, while an arbitrary C is a parameter rather than a constant. No key is
// evicted while Pending or while a lease is held. Ready/Failed entries are evicted least-recently
// used when capacity is needed.
//
// Leases are shared_ptr<Entry>. The result is moved to the first exclusive consumer and copied to
// every additional lease that is still alive, so one request's cancellation or admission cannot
// invalidate another request that had joined the same key. A failed fetch is reported as Failed
// (the request falls back to cold prefill); it is not retried for the same key while the entry
// stays in the bounded cache.

#include "ninfer/types.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ninfer::runtime {

// Admission policy for an old v1 whole-object fallback that has already started its network
// transfer. Waiting for it is only worthwhile when the cold prefill it would replace is estimated
// to take at least as long. The prefill rate is the engine's queue estimate; the fallback rate is
// the measured old-v1 throughput (299,570,184 B in about 5 s on the release box -> ~60 MB/s).
// This is deliberately called only after the backend reports v1 fallback, never during the v2
// primary phase: fresh v2 hits keep their existing wait behaviour.
[[nodiscard]] inline bool v1_fallback_wait_worthwhile(
    std::uint64_t prompt_tokens, std::uint64_t fallback_bytes,
    double prefill_tokens_per_second, double fallback_bytes_per_second) noexcept {
    if (prompt_tokens == 0 || fallback_bytes == 0 || prefill_tokens_per_second <= 0.0 ||
        fallback_bytes_per_second <= 0.0) {
        return true;
    }
    const double cold_seconds =
        static_cast<double>(prompt_tokens) / prefill_tokens_per_second;
    const double fallback_seconds =
        static_cast<double>(fallback_bytes) / fallback_bytes_per_second;
    return fallback_seconds <= cold_seconds;
}

// Background finalisation is only for abandoned short-prompt v1 fallbacks, whose KV run is small.
// Keep the same 64 MiB cap as the v1->v2 migration path; larger records are never pre-fetched
// into a second host copy here (the prefetch worker leaves the streamed fill for a real import).
inline constexpr std::size_t kMaxBackgroundCheckpointFillBytes = 64ULL * 1024 * 1024;

class CheckpointPrefetchCache {
public:
    // The whole identity of a retrieve. destination_slot is the optional lane hint added by the
    // three-argument CheckpointCacheBackend::fetch; an entry keyed for one lane never satisfies a
    // request for another lane (ResourceManager falls back to the lane-agnostic submit key first).
    struct Key {
        std::vector<TokenId> tokens;
        std::uint64_t loop_key = 0;
        std::optional<std::uint32_t> destination_slot;

        friend bool operator==(const Key&, const Key&) = default;
    };

    struct KeyHash {
        [[nodiscard]] static std::uint64_t mix(std::uint64_t hash, std::uint64_t value) noexcept {
            hash ^= value + 0x9e3779b97f4a7c15ULL + (hash << 6) + (hash >> 2);
            return hash;
        }

        [[nodiscard]] std::size_t operator()(const Key& key) const noexcept {
            std::uint64_t hash = 0x243f6a8885a308d3ULL;
            hash = mix(hash, key.loop_key);
            hash = mix(hash, key.destination_slot
                                 ? 0x100000000ULL | static_cast<std::uint64_t>(*key.destination_slot)
                                 : 0xffffffffffffffffULL);
            hash = mix(hash, static_cast<std::uint64_t>(key.tokens.size()));
            for (const TokenId token : key.tokens) {
                hash = mix(hash, static_cast<std::uint64_t>(token));
            }
            return static_cast<std::size_t>(hash);
        }
    };

    enum class State : std::uint8_t {
        Pending,
        Ready,
        Failed,
        Consumed,
    };

    struct Entry {
        Key key;
        State state = State::Pending;
        std::optional<CachedCheckpoint> result;
        std::uint64_t lru = 0;
        // Reported by the backend when it leaves the v2 primary phase and commits to the v1
        // whole-object fallback. Admission polls these atomics under its 20 ms pending recheck.
        CheckpointFetchObserver observer;
        // Set when an admission gave up waiting for this entry. The fetch worker keeps the read
        // alive; when the result is ready it materializes a streamed fill into a bounded host
        // buffer so the backend's v1->v2 migration still runs (and a later import can reuse it).
        bool finalize_on_ready = false;
    };

    using EntryPtr = std::shared_ptr<Entry>;
    using Fetch = std::function<std::optional<CachedCheckpoint>(
        std::span<const TokenId> tokens, std::uint64_t loop_key,
        std::optional<std::uint32_t> destination_slot, CheckpointFetchObserver* observer)>;

    struct FetchProgress {
        bool v1_fallback_started    = false;
        std::uint64_t v1_fallback_bytes = 0;
    };

    struct Stats {
        std::uint64_t started       = 0;
        std::uint64_t completed     = 0;
        std::uint64_t failed        = 0;
        std::uint64_t joined        = 0;
        std::uint64_t refused       = 0;
        std::uint64_t consumed      = 0;
        std::uint64_t evicted       = 0;
        std::uint64_t callbacks     = 0;
        std::uint64_t finalized     = 0;
    };

    CheckpointPrefetchCache(std::size_t capacity, Fetch fetch)
        : capacity_(capacity), fetch_(std::move(fetch)) {
        if (capacity_ == 0) { throw std::invalid_argument("checkpoint prefetch capacity is zero"); }
        if (!fetch_) { throw std::invalid_argument("checkpoint prefetch has no fetch function"); }
        workers_.reserve(capacity_);
        try {
            for (std::size_t index = 0; index < capacity_; ++index) {
                workers_.emplace_back([this] { worker_loop(); });
            }
        } catch (...) {
            // Never let a joinable std::thread unwind out of a throwing constructor (that is
            // std::terminate). Stop and join the workers that did start, then propagate.
            {
                std::lock_guard lock(mutex_);
                stopping_ = true;
            }
            wake_.notify_all();
            for (auto& worker : workers_) {
                if (worker.joinable()) { worker.join(); }
            }
            throw;
        }
    }

    ~CheckpointPrefetchCache() { stop(); }

    CheckpointPrefetchCache(const CheckpointPrefetchCache&)            = delete;
    CheckpointPrefetchCache& operator=(const CheckpointPrefetchCache&) = delete;

    [[nodiscard]] std::size_t capacity() const noexcept { return capacity_; }

    // For a key that is already Pending or Ready, returns a shared lease (a new independent
    // shared_ptr to the same entry). Missing keys are started when capacity permits. A Failed or
    // Consumed entry is not restarted here: the caller falls back to cold prefill. nullptr means
    // the key was refused (capacity full, already failed, or stopped).
    [[nodiscard]] EntryPtr request(const Key& key) {
        std::lock_guard lock(mutex_);
        if (stopping_) { return nullptr; }
        const auto found = entries_.find(key);
        if (found != entries_.end()) {
            if (found->second->state == State::Ready ||
                found->second->state == State::Pending) {
                ++stats_.joined;
                return found->second;
            }
            return nullptr;
        }
        if (entries_.size() >= capacity_ && !evict_one_locked()) {
            ++stats_.refused;
            return nullptr;
        }
        auto entry       = std::make_shared<Entry>();
        entry->key       = key;
        entry->state     = State::Pending;
        entries_.emplace(entry->key, entry);
        jobs_.push_back(Job{entry, false});
        ++stats_.started;
        wake_.notify_one();
        return entry;
    }

    [[nodiscard]] State state_of(const EntryPtr& lease) const {
        if (!lease) { return State::Failed; }
        std::lock_guard lock(mutex_);
        return lease->state;
    }

    [[nodiscard]] FetchProgress progress_of(const EntryPtr& lease) const {
        if (!lease) { return {}; }
        return {lease->observer.v1_fallback_started.load(std::memory_order_acquire),
                lease->observer.v1_fallback_bytes.load(std::memory_order_acquire)};
    }

    // The waiter gave up on this entry (short-prompt v1 fallback cost more than a cold prefill).
    // Do not cancel the read: the backend has no cancellation primitive and another request may
    // share it. Mark it for background finalisation instead. A Ready entry that still carries a
    // streamed fill becomes Pending and gets a finalize-only worker job; otherwise the next
    // worker result is finalized before it is published as Ready.
    void request_background_fill(const EntryPtr& lease) {
        if (!lease) { return; }
        std::lock_guard lock(mutex_);
        if (stopping_) { return; }
        if (lease->state == State::Pending) {
            lease->finalize_on_ready = true;
            return;
        }
        if (lease->state == State::Ready && lease->result && lease->result->fill) {
            lease->state              = State::Pending;
            lease->finalize_on_ready = true;
            jobs_.push_back(Job{lease, true});
            wake_.notify_one();
        }
    }

    // Takes a ready result. The first consumer that is the only lease left moves the payload out
    // (the streaming restore pays no extra full-prefix copy); consumers sharing an entry with
    // another live lease get an independent deep copy. The entry leaves the lookup map at the
    // first consume, so a new request after that starts its own fetch instead of seeing bytes that
    // may already have been moved.
    [[nodiscard]] std::optional<CachedCheckpoint> consume(const EntryPtr& lease) {
        if (!lease) { return std::nullopt; }
        std::lock_guard lock(mutex_);
        if (lease->state != State::Ready || !lease->result) { return std::nullopt; }
        const auto found = entries_.find(lease->key);
        if (found != entries_.end() && found->second == lease) { entries_.erase(found); }
        ++stats_.consumed;
        if (lease.use_count() == 1) {
            lease->state = State::Consumed;
            auto result  = std::move(*lease->result);
            lease->result.reset();
            return result;
        }
        // Another lease is still alive: leave the original intact and give this consumer its own
        // copy. The final remaining lease takes the move path above.
        return *lease->result;
    }

    void set_on_complete(std::function<void()> callback) {
        std::lock_guard lock(mutex_);
        on_complete_ = std::move(callback);
    }

    // Idempotent. Joins workers; an in-flight backend call cannot be cancelled, so this waits for
    // it to return (bounded by the backend's own timeout). Queued jobs are failed immediately and
    // no completion callback runs after stop() returns.
    void stop() {
        std::lock_guard join(join_mutex_);
        {
            std::lock_guard lock(mutex_);
            stopping_ = true;
            for (auto& job : jobs_) { job.entry->state = State::Failed; }
            jobs_.clear();
            entries_.clear();
        }
        wake_.notify_all();
        for (auto& worker : workers_) {
            if (worker.joinable() && worker.get_id() != std::this_thread::get_id()) {
                worker.join();
            }
        }
    }

    [[nodiscard]] Stats stats() const {
        std::lock_guard lock(mutex_);
        return stats_;
    }

private:
    struct Job {
        EntryPtr entry;
        bool finalize = false;
    };

    // Materialize a streamed checkpoint without the engine's destination extent. Only invoked for
    // entries whose admission already gave up waiting (short v1 fallback); the host-copy bound is
    // the same 64 MiB cap the backend uses for v1->v2 migration, so long-prefix fills stay
    // streaming-only. A failure leaves the original fill in place for a normal import attempt.
    void finalize_background(Entry& entry) {
        if (!entry.result || !entry.result->fill) { return; }
        const auto& result = *entry.result;
        if (result.page_bytes == 0 || result.page_count == 0 ||
            result.page_bytes > kMaxBackgroundCheckpointFillBytes ||
            static_cast<std::size_t>(result.page_count) >
                kMaxBackgroundCheckpointFillBytes / result.page_bytes) {
            return;
        }
        const std::size_t bytes =
            result.page_bytes * static_cast<std::size_t>(result.page_count);
        try {
            std::vector<std::byte> buffer(bytes);
            std::string error;
            if (!entry.result->fill(std::span<std::byte>(buffer.data(), buffer.size()), &error)) {
                std::fprintf(stderr, "[prefetch] background fill failed: %s\n",
                             error.empty() ? "unknown" : error.c_str());
                std::fflush(stderr);
                return;
            }
            entry.result->kv_bytes = std::move(buffer);
            entry.result->fill = nullptr;
            std::lock_guard lock(mutex_);
            ++stats_.finalized;
        } catch (const std::exception& error) {
            std::fprintf(stderr, "[prefetch] background fill abandoned: %s\n", error.what());
            std::fflush(stderr);
        } catch (...) {
            std::fprintf(stderr, "[prefetch] background fill abandoned: non-standard exception\n");
            std::fflush(stderr);
        }
    }

    void worker_loop() {
        for (;;) {
            Job job;
            {
                std::unique_lock lock(mutex_);
                wake_.wait(lock, [this] { return stopping_ || !jobs_.empty(); });
                if (stopping_) { return; }
                job = std::move(jobs_.front());
                jobs_.pop_front();
            }
            EntryPtr entry = std::move(job.entry);
            if (job.finalize) {
                finalize_background(*entry);
                std::function<void()> notify;
                {
                    std::lock_guard lock(mutex_);
                    if (stopping_) { return; }
                    entry->state = entry->result ? State::Ready : State::Failed;
                    entry->lru   = ++clock_;
                    notify       = on_complete_;
                    if (notify) { ++stats_.callbacks; }
                }
                if (notify) {
                    try {
                        notify();
                    } catch (...) {
                    }
                }
                continue;
            }
            std::optional<CachedCheckpoint> result;
            try {
                result = fetch_(entry->key.tokens, entry->key.loop_key,
                                entry->key.destination_slot, &entry->observer);
            } catch (const std::exception& error) {
                std::fprintf(stderr, "[prefetch] checkpoint fetch failed: %s\n", error.what());
                std::fflush(stderr);
            } catch (...) {
                std::fprintf(stderr, "[prefetch] checkpoint fetch failed: non-standard exception\n");
                std::fflush(stderr);
            }
            bool finalize = false;
            std::function<void()> notify;
            {
                std::lock_guard lock(mutex_);
                if (stopping_) { return; }
                if (result) { entry->result = std::move(result); }
                finalize = entry->result && entry->finalize_on_ready;
                if (!finalize) {
                    entry->state = entry->result ? State::Ready : State::Failed;
                    if (entry->result) {
                        ++stats_.completed;
                    } else {
                        ++stats_.failed;
                    }
                    entry->lru = ++clock_;
                    notify     = on_complete_;
                    if (notify) { ++stats_.callbacks; }
                }
            }
            if (finalize) {
                finalize_background(*entry);
                {
                    std::lock_guard lock(mutex_);
                    if (stopping_) { return; }
                    entry->state = entry->result ? State::Ready : State::Failed;
                    if (entry->result) {
                        ++stats_.completed;
                    } else {
                        ++stats_.failed;
                    }
                    entry->lru = ++clock_;
                    notify     = on_complete_;
                    if (notify) { ++stats_.callbacks; }
                }
            }
            if (notify) {
                try {
                    notify();
                } catch (...) {
                }
            }
        }
    }

    // Only a Ready/Failed entry with no lease (map owns the only shared_ptr) may be dropped.
    // Pending entries are either queued or on a worker and must run to completion; leased entries
    // are protected by the independent-lease contract above.
    bool evict_one_locked() {
        EntryPtr victim;
        std::uint64_t victim_lru = UINT64_MAX;
        for (const auto& [key, entry] : entries_) {
            (void)key;
            if (entry->state == State::Pending) { continue; }
            if (entry.use_count() != 1) { continue; }
            if (entry->lru < victim_lru) {
                victim     = entry;
                victim_lru = entry->lru;
            }
        }
        if (!victim) { return false; }
        entries_.erase(victim->key);
        ++stats_.evicted;
        return true;
    }

    const std::size_t capacity_;
    Fetch fetch_;
    mutable std::mutex mutex_;
    std::mutex join_mutex_;
    std::condition_variable wake_;
    std::deque<Job> jobs_;
    std::unordered_map<Key, EntryPtr, KeyHash> entries_;
    std::function<void()> on_complete_;
    std::vector<std::thread> workers_;
    std::uint64_t clock_ = 0;
    bool stopping_       = false;
    Stats stats_{};
};

} // namespace ninfer::runtime
