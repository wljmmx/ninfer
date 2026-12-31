#include <charconv>
#include "serve/generation_service.h"

#include "product/media_acquire/acquire.h"
#include "runtime/engine/model_instance.h"
#include "core/controller_recipe.h"
#include "core/expert_route_adaptive.h"
#include "core/lmcache_policy_state.h"
#include "core/lmcache_probe.h"
#include "serve/translate.h"
#include "serve/request_validation.h"
#include "ops/loop/loop_adapter.hpp"

#if NINFER_HAVE_LMCACHE
#include "core/controller_mode.h"
#include "core/lmcache_bridge.h"
#include "core/lmcache_fetch_cost.h"
#include "core/lmcache_lane_hint.h"
#include "core/lmcache_layout.h"
#include "core/lmcache_prefix_registry.h"
#include "core/lmcache_state_payload.h"
#include "core/lmcache_state_v2.h"
#include "core/lmcache_wal.h"
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <filesystem>
#include <future>
#include <mutex>
#include <thread>
#include <type_traits>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#if defined(_WIN32)
#include <windows.h>
#include <psapi.h>
#endif

namespace ninfer::serve {

#if NINFER_HAVE_LMCACHE
namespace {
#if defined(_WIN32)
// Memory attribution for the restore path. The whole point of streaming is that the prefix stops
// existing twice, and that claim is only measurable as "private bytes before / after", not as an
// outside sample that also catches prefill. Off unless NINFER_MEM_PROBE is set.
void log_process_memory(const char* tag) {
    if (std::getenv("NINFER_MEM_PROBE") == nullptr) { return; }
    PROCESS_MEMORY_COUNTERS_EX counters{};
    if (K32GetProcessMemoryInfo(GetCurrentProcess(),
                                reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&counters),
                                sizeof(counters))) {
        std::fprintf(stderr, "[mem] %-14s private %.2f GB  ws %.2f GB  peak %.2f GB\n", tag,
                     static_cast<double>(counters.PrivateUsage) / 1073741824.0,
                     static_cast<double>(counters.WorkingSetSize) / 1073741824.0,
                     static_cast<double>(counters.PeakPagefileUsage) / 1073741824.0);
        std::fflush(stderr);
    }
}
#else
void log_process_memory(const char*) {}
#endif

// The tag the program publishes is the KvCacheStorage numbering. Naming it in the log is what makes
// "which format was this entry stored under" answerable without decoding the key.
[[nodiscard]] std::string_view kv_format_name(std::uint32_t tag) {
    switch (tag) {
    case 0: return "bf16";
    case 1: return "int8-g64";
    case 2: return "fp8-e4m3";
    case 3: return "nvfp4";
    case 4: return "fp8k-nvfp4v";
    case 5: return "rk8v4";
    case 6: return "rk4v4";
    case 7: return "rk4v4-e8";
    case 8: return "rk2v4-e8";
    case 9: return "rk4v2-e8";
    default: return "unknown";
    }
}

// The engine's whole view of the cache: one lookup, no transport types. Kept separate from Bridge so
// the engine side never sees a key, a connection or a chunk.
class LmcacheBackend final : public ninfer::CheckpointCacheBackend {
public:
    // Second step of a two-step handoff. The backend has to exist before the engine because the
    // engine takes it in its options; it cannot be configured until the pools exist, because it
    // needs page_bytes and the image size. fetch() stays silent until this succeeds, so nothing is
    // ever registered against a zero-size layout.
    bool configure(const ninfer::CacheGeometry& geometry, const std::string& model_name,
                   int connections) {
        if (geometry.page_bytes == 0 || geometry.page_tokens <= 0 ||
            geometry.state_image_bytes == 0) {
            error_ = "geometry is not ready";
            return false;
        }
        // A page count is meaningless without saying what a page holds. Refusing here is the
        // difference between a startup line that names the format and a key that cannot.
        if (geometry.kv_planes == 0) {
            error_ = "KV plane count is not known";
            return false;
        }
        max_concurrency_ =
            ninfer::core::lmcache::lane_fetch_concurrency(geometry.max_concurrency);
        ninfer::core::lmcache::BridgeConfig config;
        config.model_name = model_name;
        config.page_tokens = geometry.page_tokens;
        // The chunk is the cache's addressing unit, and it is a SERVER setting (--chunk-size). The
        // server does not expose it on any endpoint (its chunk_size_provider only feeds coordinator
        // registration), so the two have to be configured to agree. Two pages is the default the
        // restore path was measured at; NINFER_LMCACHE_CHUNK_TOKENS overrides it, and the value is
        // logged so a mismatch is visible without reading the code.
        std::int64_t chunk_tokens = geometry.page_tokens * 2;
        if (const char* value = std::getenv("NINFER_LMCACHE_CHUNK_TOKENS")) {
            const auto parsed = std::strtoll(value, nullptr, 10);
            if (parsed > 0) { chunk_tokens = parsed; }
        }
        if (chunk_tokens <= 0 || chunk_tokens % geometry.page_tokens != 0) {
            error_ = "chunk tokens must be a whole number of pages";
            return false;
        }
        config.pages_per_chunk = chunk_tokens / geometry.page_tokens;
        config.page_bytes      = geometry.page_bytes;
        // Opaque bytes, one plane (v6 1p): a quantized format has four physical planes per layer and
        // the server can express two, so the shape states the byte count and nothing else.
        config.kv =
            ninfer::core::lmcache::GroupSpec::exact("uint8", 2 * geometry.page_bytes);
        // L7-b: the state object is where a partial trailing chunk travels, because the key addresses
        // whole chunks only and the KV group is sized to a whole chunk per object:
        //   [u32 valid_tokens][state image][one tail chunk, zero padded to chunk_bytes]
        // Without it a 474-token prompt was restored as 384. The extra 4 + chunk_bytes are part of
        // the registered shape, which is also what publish() checks the payload against.
        const std::size_t chunk_bytes =
            static_cast<std::size_t>(config.pages_per_chunk) * geometry.page_bytes;
        // Q54: with NINFER_TIER_PLE=1 the state object grows a fixed sidecar region for the PLE /
        // QSA state outside StateImage/KV. Capacity defaults to the state image size and can be
        // raised with NINFER_LMCACHE_SIDECAR_MB; a sidecar that does not fit refuses the store.
        // Capacity 0 (env off) keeps the historical L7-b object and salt.
        sidecar_capacity_ = 0;
        if (const char* env = std::getenv("NINFER_TIER_PLE");
            env != nullptr && *env != '\0' && std::strcmp(env, "0") != 0) {
            // Loop adapter (T>=2) adds pass>=1 StateImage bytes + all-pass streamed-QSA rows to
            // the sidecar (LoopState blob, sidecar version 2). Size the default from T: one
            // state image is enough for the T=1 PLE/QSA sidecar (measured ~35 MiB for q4native
            // 262k); each extra pass adds an image plus its rows. A 2x-per-extra-pass allowance
            // covers the measured T=2 (~163 MiB vs 184 MiB default) and larger T; an explicit
            // NINFER_LMCACHE_SIDECAR_MB still wins.
            const auto& loop_now = ninfer::loop::loop_adapter();
            const int loop_t =
                loop_now.loaded() && loop_now.num_passes >= 2 ? loop_now.num_passes : 1;
            sidecar_capacity_ = geometry.state_image_bytes *
                                static_cast<std::size_t>(1 + 2 * (loop_t - 1));
            if (const char* mb = std::getenv("NINFER_LMCACHE_SIDECAR_MB");
                mb != nullptr && *mb != '\0') {
                const long long parsed = std::strtoll(mb, nullptr, 10);
                if (parsed > 0) {
                    sidecar_capacity_ = static_cast<std::size_t>(parsed) * 1024ULL * 1024ULL;
                }
            }
        }
        // LMCache v2 per-pass shards are the default. Old v1 whole-state records remain readable
        // through bridge_v1_ (opened below with the v1 state shape and the original base salt).
        state_v2_ = true;
        v2_slots_ = 1;
        v2_tail_bytes_ = chunk_bytes;
        v2_sidecar_bytes_ = 0;
        v2_header_parts_ = max_concurrency_;
        if (state_v2_) {
            if (geometry.state_image_bytes > std::numeric_limits<std::uint32_t>::max() ||
                chunk_bytes > std::numeric_limits<std::uint32_t>::max()) {
                error_ = "state v2 shard geometry exceeds uint32";
                return false;
            }
            const auto& loop_now = ninfer::loop::loop_adapter();
            if (loop_now.loaded() && loop_now.num_passes >= 2) {
                v2_slots_ = static_cast<std::uint32_t>(
                    std::min(loop_now.num_passes, 64));
            }
            if (sidecar_capacity_ != 0) {
                // A v2 shard carries only the shared sidecar fields (slot 0) or its own QSA tail
                // (pass >= 1), never the whole-state zero padding. The group is registered once,
                // so this is a fixed per-shard capacity: 64 MiB covers the measured ~12 MiB QSA
                // sidecar of a T=1 2k prompt and a T=2 record's ~31 MiB pass-1 KV run plus rows,
                // while cutting the old ~149-447 MiB zero-padded region. A T=1-only gate can set
                // NINFER_LMCACHE_V2_SIDECAR_MB lower (e.g. 16) for a larger saving; longer
                // prompts can raise it, up to the v1 sidecar capacity.
                constexpr std::size_t kDefault = 64ULL * 1024 * 1024;
                std::size_t cap = std::min(sidecar_capacity_, kDefault);
                if (const char* mb = std::getenv("NINFER_LMCACHE_V2_SIDECAR_MB");
                    mb != nullptr && *mb != '\0') {
                    const long long parsed = std::strtoll(mb, nullptr, 10);
                    if (parsed > 0) {
                        cap = static_cast<std::size_t>(parsed) * 1024ULL * 1024ULL;
                    }
                }
                v2_sidecar_bytes_ = std::min(cap, sidecar_capacity_);
            }
            config.state_v2_slots = v2_slots_;
            if (const char* parts = std::getenv("NINFER_LMCACHE_V2_HEADER_PARTS");
                parts != nullptr && *parts != '\0') {
                const long parsed = std::strtol(parts, nullptr, 10);
                if (parsed >= 1 && parsed <= 1024) {
                    v2_header_parts_ = static_cast<std::uint32_t>(parsed);
                }
            }
            // Never let one request's range fan-out take more than its fair share of the pool:
            // at most connections/C concurrent ranges per active request. With the default
            // connections = C*C this keeps parts = C; with a smaller explicit pool it reduces
            // parts (C=2, connections=2 -> 1 part) instead of starving another prefetch.
            const int per_request_budget =
                std::max(1, connections / static_cast<int>(max_concurrency_));
            v2_header_parts_ = std::min<std::uint32_t>(
                v2_header_parts_, static_cast<std::uint32_t>(per_request_budget));
        }
        if (state_v2_) {
            const ninfer::core::lmcache::StateShardV2GroupLayout shard_layout{
                .slots               = v2_slots_,
                .slot_bytes          = static_cast<std::uint32_t>(geometry.state_image_bytes),
                .sidecar_slice_bytes = static_cast<std::uint32_t>(v2_sidecar_bytes_),
                .tail_bytes          = static_cast<std::uint32_t>(v2_tail_bytes_),
            };
            config.state = ninfer::core::lmcache::GroupSpec::exact(
                "uint8", shard_layout.object_bytes());
        } else {
            config.state = ninfer::core::lmcache::GroupSpec::exact(
                "uint8",
                ninfer::core::lmcache::state_object_bytes(geometry.state_image_bytes, chunk_bytes,
                                                           sidecar_capacity_));
        }
        config.state.window_chunks = 1;
        config.state.recurrent     = true;
        // The key is the model and the tokens; the geometry is what changes when the format or the
        // page layout does, so it is what isolates one from the other. Sizes alone are not enough:
        // a 4-bit layout at one head width and an 8-bit one at half of it can both describe 136 B
        // per vector, and then two formats would share a key and one would answer for the other.
        // The tag and the plane count close that; both are read from the live layout.
        // ':' and not '@': LMCache forbids '@' in a salt because it separates the fields of its own
        // cache key, and it answers a violating request by raising -- no reply frame at all, so the
        // client's only symptom is a receive timeout. Measured: a two-minute stall.
        // ':l7b1' is the payload version: the state object now carries a length header and a tail
        // chunk, so an entry written by the old client must not be read by this one (and vice versa).
        // Naming it in the salt is what keeps the two apart without inspecting a payload.
        config.cache_salt = model_name + ":" + std::to_string(geometry.page_bytes) + ":" +
                            std::to_string(geometry.page_tokens) + ":" +
                            std::to_string(geometry.state_image_bytes) + ":k" +
                            std::to_string(geometry.kv_dtype_tag) + "p" +
                            std::to_string(geometry.kv_planes) + ":l7b1";
        // Q54: the sidecar-carrying state object has a different layout; its capacity is part of
        // the shape, so it is part of the key. Capacity 0 keeps the old salt byte for byte.
        if (sidecar_capacity_ != 0) {
            config.cache_salt += ":q54s" + std::to_string(sidecar_capacity_);
        }
        cache_salt_ = config.cache_salt;
        page_bytes_    = geometry.page_bytes;
        page_tokens_   = static_cast<std::size_t>(geometry.page_tokens);
        image_bytes_   = geometry.state_image_bytes;
        chunk_bytes_   = chunk_bytes;
        // A lookup resolves complete chunks only. Below one chunk there is nothing to ask about --
        // and the server answers such a request with no frames at all, so the client sits on its
        // receive timeout. Measured: a 22-token prompt held a request for two minutes.
        chunk_tokens_ = static_cast<std::size_t>(chunk_tokens);

        ninfer::core::lmcache::ClientOptions client;
        if (const char* endpoint = std::getenv("NINFER_LMCACHE_ENDPOINT");
            endpoint != nullptr && *endpoint != '\0') {
            client.endpoint = endpoint;
        }
        // Restore is best-effort: a healthy round trip is about 1.3 s, so a much longer wait only
        // means the server is not answering -- and there it answers with silence, not an error. The
        // default 120 s would turn one bad payload into a two-minute request.
        //
        // 5000 ms was measured on a 16k prefix and is NOT a bound on the server's work: it is the
        // client's RCVTIMEO, so on a large prefix it fires while the server is still assembling and
        // every symptom downstream (EAGAIN, "receive failed", a store whose commit never arrives)
        // describes this constant rather than a fault. That cost a long hunt on 163k, where the
        // timeout always read 5.000-5.017 s regardless of shard size -- a timeout, not a transfer.
        //
        // 30 s, not 120 s: a 32k prefix measured 5.2 s of transfer (657 MB at ~126 MB/s), so 5 s
        // could not serve it at all, while a server that is really gone should not hold a request for
        // two minutes. A miss never reaches the transfer -- has() gates it -- so this is the worst
        // case for a server that answered the lookup and then stopped.
        client.receive_timeout_ms = 30000;
        if (const char* timeout_ms = std::getenv("NINFER_LMCACHE_TIMEOUT_MS");
            timeout_ms != nullptr && *timeout_ms != '\0') {
            const int parsed = std::atoi(timeout_ms);
            if (parsed > 0) { client.receive_timeout_ms = parsed; }
        }
        // A fresh id per process start: the server does not replace the layout of an id it already
        // knows.
        const std::int64_t instance =
            static_cast<std::int64_t>(std::chrono::system_clock::now().time_since_epoch().count());
        // The v1 registration is deliberately a separate Bridge: LMCache registers one state-group
        // shape per instance, so old whole-state entries can only be read through this shape. The
        // base cache_salt (and its q54s capacity) is unchanged, so existing v1 keys still match.
        ninfer::core::lmcache::BridgeConfig v1_config = config;
        v1_config.state_v2_slots = 0;
        v1_config.state = ninfer::core::lmcache::GroupSpec::exact(
            "uint8",
            ninfer::core::lmcache::state_object_bytes(geometry.state_image_bytes, chunk_bytes,
                                                       sidecar_capacity_));
        v1_config.state.window_chunks = 1;
        v1_config.state.recurrent     = true;
        // LMCache keeps ONE layout descriptor per (model_name, world_size). Two registrations
        // with different state shapes under the same model name would overwrite each other, so
        // v2 entries live under a distinct model alias. Old v1 entries and the v1 fallback keep
        // the original model name and base salt byte for byte.
        config.model_name = model_name + ":lmcache-v2";
        bridge_ = std::make_unique<ninfer::core::lmcache::Bridge>();
        if (!bridge_->open(client, connections, config, instance)) {
            error_ = bridge_->error();
            bridge_.reset();
            if (!state_v2_) { return false; }
            // A v2 registration failure must not disable LMCache: fall back to the old whole-state
            // bridge as the primary path for this process.
            auto v1 = std::make_unique<ninfer::core::lmcache::Bridge>();
            if (!v1->open(client, connections, v1_config, instance + 2)) {
                error_ = v1->error();
                return false;
            }
            bridge_      = std::move(v1);
            state_v2_    = false;
        } else if (state_v2_) {
            bridge_v1_ = std::make_unique<ninfer::core::lmcache::Bridge>();
            // Fallback restores run concurrently on multi-request bursts; a one-connection old
            // bridge serialised four 299 MB fallback heads behind each other. Use the same C
            // connection budget as v2 (no fixed lane count).
            if (!bridge_v1_->open(client, static_cast<std::size_t>(max_concurrency_), v1_config,
                                  instance + 1)) {
                std::fprintf(stderr,
                             "[lmcache] v1 fallback bridge unavailable (%s); old whole-state "
                             "entries will miss\n",
                             bridge_v1_->error().c_str());
                std::fflush(stderr);
                bridge_v1_.reset();
            }
        }
        ready_.store(true);
        // Unconditional build tag. Twice now a freshly linked binary on R: kept behaving like the
        // previous one (512 MB store parts, no probe output) while the file's hash matched the build,
        // so the first question for any measurement is "which build is this".
        std::fprintf(stderr,
                     "[lmcache] BUILD TAG auto1 | state v2=%d (%u slot(s)) | store part %zu B | "
                     "restore split derived=%d\n",
                     state_v2_ ? 1 : 0, v2_slots_, publish_part_bytes(),
                     std::getenv("NINFER_RESTORE_SPLIT") == nullptr ? 1 : 0);
        std::fflush(stderr);
        // 13.4: jobs the previous process accepted and did not confirm. Replaying after ready means
        // the same publish path the writer thread uses; a record is removed only after publish
        // returns, so a crash during replay leaves it for the next start.
        if (const char* wal_dir = std::getenv("NINFER_LMCACHE_WAL_DIR");
            wal_dir != nullptr && *wal_dir != '\0' && wal_.open(wal_dir)) {
            const auto pending = wal_.pending();
            std::size_t replayed = 0;
            for (const auto& record : pending) {
                if (!publish_job(record.tokens, record.checkpoint, 0,
                                 std::numeric_limits<std::size_t>::max(), true, 0,
                                 std::string(), record.loop_key)) {
                    continue;
                }
                wal_.complete(record.path);
                ++replayed;
            }
            if (replayed != 0) {
                std::fprintf(stderr, "[lmcache] wal: replayed %zu pending write(s)\n", replayed);
                std::fflush(stderr);
            }
        }
        return true;
    }

    [[nodiscard]] const std::string& error() const { return error_; }
    [[nodiscard]] std::size_t chunk_tokens() const { return chunk_tokens_; }
    [[nodiscard]] bool state_v2_active() const noexcept { return state_v2_; }
    [[nodiscard]] std::uint32_t state_v2_slots() const noexcept { return v2_slots_; }
    [[nodiscard]] std::size_t state_v2_sidecar_bytes() const noexcept {
        return v2_sidecar_bytes_;
    }
    [[nodiscard]] std::uint32_t state_v2_header_parts() const noexcept {
        return v2_header_parts_;
    }

    // LMCache's CacheKey carries cache_salt; the loop execution mode is part of the KV identity
    // (Strata loop_cache_key). loop_key 0 keeps the historical salt byte-for-byte.
    [[nodiscard]] std::string cache_salt_for(uint64_t loop_key) const {
        if (loop_key == 0) { return cache_salt_; }
        char suffix[32];
        std::snprintf(suffix, sizeof(suffix), ":loop%016llx",
                      static_cast<unsigned long long>(loop_key));
        return cache_salt_ + suffix;
    }

    [[nodiscard]] std::optional<ninfer::CachedCheckpoint>
    fetch(std::span<const TokenId> prompt_tokens, uint64_t loop_key) override {
        return fetch(prompt_tokens, loop_key, std::nullopt, nullptr);
    }

    [[nodiscard]] std::optional<ninfer::CachedCheckpoint>
    fetch(std::span<const TokenId> prompt_tokens, uint64_t loop_key,
          std::optional<std::uint32_t> destination_slot) override {
        return fetch(prompt_tokens, loop_key, destination_slot, nullptr);
    }

    [[nodiscard]] std::optional<ninfer::CachedCheckpoint>
    fetch(std::span<const TokenId> prompt_tokens, uint64_t loop_key,
          std::optional<std::uint32_t> destination_slot,
          ninfer::CheckpointFetchObserver* observer) override {
        if (!ready_.load() || bridge_ == nullptr || prompt_tokens.empty()) { return std::nullopt; }
        // Fewer tokens than one chunk means no complete chunk to look up. The server replies to such
        // a lookup with nothing at all, so asking costs a full receive timeout.
        if (chunk_tokens_ != 0 && prompt_tokens.size() < chunk_tokens_) { return std::nullopt; }

        // Q54: the cache key is the whole prompt, so a request that extends a stored prefix computes
        // a different one. Query the request's own prefixes instead, longest first. The registry
        // holds only lengths this process has stored or restored, so this is a handful of lookups,
        // not a scan of every possible frontier.
        std::vector<std::size_t> attempts;
        attempts.push_back(prompt_tokens.size());
        std::vector<std::int64_t> sequence(prompt_tokens.begin(), prompt_tokens.end());
        for (const auto frontier :
             registry_.candidates(std::span<const std::int64_t>(sequence), 3)) {
            if (frontier >= chunk_tokens_ && frontier < prompt_tokens.size()) {
                attempts.push_back(frontier);
            }
        }

        if (std::getenv("NINFER_PUBLISH_PROBE") != nullptr) {
            std::fprintf(stderr, "[lmcache] fetch candidates:");
            for (const std::size_t value : attempts) { std::fprintf(stderr, " %zu", value); }
            std::fprintf(stderr, " (prompt %zu, chunk %zu, hint %s%u)\n", prompt_tokens.size(),
                         chunk_tokens_, destination_slot.has_value() ? "slot " : "none ",
                         destination_slot.value_or(0));
            std::fflush(stderr);
        }

        // The engine's admission chooses the destination lane/state slot. Today's state shards are
        // per pass and lane-agnostic, so the hint does not change which bytes are fetched; it is
        // validated against the configured C and carried through for the binding-side placement
        // (controller-pool owns passing it from the chosen admission slot).
        const std::uint32_t lane_hint =
            ninfer::core::lmcache::destination_lane_slot(destination_slot, max_concurrency_);

        for (const std::size_t length : attempts) {
            const auto attempt = prompt_tokens.first(length);
            // The length actually asked for decides the key, and a key that is shorter than what was
            // stored can never match. A 163k request was seen asking for 18432 tokens (144 chunks)
            // while its store used 163584, so print both sides of that decision.
            if (std::getenv("NINFER_PUBLISH_PROBE") != nullptr) {
                std::fprintf(stderr, "[lmcache] fetch attempt %zu of %zu token(s)\n", length,
                             prompt_tokens.size());
                std::fflush(stderr);
            }
            if (auto restored =
                    restore_prefix(attempt, loop_key, lane_hint, prompt_tokens, observer)) {
                // The run that came from the cache is not captured: record its coverage so the next
                // request in this process can find it without another round trip.
                const std::vector<std::int64_t> prefix(attempt.begin(), attempt.end());
                registry_.record(prefix, restored->frontier);
                if (restored->valid_tokens != 0 && restored->valid_tokens <= attempt.size()) {
                    registry_.record(prefix, restored->valid_tokens);
                }
                return restored;
            }
        }
        return std::nullopt;
    }

    [[nodiscard]] ninfer::CheckpointFetchCost
    fetch_cost_hint(std::span<const TokenId> prompt_tokens, uint64_t loop_key) const override {
        // Geometry only; no lookup. loop_key < 2 is the T=1 path, otherwise the registered maximum
        // pass count overestimates rather than underestimates the v2 primary bytes.
        const std::uint32_t passes =
            loop_key >= 2 ? std::max<std::uint32_t>(1, v2_slots_) : 1U;
        return ninfer::core::lmcache::lmcache_fetch_cost(
            image_bytes_, chunk_bytes_, sidecar_capacity_, v2_sidecar_bytes_, v2_tail_bytes_,
            passes, prompt_tokens.size(), state_v2_, state_v2_ && bridge_v1_ != nullptr);
    }

    // One lookup at one frontier. Split out of fetch() because Q54 makes a hit consist of several
    // candidate lengths; everything below is the single-prompt behaviour that was measured.
    [[nodiscard]] std::optional<ninfer::CachedCheckpoint>
    restore_prefix(std::span<const TokenId> prompt_tokens, uint64_t loop_key,
                   std::uint32_t destination_slot = 0,
                   std::span<const TokenId> full_prompt_tokens = {},
                   ninfer::CheckpointFetchObserver* observer = nullptr) {
        (void)destination_slot;
        ninfer::core::lmcache::BridgeKey key;
        key.tokens.assign(prompt_tokens.begin(), prompt_tokens.end());
        key.cache_salt = cache_salt_for(loop_key);
        // The server keys its token session by request_id and does not reset the rolling hash when
        // the token buffer is replaced, so this has to be unique per call, not per process.
        key.request_id = "svc-" + std::to_string(instance_tag_) + "-" + std::to_string(++sequence_);

        std::vector<std::byte> kv;
        std::vector<std::byte> state;
        // Timed, because "the cache took 0.9 s" and "the cache took 0.2 s" lead to different next
        // steps, and the serve log's queue_wait_seconds covers the whole admission path (fetch, import,
        // Device copies) without saying how much of it is the cache.
        log_process_memory("restore-begin");
        const auto fetch_started = std::chrono::steady_clock::now();
        // No backend-wide lock. Pool::acquire() leases one connection to this call for the whole
        // round trip, so a restore here and a publish on the writer thread use different sockets.
        // The lock that used to sit here covered the entire ZMQ trip: an 8.7 s publish blocked
        // every admission restore behind it (2026-11-25, [hang] phase=resources finish).
        ++fetches_;
        // Streaming first: the header carries the state image and one chunk (156 MB), never the run.
        // The import path then hands its reserved extent back through `fill`, so the 2.5 GB never
        // exists twice. NINFER_LMCACHE_STREAM=0 keeps the whole-payload restore for A/B.
        // Streaming by default: the header carries the state image and one chunk (156 MB) and the
        // importer streams the run into the extent it reserved, so a 2.5 GB prefix is never held
        // twice. NINFER_LMCACHE_STREAM=0 keeps the whole-payload restore for A/B; a header failure
        // falls back to it, so a miss costs one extra lookup rather than a lost feature.
        const char* stream_flag = std::getenv("NINFER_LMCACHE_STREAM");
        const bool want_stream  = !(stream_flag != nullptr && std::atoi(stream_flag) == 0);
        bool streamed           = false;
        // Staging a header (the state image) or a whole payload is a plain host allocation, and a
        // machine that cannot spare it must lose the restore, not the engine: an escaping bad_alloc
        // reaches the worker, whose response to any exception is to fail every future request.
        bool header_ok = false;
        bool payload_ok = false;
        bool v1_fallback = false;
        // v2 only: the assembled pass image/sidecar/tail live here and outlive the spans below.
        std::vector<std::byte> v2_image;
        std::vector<std::byte> v2_sidecar;
        std::vector<std::byte> v2_tail;
        try {
            if (state_v2_) {
                // A 142 MB T=1 state shard is one LMCache object; split its transfer into byte
                // ranges on independent leases/request ids (see restore_header_v2_parallel). The
                // single-fetch path remains the fallback if the server refuses parallel readers.
                header_ok =
                    want_stream &&
                    (bridge_->restore_header_v2_parallel(key, 0, v2_header_parts_, &state) ||
                     bridge_->restore_header_v2(key, 0, &state));
                if (!header_ok) { payload_ok = bridge_->restore_v2(key, 0, &kv, &state); }
            } else {
                header_ok = want_stream && bridge_->restore_header(key, &state);
                if (!header_ok) { payload_ok = bridge_->restore(key, &kv, &state); }
            }
            // In v2 mode the primary registration only knows the shard shape. A miss (or a malformed
            // shard) falls through to the v1 bridge, whose state group has the old whole-object
            // shape and the original base salt, so pre-v2 entries stay readable.
            if (state_v2_ && !header_ok && !payload_ok && bridge_v1_ != nullptr) {
                if (observer != nullptr) {
                    // Publish this before the first v1 network read. The admission waiter can then
                    // stop waiting for a short prompt and cold-prefill while this prefetch worker
                    // keeps the v1 read (and its later v1->v2 migration) alive.
                    observer->v1_fallback_bytes.store(
                        static_cast<std::uint64_t>(ninfer::core::lmcache::state_object_bytes(
                            image_bytes_, chunk_bytes_, sidecar_capacity_)),
                        std::memory_order_release);
                    observer->v1_fallback_started.store(true, std::memory_order_release);
                }
                header_ok = want_stream && bridge_v1_->restore_header(key, &state);
                if (!header_ok) { payload_ok = bridge_v1_->restore(key, &kv, &state); }
                if (header_ok || payload_ok) { v1_fallback = true; }
            }
        } catch (const std::bad_alloc&) {
            std::fprintf(stderr,
                         "[lmcache] restore abandoned: host allocation failed for the header/payload "
                         "(this request prefills cold)\n");
            std::fflush(stderr);
            ++misses_;
            return std::nullopt;
        }
        if (header_ok) {
            streamed = true;
            log_process_memory("after-header");
        } else if (!payload_ok) {
            // Q70/13.4: the first half of the hit-rate shutdown. A lookup that reached the bridge
            // and came back empty is a miss; an early return above is not counted, because it never
            // asked.
            if (std::getenv("NINFER_PUBLISH_PROBE") != nullptr) {
                std::fprintf(stderr, "[lmcache] restore miss at %zu token(s): %s\n",
                             prompt_tokens.size(), bridge_->error().c_str());
                std::fflush(stderr);
            }
            ++misses_;
            return std::nullopt;
        }
        ++hits_;
        const double fetch_seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - fetch_started).count();
        std::fprintf(stderr, "[lmcache] fetch %zu KV byte(s) + %zu state byte(s) in %.3f s (%s)\n",
                     kv.size(), state.size(), fetch_seconds, streamed ? "header" : "payload");
        if (page_bytes_ == 0) { return std::nullopt; }

        const std::size_t chunk_bytes_total = chunk_bytes_;
        if (chunk_bytes_total == 0) { return std::nullopt; }
        std::span<const std::byte> state_image;
        std::span<const std::byte> state_tail;
        std::span<const std::byte> state_sidecar;
        std::uint32_t valid_tokens = 0;
        const bool v2_payload = state_v2_ && !v1_fallback;
        if (v2_payload) {
            // The header fetched only the KV-owning slot-0 shard. Its sidecar says how many
            // loop-pass shards the record has; fetch the rest concurrently, each on its own lease.
            const auto view0 = ninfer::core::lmcache::decode_state_shard_v2(state);
            if (!view0 || view0->slot_index != 0 || view0->slot_bytes != image_bytes_ ||
                view0->image.size() != image_bytes_ || view0->tail.size() != v2_tail_bytes_) {
                std::fprintf(stderr, "[lmcache] v2 restore miss: slot 0 shard is malformed\n");
                std::fflush(stderr);
                ++misses_;
                return std::nullopt;
            }
            std::string v2_error;
            const auto lookups =
                ninfer::core::lmcache::state_v2_pass_count(view0->sidecar, &v2_error);
            if (!lookups) {
                std::fprintf(stderr, "[lmcache] v2 restore miss: %s\n", v2_error.c_str());
                std::fflush(stderr);
                ++misses_;
                return std::nullopt;
            }
            if (*lookups > v2_slots_) {
                std::fprintf(stderr,
                             "[lmcache] v2 restore miss: record has %u pass slot(s), the group "
                             "registered %u\n",
                             *lookups, v2_slots_);
                std::fflush(stderr);
                ++misses_;
                return std::nullopt;
            }
            std::vector<std::vector<std::byte>> shards(*lookups);
            shards[0] = std::move(state);
            bool all_ok = true;
            {
                std::vector<std::future<bool>> tasks;
                for (std::uint32_t pass = 1; pass < *lookups; ++pass) {
                    tasks.push_back(std::async(
                        std::launch::async, [this, &key, pass, &shards]() {
                            try {
                                return bridge_->fetch_state_shard_v2(key, pass, &shards[pass]);
                            } catch (...) {
                                return false;
                            }
                        }));
                }
                for (auto& task : tasks) {
                    bool ok = false;
                    try {
                        ok = task.get();
                    } catch (...) {
                        ok = false;
                    }
                    all_ok = all_ok && ok;
                }
            }
            if (!all_ok) {
                std::fprintf(stderr,
                             "[lmcache] v2 restore miss: a loop-pass shard was not fetched\n");
                std::fflush(stderr);
                ++misses_;
                return std::nullopt;
            }
            auto assembly = ninfer::core::lmcache::decode_state_v2_shards(
                shards, image_bytes_, v2_tail_bytes_, &v2_error);
            if (!assembly) {
                std::fprintf(stderr, "[lmcache] v2 restore miss: %s\n", v2_error.c_str());
                std::fflush(stderr);
                ++misses_;
                return std::nullopt;
            }
            v2_image   = std::move(assembly->image);
            v2_sidecar = std::move(assembly->sidecar);
            v2_tail    = std::move(assembly->tail);
            valid_tokens = assembly->valid_tokens;
            state_image   = std::span<const std::byte>(v2_image);
            state_tail    = std::span<const std::byte>(v2_tail);
            state_sidecar = std::span<const std::byte>(v2_sidecar);
            std::fprintf(stderr,
                         "[lmcache] v2 restore: %u pass shard(s), image %zu B, sidecar %zu B, "
                         "tail %zu B\n",
                         assembly->slots, v2_image.size(), v2_sidecar.size(), v2_tail.size());
            std::fflush(stderr);
        } else {
            // L7-b: [u32 valid_tokens][state image][tail chunk]. The size is exact, so an object that
            // does not have it is not one this client wrote (or one written before the salt version
            // changed) -- a miss, not a guess at where the image starts.
            const auto object = ninfer::core::lmcache::decode_state_object(
                state, image_bytes_, chunk_bytes_total, sidecar_capacity_);
            if (!object) { return std::nullopt; }
            valid_tokens  = object->valid_tokens;
            state_image   = object->image;
            state_tail    = object->tail;
            state_sidecar = object->sidecar;
        }
        // Zero is "no length recorded", and a length longer than the prompt describes a prefix this
        // request does not have. Adopting either would claim coverage that is not there.
        if (valid_tokens == 0 || valid_tokens > prompt_tokens.size()) { return std::nullopt; }

        ninfer::CachedCheckpoint out;
        out.page_bytes = page_bytes_;
        // Derived from the bytes, never from the prompt. The record may cover less than the prompt
        // (a shorter capture), and a frontier that disagrees with the page count produces an address
        // whose coverage and pages do not line up -- that is wrong data, not a miss. Page count and
        // frontier computed from the same number cannot disagree.
        // Q64 2d-2b-4: the same arithmetic the store side uses, from the same header. The restore side
        // used to re-derive the frontier from the byte count and re-do the page rounding by hand, which
        // is how "coverage" could mean 384 here and 467 there in one build.
        // Chunk-aligned run, then the tail. plan_restore needs the SIZE of the KV run, and a streamed
        // record has no byte vector to measure: the run is exactly the whole chunks of the coverage,
        // and whatever remains rides in the state object (and is copied into the same extent by fill).
        if (chunk_tokens_ == 0) { return std::nullopt; }
        const std::size_t run_chunks =
            static_cast<std::size_t>(valid_tokens) / static_cast<std::size_t>(chunk_tokens_);
        const std::size_t kv_total = run_chunks * chunk_bytes_total;
        const auto plan = ninfer::core::lmcache::plan_restore(
            kv_total, valid_tokens, state_tail.size(), chunk_bytes_total, chunk_tokens_,
            page_bytes_, page_tokens_);
        if (std::getenv("NINFER_KVT_DEBUG") != nullptr) {
            std::fprintf(stderr,
                         "[kvt-debug] restore prompt=%zu valid=%u kv_bytes=%zu chunks=%zu "
                         "frontier=%zu tail_pages=%zu tail_bytes=%zu page=%zu streamed=%d\n",
                         prompt_tokens.size(), valid_tokens, kv_total, plan.chunks, plan.frontier,
                         plan.tail_pages, state_tail.size(), page_bytes_, streamed ? 1 : 0);
            std::fflush(stderr);
        }
        if (plan.chunks == 0) { return std::nullopt; }
        out.frontier = static_cast<std::uint32_t>(plan.frontier);
        // v1 fallback migration: after a usable old whole-state record has been restored, publish
        // the same restored checkpoint under the v2 per-pass shard shape/alias so the next equal
        // prompt takes the 142 MB v2 primary instead of the 299 MB v1 fallback. Only a record with
        // a suffix is eligible (the publish policy rejects full-prompt records); the seed owns
        // copies because fill runs after restore_prefix returns. Best-effort only.
        const auto migrate_prompt =
            full_prompt_tokens.empty() ? prompt_tokens : full_prompt_tokens;
        struct MigrationSeed {
            std::vector<TokenId> prompt_tokens;
            std::vector<std::byte> image;
            std::vector<std::byte> sidecar;
            std::uint32_t valid_tokens = 0;
            std::uint32_t frontier     = 0;
            std::uint64_t loop_key     = 0;
            std::size_t page_bytes     = 0;
        };
        std::shared_ptr<MigrationSeed> migration_seed;
        if (v1_fallback && valid_tokens != 0 && valid_tokens < migrate_prompt.size()) {
            try {
                auto seed = std::make_shared<MigrationSeed>();
                seed->prompt_tokens.assign(migrate_prompt.begin(), migrate_prompt.end());
                seed->image.assign(state_image.begin(), state_image.end());
                seed->sidecar.assign(state_sidecar.begin(), state_sidecar.end());
                seed->valid_tokens = valid_tokens;
                seed->frontier     = out.frontier;
                seed->loop_key     = loop_key;
                seed->page_bytes   = page_bytes_;
                migration_seed     = std::move(seed);
            } catch (...) {
                migration_seed.reset();
            }
        }
        const auto schedule_migration = [this, migration_seed](std::vector<std::byte> kv_bytes,
                                                              std::uint32_t page_count) {
            if (!migration_seed || kv_bytes.empty()) { return; }
            constexpr std::size_t kMaxMigrationKvBytes = 64ULL * 1024 * 1024;
            if (kv_bytes.size() > kMaxMigrationKvBytes) { return; }
            // The write goes through the existing async writer queue. With explicit
            // NINFER_LMCACHE_ASYNC_WRITE=0 there is no writer thread, so keep migration off rather
            // than block the fill/import path with a second publish.
            if (const char* flag = std::getenv("NINFER_LMCACHE_ASYNC_WRITE");
                flag != nullptr && std::atoi(flag) == 0) {
                return;
            }
            try {
                ninfer::CachedCheckpoint migrated;
                migrated.frontier     = migration_seed->frontier;
                migrated.valid_tokens = migration_seed->valid_tokens;
                migrated.page_bytes   = migration_seed->page_bytes;
                migrated.page_count   = page_count;
                migrated.kv_bytes     = std::move(kv_bytes);
                migrated.state_shards.emplace_back(
                    reinterpret_cast<const char*>(migration_seed->image.data()),
                    migration_seed->image.size());
                migrated.sidecar = migration_seed->sidecar;
                std::fprintf(stderr,
                             "[lmcache] migrate v1->v2: %zu prompt token(s), valid %u -> async "
                             "publish\n",
                             migration_seed->prompt_tokens.size(), migration_seed->valid_tokens);
                std::fflush(stderr);
                store(migration_seed->prompt_tokens, migrated, migration_seed->loop_key);
            } catch (...) {
            }
        };
        if (streamed) {
            const std::size_t tail_bytes = plan.tail_pages * page_bytes_;
            std::vector<std::byte> tail(state_tail.begin(),
                                        state_tail.begin() +
                                            static_cast<std::ptrdiff_t>(tail_bytes));
            out.page_count = static_cast<std::uint32_t>((kv_total + tail.size()) / page_bytes_);
            const std::uint32_t migration_page_count = out.page_count;
            out.fill       = [this, key, kv_total, tail, v1_fallback, schedule_migration,
                              migration_seed, migration_page_count](std::span<std::byte> dest,
                                                                    std::string* error) {
                if (std::getenv("NINFER_LMCACHE_PROBE") != nullptr) {
                    std::fprintf(stderr, "[lmcache] fill enter: dest %zu B, kv %zu B, tail %zu B\n",
                                 dest.size(), kv_total, tail.size());
                    std::fflush(stderr);
                }
                // Same reasoning as restore_prefix: the fill runs on the caller's thread with its
                // own leased connection, so it does not take the backend lock.
                if (kv_total + tail.size() > dest.size()) {
                    if (error != nullptr) { *error = "destination is smaller than the record"; }
                    return false;
                }
                if (kv_total != 0) {
                    const bool filled =
                        v1_fallback
                            ? bridge_v1_->restore_into(key, dest.first(kv_total))
                            : (state_v2_ ? bridge_->restore_into_v2(key, 0, dest.first(kv_total))
                                         : bridge_->restore_into(key, dest.first(kv_total)));
                    if (!filled) {
                        if (error != nullptr) { *error = bridge_->error(); }
                        return false;
                    }
                }
                if (!tail.empty()) { std::memcpy(dest.data() + kv_total, tail.data(), tail.size()); }
                if (migration_seed) {
                    const std::size_t copied = kv_total + tail.size();
                    std::vector<std::byte> migrated(
                        dest.begin(), dest.begin() + static_cast<std::ptrdiff_t>(copied));
                    schedule_migration(std::move(migrated), migration_page_count);
                }
                log_process_memory("fill-done");
                return true;
            };
            std::fprintf(stderr, "[lmcache] header: %zu chunk(s) + %zu tail B -> %u page(s), streamed\n",
                         run_chunks, tail.size(), out.page_count);
            std::fflush(stderr);
        } else {
            if (kv.size() % page_bytes_ != 0) { return std::nullopt; }
            out.kv_bytes = std::move(kv);
            if (plan.tail_pages != 0) {
                const auto tail = state_tail.first(plan.tail_pages * page_bytes_);
                out.kv_bytes.insert(out.kv_bytes.end(), tail.begin(), tail.end());
            }
            out.page_count = static_cast<std::uint32_t>(out.kv_bytes.size() / page_bytes_);
            if (migration_seed) {
                schedule_migration(out.kv_bytes, out.page_count);
            }
        }
        out.valid_tokens = valid_tokens;
        // One element: the image travels whole (v6 1n). The sharded layout exists for transport
        // sizing, not for import. The header and the tail stay here -- neither is part of the image.
        log_process_memory("restore-ready");
        out.state_shards.emplace_back(reinterpret_cast<const char*>(state_image.data()),
                                      state_image.size());
        if (!state_sidecar.empty()) {
            out.sidecar.assign(state_sidecar.begin(), state_sidecar.end());
        }
        return out;
    }

    // port (sm_89): Q64 2d-2h. The publish is a one-second round trip (measured: 1.02 s transfer for a
    // 469-token checkpoint), and it used to run inside the request that produced it. A cache write
    // does not make the request any better, so with NINFER_LMCACHE_ASYNC_WRITE it goes to a writer
    // thread and the request returns as soon as the checkpoint is copied.
    //
    // The copy is the price: the checkpoint owns its bytes, so handing it to the thread costs one
    // memcpy of kv_bytes (~2.8 MB, about a millisecond). That is the reason this can be done without
    // touching the engine's buffers or their lifetimes.
    //
    // Switch off (the default) is the old call, on the old thread, byte for byte.
    void store(std::span<const TokenId> prompt_tokens,
               const ninfer::CachedCheckpoint& checkpoint, uint64_t loop_key) override {
        const bool trace = std::getenv("NINFER_PUBLISH_PROBE") != nullptr;
        if (trace) {
            std::fprintf(stderr,
                         "[lmcache] store entered: ready=%d bridge=%d tokens=%zu disabled=%d "
                         "page_bytes=%zu kv=%zu\n",
                         ready_.load() ? 1 : 0, bridge_ != nullptr ? 1 : 0, prompt_tokens.size(),
                         write_disabled_.load(std::memory_order_relaxed) ? 1 : 0,
                         checkpoint.page_bytes, checkpoint.kv_bytes.size());
            std::fflush(stderr);
        }
        if (!ready_.load() || bridge_ == nullptr || prompt_tokens.empty()) { return; }
        if (write_disabled_.load(std::memory_order_relaxed)) { return; }
        if (checkpoint.page_bytes == 0 || checkpoint.kv_bytes.empty()) { return; }
        // A store larger than the cache can hold evicts what it just wrote. Measured: a 2.55 GB
        // checkpoint against a 4 GB L1 crossed the 80% watermark while it was still arriving, and the
        // next lookup found 1244 of 1278 chunks gone -- the cache had spent the bandwidth to become
        // incoherent. Refusing keeps entries whole, and the limit is half the L1 the server was told
        // about (NINFER_LMCACHE_L1_MB, default 6144), so one entry can never be the whole cache. The
        // server's own LRU (trigger 0.8, evict 0.2) then decides between entries that do fit.
        const std::size_t store_bytes =
            checkpoint.kv_bytes.size() + [&checkpoint] {
                std::size_t total = 0;
                for (const std::string& shard : checkpoint.state_shards) { total += shard.size(); }
                return total;
            }();
        if (store_bytes > store_entry_limit_bytes()) {
            if (!too_big_told_.exchange(true)) {
                std::fprintf(stderr,
                             "[lmcache] store refused: %.1f MiB is over the %.1f MiB entry limit "
                             "(half of NINFER_LMCACHE_L1_MB); this prefix stays uncached\n",
                             static_cast<double>(store_bytes) / 1048576.0,
                             static_cast<double>(store_entry_limit_bytes()) / 1048576.0);
                std::fflush(stderr);
            }
            return;
        }
        ++stores_;
        // Q70/13.4: the second half of the hit-rate shutdown. A write costs bytes and a round trip;
        // it only pays if something reads it back. Eight lookups with zero restores is not a ratio
        // threshold, it is the state "this process has never been served by the cache"; continuing
        // to fill it in that state is cost with no measured return. The switch is opt-in so the
        // default cache still fills before its first reader arrives.
        if (std::getenv("NINFER_LMCACHE_AUTO_OFF") != nullptr && fetches_.load() >= 8 &&
            hits_.load() == 0) {
            bool expected = false;
            if (write_disabled_.compare_exchange_strong(expected, true)) {
                std::fprintf(stderr,
                             "[lmcache] writes disabled: %llu fetch(es), 0 hit(s), %llu store(s) - "
                             "the cache has never answered a lookup\n",
                             static_cast<unsigned long long>(fetches_.load()),
                             static_cast<unsigned long long>(stores_.load()));
                std::fflush(stderr);
            }
            return;
        }
        std::call_once(writer_once_, [this] {
            // Read once, at the first store: a cache either writes behind the request or in front of
            // it, and flipping mid-run would make the two indistinguishable in a log.
            //
            // Behind the request is the default, because a cache write does not make the request
            // any better. Measured on a cold 163k prompt (RTX 4090, 256K): the prefill's boundary
            // phase was 40.1 s with the store in the request's path and 6.8 s behind it, and the
            // whole request 142.9 s vs 109.3 s. The price is one extra copy of the checkpoint in
            // host memory (2.5 GB at 163k), so the switch stays available for a machine that cannot
            // afford it: NINFER_LMCACHE_ASYNC_WRITE=0 puts the store back in front.
            const char* async_flag = std::getenv("NINFER_LMCACHE_ASYNC_WRITE");
            async_write_            = !(async_flag != nullptr && std::atoi(async_flag) == 0);
            if (async_write_) { writer_ = std::thread([this] { write_loop(); }); }
        });
        // A record is chunk-addressed and a conversation only ever appends, so the chunks this turn
        // shares with one already stored need not travel again. `registry_` is the index of exactly
        // that: the longest prefix this process knows the cache can answer. Publishing only the tail
        // turns a growth turn from "the whole run" into "the new chunk(s) plus the state image".
        //
        // A stale entry costs a miss, never wrong KV: the store names absolute chunk indices, and a
        // retrieve still has to find every chunk of its key.
        std::size_t first_chunk = 0;
        // The local registry is token-only, so an incremental tail publish would silently omit
        // leading chunks that were stored under another loop mode's cache_salt. With an adapter
        // active always publish the whole run (loop_key==0 keeps the historical optimization).
        if (loop_key == 0) {
            const auto known = registry_.longest_prefix(prompt_tokens);
            if (known) {
            const auto chunk_tokens = static_cast<std::size_t>(chunk_tokens_);
            if (chunk_tokens != 0) { first_chunk = *known / chunk_tokens; }
            }
        }
        // v2 keeps the whole KV run under every pass slot's salt: an extra pass slot has no
        // independent prefix registry, so an incremental slice could leave its leading chunks
        // absent. Full stores keep slot p's key readable by the same LMCache lookup as slot 0.
        if (state_v2_) { first_chunk = 0; }
        const auto total_chunks =
            chunk_bytes_ == 0 ? 0 : checkpoint.kv_bytes.size() / chunk_bytes_;
        if (std::getenv("NINFER_PUBLISH_PROBE") != nullptr) {
            std::fprintf(stderr,
                         "[lmcache] store path: first_chunk %zu, total_chunks %zu, async %d, "
                         "kv %zu B, state_shards %zu\n",
                         first_chunk, total_chunks, async_write_ ? 1 : 0, checkpoint.kv_bytes.size(),
                         checkpoint.state_shards.size());
            std::fflush(stderr);
        }
        if (first_chunk >= total_chunks) {
            // Nothing new to say: the cache already holds every whole chunk this checkpoint has.
            if (std::getenv("NINFER_PUBLISH_PROBE") != nullptr) {
                std::fprintf(stderr, "[lmcache] store skipped: nothing past chunk %zu\n",
                             first_chunk);
                std::fflush(stderr);
            }
            return;
        }
        if (!async_write_) {
            const auto wal_path = wal_.append(prompt_tokens, checkpoint, loop_key);
            const auto started  = std::chrono::steady_clock::now();
            // One message carrying 2.5 GB is not answered by the server: measured on a 163k prefix,
            // the bytes went out at 213 MiB/s and the reply never arrived. A part therefore carries
            // a bounded slice of the run. The server's grouped path maps each part's own chunk
            // indices onto the key, so a part may cover any contiguous subset; only the last part
            // carries the state image, because that belongs to the trailing chunk.
            const std::size_t part_bytes =
                std::max<std::size_t>(1, chunk_bytes_ == 0 ? 0 : publish_part_bytes() / chunk_bytes_);
            bool written    = true;
            std::size_t part = 0;
            std::size_t parts_sent = 0;
            // One id for every part of this store; see publish_job for why.
            const std::string store_request_id =
                "put-" + std::to_string(instance_tag_) + "-" + std::to_string(++sequence_);
            for (std::size_t begin = first_chunk; begin < total_chunks;
                 begin += part_bytes, ++part) {
                const std::size_t end  = std::min(total_chunks, begin + part_bytes);
                const bool last        = end == total_chunks;
                if (!publish_job(prompt_tokens, checkpoint, begin, end, last, part,
                                 store_request_id, loop_key)) {
                    written = false;
                    break;
                }
                ++parts_sent;
            }
            const double seconds =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
            if (std::getenv("NINFER_PUBLISH_PROBE") != nullptr) {
                std::fprintf(stderr, "[lmcache] store split into %zu part(s) of %zu chunk(s)\n",
                             parts_sent, part_bytes);
                std::fflush(stderr);
            }
            if (seconds >= 0.2) {
                // The synchronous publish runs on the engine's own thread, so this number is time the
                // request (or the boundary that produced the checkpoint) actually waits.
                //
                // The byte count is the WHOLE wire payload: the KV chunks this call carries plus the
                // state image. The state image is ~147 MiB and does not shrink with the prefix, so
                // counting only the KV (as this line used to) makes a small store look like a large
                // fixed overhead - that is exactly how a 28 MiB store at 150 MB/s came to be read as
                // "1.1 s of fixed cost".
                const auto state_bytes = [&checkpoint] {
                    std::size_t total = 0;
                    for (const std::string& shard : checkpoint.state_shards) { total += shard.size(); }
                    return total;
                }();
                const auto sent_kv   = first_chunk < total_chunks
                                           ? checkpoint.kv_bytes.size() - first_chunk * chunk_bytes_
                                           : std::size_t{0};
                const auto kv_mib    = static_cast<double>(sent_kv) / (1024.0 * 1024.0);
                const auto state_mib = static_cast<double>(state_bytes) / (1024.0 * 1024.0);
                const auto total_mib = kv_mib + state_mib;
                std::fprintf(stderr,
                             "[lmcache] store %.1f MiB in %.3f s (%.0f MiB/s) | kv %.1f + state %.1f "
                             "MiB | chunk %zu of %zu | %zu token(s) | %zu part(s) | ok=%d\n",
                             total_mib, seconds, total_mib / std::max(seconds, 1e-6), kv_mib, state_mib,
                             first_chunk, total_chunks, prompt_tokens.size(), parts_sent,
                             written ? 1 : 0);
                std::fflush(stderr);
            }
            if (written) { wal_.complete(wal_path); }
            return;
        }
        {
            std::lock_guard<std::mutex> guard(write_mutex_);
            // A writer that cannot keep up must not grow without bound: a dropped write costs one
            // future miss, while an unbounded queue costs the process. Counted, never silent.
            if (writes_.size() >= kMaxPendingWrites) {
                ++dropped_writes_;
                return;
            }
            // And bounded by BYTES, not only by count. A queued write already owns its payload
            // (2545 MiB for one 163k checkpoint), so eight of them is 20 GiB of host memory that
            // nothing else can reclaim. Measured: two such payloads in flight, while the next
            // request restored the same prefix and exported its own copy, ended in `bad allocation`
            // on the serving lane (req failed, HTTP 500). One large payload at a time is the shape
            // that fits: the second store of a request is the finish-time record of a prefix the
            // first store already carries at chunk granularity.
            if (pending_write_bytes_ + store_bytes > write_queue_bytes()) {
                ++dropped_writes_;
                ++dropped_writes_bytes_;
                if (std::getenv("NINFER_PUBLISH_PROBE") != nullptr) {
                    std::fprintf(stderr,
                                 "[lmcache] store queued refused: %.1f MiB would exceed the %.1f MiB "
                                 "ceiling (%.1f MiB already resident); this store is skipped\n",
                                 static_cast<double>(store_bytes) / 1048576.0,
                                 static_cast<double>(write_queue_bytes()) / 1048576.0,
                                 static_cast<double>(pending_write_bytes_) / 1048576.0);
                    std::fflush(stderr);
                }
                return;
            }
            pending_write_bytes_ += store_bytes;
            // 13.4: the record is written before the job becomes queued, so "accepted" and
            // "recoverable" are the same instant. A crash between here and the publish leaves a
            // file that the next start replays.
            writes_.push_back(Job{std::vector<TokenId>(prompt_tokens.begin(), prompt_tokens.end()),
                                  checkpoint, wal_.append(prompt_tokens, checkpoint, loop_key),
                                  first_chunk,
                                  store_bytes, loop_key});
        }
        write_cv_.notify_one();
    }

    // Q64: the explicit exit. This is the same body the destructor used to run inline; the only
    // change is that it is now reachable without ending the process, which is what verifying
    // "writer stopped" required. Draining is still not attempted: a stopped writer drops its last
    // queued writes by design, and the counters say how many.
    void stop() override {
        std::size_t pending = 0;
        {
            std::lock_guard<std::mutex> guard(write_mutex_);
            if (write_stop_) { return; }
            pending     = writes_.size();
            write_stop_ = true;
        }
        write_cv_.notify_all();
        if (writer_.joinable()) { writer_.join(); }
        // Printed once, on the way out: a writer that silently lost its last writes looks exactly
        // like a cache that had nothing to say.
        if (async_write_ && (written_ != 0 || dropped_writes_ != 0 || pending != 0)) {
            std::fprintf(stderr, "[lmcache] writer stopped: written=%llu dropped=%llu pending=%llu\n",
                         static_cast<unsigned long long>(written_),
                         static_cast<unsigned long long>(dropped_writes_),
                         static_cast<unsigned long long>(pending));
            if (dropped_writes_bytes_ != 0) {
                std::fprintf(stderr, "[lmcache] writer stopped: %llu of the drops were the host byte "
                             "ceiling (%.1f MiB)\n",
                             static_cast<unsigned long long>(dropped_writes_bytes_),
                             static_cast<double>(write_queue_bytes()) / 1048576.0);
            }
            std::fprintf(stderr, "[lmcache] lookups fetches=%llu hits=%llu misses=%llu stores=%llu\n",
                         static_cast<unsigned long long>(fetches_.load()),
                         static_cast<unsigned long long>(hits_.load()),
                         static_cast<unsigned long long>(misses_.load()),
                         static_cast<unsigned long long>(stores_.load()));
            std::fflush(stderr);
        }
    }

    ~LmcacheBackend() override { stop(); }

    struct Job {
        std::vector<TokenId> tokens;
        ninfer::CachedCheckpoint checkpoint;
        std::filesystem::path wal_path;
        std::size_t first_chunk = 0;
        std::size_t bytes       = 0; // what this payload costs while it waits / transfers
        std::uint64_t loop_key  = 0;
    };

    void write_loop() {
        for (;;) {
            Job job;
            {
                std::unique_lock<std::mutex> lock(write_mutex_);
                write_cv_.wait(lock, [this] { return write_stop_ || !writes_.empty(); });
                if (writes_.empty()) {
                    if (write_stop_) { return; }
                    continue;
                }
                job = std::move(writes_.front());
                writes_.pop_front();
            }
            const auto started = std::chrono::steady_clock::now();
            // The writer thread must never let an exception escape: an uncaught exception in a
            // std::thread function calls terminate(), which is a whole-process fast-fail.
            // Measured 2026-11-25 (0xC0000409, subcode 7 FAST_FAIL_FATAL_APP_EXIT): a 1.35 GB
            // export under memory pressure threw bad_alloc inside publish_parts and took the
            // engine down mid-load, turning every in-flight request into a reset connection.
            // A store that cannot be held is a lost cache entry; the request that produced it
            // has already completed.
            bool written = false;
            try {
                written =
                    publish_parts(job.tokens, job.checkpoint, job.first_chunk, job.loop_key);
            } catch (const std::bad_alloc&) {
                std::fprintf(stderr,
                             "[lmcache] store skipped: host allocation failed (%zu token(s), "
                             "%.1f MiB)\n",
                             job.tokens.size(),
                             static_cast<double>(job.checkpoint.kv_bytes.size()) / (1024.0 * 1024.0));
                std::fflush(stderr);
            } catch (const std::exception& error) {
                std::fprintf(stderr, "[lmcache] store skipped: %s\n", error.what());
                std::fflush(stderr);
            }
            const double seconds =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
            if (const auto state_bytes = [&job] {
                    std::size_t total = 0;
                    for (const std::string& shard : job.checkpoint.state_shards) {
                        total += shard.size();
                    }
                    return total;
                }();
                seconds >= 0.2 || !written) {
                // Same facts as the synchronous path, over the same payload: KV plus the state image,
                // which is ~147 MiB whatever the prefix is.
                const auto kv_mib    = static_cast<double>(job.checkpoint.kv_bytes.size()) /
                                       (1024.0 * 1024.0);
                const auto state_mib = static_cast<double>(state_bytes) / (1024.0 * 1024.0);
                const auto total_mib = kv_mib + state_mib;
                std::fprintf(stderr,
                             "[lmcache] store(async) %.1f MiB in %.3f s (%.0f MiB/s) | kv %.1f + "
                             "state %.1f MiB | %zu token(s) | ok=%d%s%s\n",
                             total_mib, seconds, total_mib / std::max(seconds, 1e-6), kv_mib,
                             state_mib, job.tokens.size(), written ? 1 : 0, written ? "" : " | ",
                             written ? "" : bridge_->error().c_str());
                std::fflush(stderr);
            }
            if (written) { wal_.complete(job.wal_path); }
            {
                // The payload is released here, not when the job is taken from the queue: it stays
                // alive for the whole transfer, which is what the ceiling has to account for.
                std::lock_guard<std::mutex> guard(write_mutex_);
                pending_write_bytes_ -= std::min(pending_write_bytes_, job.bytes);
            }
        }
    }

    // What the queued (and in-flight) writes may hold between them. This is a ceiling on resident
    // payloads, never a read-ahead window: each job already owns its bytes, so the only question is
    // how many of them the box can afford at once. Default 4 GiB holds one 163k checkpoint (2545 MiB)
    // and one 256k one (about 4 GiB) on its own, and never two together. NINFER_LMCACHE_QUEUE_MB
    // overrides it.
    [[nodiscard]] static std::size_t write_queue_bytes() {
        constexpr std::size_t kDefault = 4ULL * 1024 * 1024 * 1024;
        const char* value = std::getenv("NINFER_LMCACHE_QUEUE_MB");
        if (value == nullptr || *value == '\0') { return kDefault; }
        const long parsed = std::strtol(value, nullptr, 10);
        if (parsed <= 0) { return kDefault; }
        return static_cast<std::size_t>(parsed) * 1024ULL * 1024ULL;
    }

    // The async path used to hand the whole run to publish_job() in one message, while the
    // synchronous path split it. The server does not answer a message that carries a whole 163k
    // checkpoint: measured `publish failed | 1278 chunk(s) | 2512650240 byte(s) | receive failed:
    // Resource temporarily unavailable` after 35.9 s, with the payload held in host memory for the
    // whole time. The defect was invisible while publishes of that size were refused upstream, and
    // it is the reason a queued 2.5 GiB publish must be split exactly like a synchronous one: the
    // part size is the range the server answers quickly (0.42-1.24 s per 64 MiB part).
    bool publish_parts(std::span<const TokenId> prompt_tokens,
                       const ninfer::CachedCheckpoint& checkpoint, std::size_t first_chunk,
                       std::uint64_t loop_key) {
        if (state_v2_) { first_chunk = 0; }
        const std::size_t total_chunks =
            chunk_bytes_ == 0 ? 0 : checkpoint.kv_bytes.size() / chunk_bytes_;
        const std::size_t part_chunks =
            std::max<std::size_t>(1, chunk_bytes_ == 0 ? 1 : publish_part_bytes() / chunk_bytes_);
        // One id for every part of this store; see publish_job for why.
        const std::string store_request_id =
            "put-" + std::to_string(instance_tag_) + "-" + std::to_string(++sequence_);
        for (std::size_t begin = first_chunk, part = 0; begin < total_chunks;
             begin += part_chunks, ++part) {
            const std::size_t end  = std::min(total_chunks, begin + part_chunks);
            const bool last        = end == total_chunks;
            if (!publish_job(prompt_tokens, checkpoint, begin, end, last, part, store_request_id,
                             loop_key)) {
                return false;
            }
        }
        return true;
    }

    // The body that used to be store(): unchanged, so the async path is the same code, on another
    // thread. Returns whether the server accepted the publish, which is also whether the WAL record
    // may be removed.
    // `first_chunk` is the first chunk of this run the cache does not already hold; the payload then
    // carries [first_chunk, end) and names those absolute indices. Zero means "publish the whole run",
    // which is what every caller did before this parameter existed.
    // Bytes per store message. One 163k checkpoint is 2.5 GB, and the server does not answer a
    // message that large: measured 64.7 s for a single 2.5 GB store at 4 GB L1, against 0.42-1.24 s
    // per 64 MB part at 6 GB (38 parts, about 20 s in total). The part size therefore follows the
    // same rule as the restore split -- keep every message in the range the server answers quickly.
    // NINFER_PUBLISH_PART_MB overrides it.
    // Largest checkpoint this client will hand to the server, as half of the server's L1. The client
    // does not query the server for its size, so the operator states it once; the default matches the
    // production launch (--l1-size-gb 12, tools/console/l3_lmcache.sh). It was 6144 while that launch
    // was 6 GB: the client's idea of the tier has to move with the tier, or a 163k checkpoint (2687
    // MiB) is either refused up front or - worse - admitted against a tier too small to keep it.
    [[nodiscard]] static std::size_t store_entry_limit_bytes() {
        std::size_t l1_mib = 12288;
        if (const char* value = std::getenv("NINFER_LMCACHE_L1_MB");
            value != nullptr && *value != '\0') {
            const long parsed = std::strtol(value, nullptr, 10);
            if (parsed > 0) { l1_mib = static_cast<std::size_t>(parsed); }
        }
        return (l1_mib / 2) << 20;
    }

    [[nodiscard]] static std::size_t publish_part_bytes() {        constexpr std::size_t kDefault = 64ULL * 1024 * 1024;
        const char* value = std::getenv("NINFER_PUBLISH_PART_MB");
        std::size_t resolved = kDefault;
        if (value != nullptr && *value != '\0') {
            const long parsed = std::strtol(value, nullptr, 10);
            if (parsed > 0) { resolved = static_cast<std::size_t>(parsed) * 1024ULL * 1024ULL; }
        }
        if (std::getenv("NINFER_PUBLISH_PROBE") != nullptr) {
            std::fprintf(stderr, "[publish] part_bytes=%zu (default=%zu env=%s)\n", resolved,
                         kDefault, value == nullptr ? "<unset>" : value);
            std::fflush(stderr);
        }
        return resolved;
    }

    bool publish_job(std::span<const TokenId> prompt_tokens,
                     const ninfer::CachedCheckpoint& checkpoint, std::size_t first_chunk = 0,
                     std::size_t chunk_end = std::numeric_limits<std::size_t>::max(),
                     bool with_state = true, std::size_t part = 0,
                     const std::string& store_request_id = std::string(),
                     std::uint64_t loop_key = 0) {
        // Every early return below drops a checkpoint silently, and a dropped store is invisible from
        // the engine side: the request already answered and the next lookup simply misses. The probe
        // names which guard fired, because "the cache never has it" has been three different bugs.
        const bool probe = std::getenv("NINFER_PUBLISH_PROBE") != nullptr;
        const auto refuse = [probe](const char* why) {
            if (probe) {
                std::fprintf(stderr, "[publish] job refused: %s\n", why);
                std::fflush(stderr);
            }
            return false;
        };
        if (!ready_.load() || bridge_ == nullptr || prompt_tokens.empty()) {
            return refuse("not ready, no bridge, or no tokens");
        }
        if (checkpoint.page_bytes == 0 || checkpoint.kv_bytes.empty()) {
            return refuse("checkpoint has no pages or no bytes");
        }
        if (checkpoint.sidecar.size() > sidecar_capacity_) {
            return refuse("PLE/QSA sidecar does not fit the registered LMCache state capacity "
                          "(raise NINFER_LMCACHE_SIDECAR_MB or store a shorter prefix)");
        }

        // Only whole chunks can be addressed, so the key and the KV group stay chunk-aligned. The
        // partial trailing chunk is not thrown away any more: it rides in the state object (L7-b).
        //
        // Two counts decide the payload, and they are not the same number: how many chunks the export
        // holds, and how many the prompt can address. The key is truncated from the prompt, so the
        // KV payload has to be cut to the same count -- otherwise the envelope carries more tensors
        // than the key has chunks and the server refuses the whole store. Measured on a 474-token
        // prompt: the checkpoint covered 467 tokens (8 pages, 4 chunks) while the key ended at 384
        // (3), and the server answered "Inline tensor group 0 chunk index out of range (chunks=3)".
        // The publish was lost silently; only a cross-process retrieve would have shown it.
        const std::size_t chunk_bytes_total = chunk_bytes_;
        if (chunk_bytes_total == 0 || chunk_tokens_ == 0 || page_bytes_ == 0 || page_tokens_ == 0) {
            return refuse("cache geometry is not populated");
        }
        // Q64 2d-2b-4: the layout arithmetic lives in core/lmcache_layout.h so the store side and the
        // restore side cannot drift apart. This call computes exactly what the inline block did.
        const auto plan = ninfer::core::lmcache::plan_payload(
            checkpoint.kv_bytes.size(), checkpoint.valid_tokens, checkpoint.frontier,
            prompt_tokens.size(), chunk_bytes_total, chunk_tokens_, page_bytes_, page_tokens_);
        if (plan.chunks == 0 || plan.valid_tokens == 0) { return refuse("plan has no chunks or no valid tokens"); }
        const std::size_t payload_chunks = plan.payload_chunks;
        const std::size_t addressable    = prompt_tokens.size() / chunk_tokens_;
        const std::size_t chunks         = plan.chunks;
        const std::size_t complete       = plan.complete;
        const std::size_t covered        = plan.covered;
        const std::size_t tail_begin     = plan.tail_begin;
        const std::size_t tail_capacity  = plan.tail_capacity;
        const std::uint32_t valid_tokens = plan.valid_tokens;

        if (valid_tokens > covered) {
            std::fprintf(stderr,
                         "[lmcache] publish covers %zu of %zu token(s) (%zu of %zu chunk(s)) "
                         "+ the %zu-token tail\n",
                         static_cast<std::size_t>(valid_tokens), prompt_tokens.size(), chunks,
                         payload_chunks, static_cast<std::size_t>(valid_tokens) - covered);
        } else if (addressable < payload_chunks) {
            // Not silent: the key truncated the prefix, and this export had nothing past the last
            // chunk to carry. The tail is then prefilled again on reuse.
            std::fprintf(stderr,
                         "[lmcache] publish covers %zu of %zu token(s) (%zu of %zu chunk(s)); "
                         "no tail past the last chunk\n",
                         covered, prompt_tokens.size(), chunks, payload_chunks);
        }

        ninfer::core::lmcache::BridgeKey key;
        key.tokens.assign(prompt_tokens.begin(), prompt_tokens.end());
        key.cache_salt = cache_salt_for(loop_key);
        // All parts of one store share a request id. The server builds chunk hashes on a per-request
        // chain (measured earlier: the rolling hash is not reset when the token buffer is replaced),
        // so parts written under different ids could name different objects for the same tokens - the
        // data lands in L1 and every later lookup still misses. Store parts are sent in sequence, so
        // sharing the id does not contend the way parallel retrieves did.
        key.request_id = store_request_id.empty()
                             ? "put-" + std::to_string(instance_tag_) + "-" +
                                   std::to_string(++sequence_)
                             : store_request_id;

        std::string state;
        std::vector<std::byte> payload;
        std::vector<std::vector<std::byte>> v2_shards;
        std::size_t v2_passes = 1;
        if (with_state) {
            for (const std::string& shard : checkpoint.state_shards) { state += shard; }
            if (state.size() != image_bytes_) {
                if (probe) {
                    std::fprintf(
                        stderr, "[publish] job refused: state is %zu B, the registered image is %zu B\n",
                        state.size(), image_bytes_);
                    std::fflush(stderr);
                }
                return false;
            }
            // [u32 valid_tokens][state image][tail chunk]. The tail region is zero when the real
            // length does not reach past the last addressable chunk, so a reader can slice it blind.
            const std::size_t carried = valid_tokens > covered ? tail_capacity : 0;
            const std::span<const std::byte> tail =
                carried == 0 ? std::span<const std::byte>{}
                             : std::span<const std::byte>(checkpoint.kv_bytes.data() + tail_begin,
                                                          carried);
            if (state_v2_) {
                // v2: one fixed-shape shard per state pass slot. The tail region stays a whole
                // chunk so plan_restore sees the same geometry as v1; only the shard's actual
                // carried pages are copied into its front (the rest is zero padding).
                std::vector<std::byte> tail_region(chunk_bytes_total, std::byte{0});
                if (!tail.empty()) { std::copy(tail.begin(), tail.end(), tail_region.begin()); }
                std::string v2_error;
                auto shards = ninfer::core::lmcache::encode_state_v2_shards(
                    std::span<const std::byte>(reinterpret_cast<const std::byte*>(state.data()),
                                               state.size()),
                    std::span<const std::byte>(checkpoint.sidecar.data(),
                                               checkpoint.sidecar.size()),
                    tail_region, valid_tokens, image_bytes_, v2_sidecar_bytes_, &v2_error);
                if (!shards) {
                    std::fprintf(stderr, "[lmcache] publish v2 refused: %s\n", v2_error.c_str());
                    std::fflush(stderr);
                    return false;
                }
                if (shards->size() > v2_slots_) {
                    std::fprintf(stderr,
                                 "[lmcache] publish v2 refused: record has %zu pass shard(s), "
                                 "the group registered %u slot(s)\n",
                                 shards->size(), v2_slots_);
                    std::fflush(stderr);
                    return false;
                }
                v2_shards = std::move(*shards);
                v2_passes = v2_shards.size();
            } else {
                payload = ninfer::core::lmcache::encode_state_object(
                    std::span<const std::byte>(reinterpret_cast<const std::byte*>(state.data()),
                                               state.size()),
                    valid_tokens, tail, chunk_bytes_total,
                    std::span<const std::byte>(checkpoint.sidecar.data(),
                                               checkpoint.sidecar.size()),
                    sidecar_capacity_);
            }
        }
        if (state_v2_ && !with_state && !checkpoint.sidecar.empty()) {
            // KV-only parts still have to cover every pass slot's key: the server's lookup has to
            // see the whole run under each slot salt, not just the trailing chunk. The sidecar's
            // loop count says how many slots this checkpoint uses.
            const auto sidecar = ninfer::core::lmcache::decode_sidecar(
                std::span<const std::byte>(checkpoint.sidecar.data(), checkpoint.sidecar.size()));
            if (!sidecar) {
                std::fprintf(stderr, "[lmcache] publish v2 refused: source sidecar is malformed\n");
                std::fflush(stderr);
                return false;
            }
            v2_passes = sidecar->loop_passes == 0 ? 1 : 1 + sidecar->loop_passes;
        }
        if (state_v2_ && v2_passes > v2_slots_) {
            std::fprintf(stderr,
                         "[lmcache] publish v2 refused: record has %zu pass slot(s), the group "
                         "registered %u slot(s)\n",
                         v2_passes, v2_slots_);
            std::fflush(stderr);
            return false;
        }

        // No backend-wide lock: publish_parts runs on the writer thread and Bridge::publish leases
        // its own connection. Taking the backend lock here serialised the restore path behind an
        // 8.7 s upload.
        // Slice on a chunk boundary: `complete` is a whole number of chunks, and `first_chunk` counts
        // them, so the span stays aligned and the indices handed to the server are its own.
        const std::size_t begin_byte = std::min(complete, first_chunk * chunk_bytes_total);
        const std::size_t end_chunk  = std::min(chunk_end, complete / chunk_bytes_total);
        const std::size_t end_byte   = end_chunk * chunk_bytes_total;
        // Every chunk this part could carry is already in the cache: the request that produced this
        // checkpoint had just restored the same prefix, so the registry named its own chunk count.
        // Nothing to send is success - it used to fall through to the bridge with an empty span,
        // which the bridge rejects as "not a whole number of chunks", and a perfectly good store
        // was counted (and logged) as a failure.
        if (end_byte <= begin_byte) { return true; }
        if (probe) {
            std::fprintf(stderr,
                         "[publish] part %zu: chunk [%zu,%zu) of %zu, bytes [%zu,%zu), state=%d\n",
                         part, first_chunk, end_chunk, complete / chunk_bytes_total, begin_byte,
                         end_byte, with_state ? 1 : 0);
            std::fflush(stderr);
        }
        const std::span<const std::byte> kv_slice(checkpoint.kv_bytes.data() + begin_byte,
                                                  end_byte - begin_byte);
        bool written = false;
        if (state_v2_) {
            const std::span<const std::byte> shard0 =
                with_state ? std::span<const std::byte>(v2_shards[0].data(), v2_shards[0].size())
                           : std::span<const std::byte>{};
            written = bridge_->publish_v2(key, kv_slice, 0, shard0,
                                          static_cast<std::int64_t>(first_chunk), with_state);
            if (written) {
                // Extra pass shards live under their own slot salt and get the same KV slice as
                // slot 0, because LMCache's lookup is per whole key and keys include the salt.
                // Only the final part carries each slot's state shard.
                for (std::size_t pass = 1; pass < v2_passes; ++pass) {
                    const std::span<const std::byte> pass_state =
                        with_state ? std::span<const std::byte>(v2_shards[pass].data(),
                                                                v2_shards[pass].size())
                                   : std::span<const std::byte>{};
                    if (!bridge_->publish_v2(key, kv_slice, static_cast<std::uint32_t>(pass),
                                             pass_state,
                                             static_cast<std::int64_t>(first_chunk), with_state)) {
                        written = false;
                        std::fprintf(stderr, "[lmcache] publish v2 failed at slot %zu | %s\n", pass,
                                     bridge_->error().c_str());
                        std::fflush(stderr);
                        break;
                    }
                }
            }
        } else {
            std::span<const std::byte> state_slice;
            if (with_state) {
                state_slice = std::span<const std::byte>(payload.data(), payload.size());
            }
            written = bridge_->publish(key, kv_slice, state_slice,
                                       static_cast<std::int64_t>(first_chunk), with_state);
        }
        if (!written) {
            // A publish that fails is invisible from the engine side: the request already answered,
            // and the next lookup simply misses. That is why "the cache never answers" survived this
            // long - print the reason the bridge kept.
            std::fprintf(stderr, "[lmcache] publish failed | %zu chunk(s) | %zu byte(s) | %s\n",
                         static_cast<std::size_t>(chunks), static_cast<std::size_t>(complete),
                         bridge_->error().c_str());
            std::fflush(stderr);
        }
        if (written) {
            // Q54: remember which prefix lengths this entry answers for. The frontier and the real
            // committed length are different numbers (388 vs 397 in the measured case), and a longer
            // request has to be able to name either one.
            const std::vector<std::int64_t> sequence(prompt_tokens.begin(), prompt_tokens.end());
            if (valid_tokens != 0 && valid_tokens <= sequence.size()) {
                registry_.record(sequence, valid_tokens);
            }
            if (checkpoint.frontier != 0 && checkpoint.frontier <= sequence.size()) {
                registry_.record(sequence, checkpoint.frontier);
            }
        }
        return written;
    }

private:
    std::unique_ptr<ninfer::core::lmcache::Bridge> bridge_;
    // Old v1 whole-state entries stay readable in v2 mode through a second registration with the
    // v1 state shape and base salt. One connection is enough for the fallback.
    std::unique_ptr<ninfer::core::lmcache::Bridge> bridge_v1_;
    // Q54: which prefix lengths this process knows the cache can answer. Written on store and on a
    // successful restore, read by fetch before it spends a lookup timeout.
    ninfer::core::lmcache::PrefixRegistry registry_;
    // 13.4: write replay. Inert unless NINFER_LMCACHE_WAL_DIR names a directory.
    ninfer::core::lmcache::CheckpointWriteAheadLog wal_;
    // No backend-wide lock. The step-1 reasoning ("a socket is not thread-safe, so every user takes
    // this") stopped holding once publishing moved to the writer thread: the lock then covered an
    // entire ZMQ round trip, and a 1.1 GB upload held it for 8.7 s while admission restores queued
    // behind it - the scheduler took no pass for 20 s. Bridge serialises per call instead
    // (Pool::acquire leases one connection; the error slot is per thread).
    // 2d-2h: the writer and its queue. Every field below is inert unless NINFER_LMCACHE_ASYNC_WRITE
    // was set at the first store; with the switch off the thread is never created and the queue never
    // holds anything, so the synchronous path is the one that was measured.
    static constexpr std::size_t kMaxPendingWrites = 8;
    std::once_flag writer_once_;
    std::thread writer_;
    std::mutex write_mutex_;
    std::condition_variable write_cv_;
    std::deque<Job> writes_;
    bool write_stop_   = false;
    bool async_write_  = false;
    std::uint64_t written_        = 0;
    std::uint64_t dropped_writes_ = 0;
    // Split from dropped_writes_ because the two say different things: one is "the writer is behind
    // by too many entries", this one is "the box cannot hold another payload right now".
    std::uint64_t dropped_writes_bytes_ = 0;
    // Bytes of the payloads the queue is holding: waiting plus the one on the wire.
    std::size_t pending_write_bytes_ = 0;
    // 13.4: what the cache was asked and what it returned, so "stop writing" is a decision about
    // this process's traffic instead of a timer.
    std::atomic<std::uint64_t> fetches_{0};
    std::atomic<std::uint64_t> hits_{0};
    std::atomic<std::uint64_t> misses_{0};
    std::atomic<std::uint64_t> stores_{0};
    std::atomic<bool> write_disabled_{false};
    std::atomic<bool> too_big_told_{false};
    std::atomic<bool> ready_{false};
    std::atomic<std::uint64_t> sequence_{0};
    std::size_t page_bytes_ = 0;
    std::size_t page_tokens_ = 0;
    std::size_t image_bytes_ = 0;
    std::size_t chunk_bytes_ = 0;
    std::size_t chunk_tokens_ = 0;
    // Q54: fixed sidecar region inside the state object (0 = historical L7-b object, env off).
    std::size_t sidecar_capacity_ = 0;
    // Opt-in state v2 (NINFER_STATE_IMAGE_SLOT_MAJOR): per-pass shards instead of one whole state
    // object. v2_slots_ is the registered maximum number of pass slots (1 without loop passes).
    bool state_v2_ = false;
    std::uint32_t v2_slots_ = 1;
    std::size_t v2_tail_bytes_ = 0;
    std::size_t v2_sidecar_bytes_ = 0;
    std::uint32_t v2_header_parts_ = 2;
    std::uint32_t max_concurrency_ = 1;
    std::int64_t instance_tag_ =
        static_cast<std::int64_t>(std::chrono::system_clock::now().time_since_epoch().count());
    std::string cache_salt_;
    std::string error_;
};

}  // namespace

struct GenerationService::CheckpointCache {
    std::shared_ptr<LmcacheBackend> backend;
};
#else
struct GenerationService::CheckpointCache {};
#endif

GenerationService::~GenerationService() {
    stop_checkpoint_cache();
    checkpoint_cache_.reset();
}

void GenerationService::stop_checkpoint_cache() {
#if NINFER_HAVE_LMCACHE
    if (checkpoint_cache_ && checkpoint_cache_->backend) { checkpoint_cache_->backend->stop(); }
#endif
}

bool GenerationService::attach_checkpoint_cache() {
  #if !NINFER_HAVE_LMCACHE
  {
    auto state = ninfer::lmcache_policy_state_get();
    state.compiled = false;
    state.available = false;
    state.attached = false;
    state.mode = "local";
    state.selection_reason = "not_built";
    ninfer::lmcache_policy_state_update(state);
  }
  return false;
  #else
    // The switch was read at construction, where the backend had to exist so the engine could take
    // it in its options. No holder means it was off then.
  if (!checkpoint_cache_ || !checkpoint_cache_->backend) {
    auto state = ninfer::lmcache_policy_state_get();
    state.available = false;
    state.attached = false;
    state.mode = "local";
    if (state.policy == "off") {
      state.selection_reason = "off:explicit opt-out";
    } else {
      state.selection_reason = "local:no_backend";
    }
    ninfer::lmcache_policy_state_update(state);
    return false;
  }
  {
    auto state = ninfer::lmcache_policy_state_get();
    if (state.policy == "auto") {
      int probe_ms = 250;
      if (const char* text = std::getenv("NINFER_LMCACHE_PROBE_TIMEOUT_MS");
          text != nullptr && *text != '\0') {
        const int parsed = std::atoi(text);
        if (parsed > 0) probe_ms = parsed;
      }
      std::string probe_error;
      if (!ninfer::lmcache_tcp_probe(state.endpoint, probe_ms, probe_error)) {
        state.available = false;
        state.attached = false;
        state.mode = "local";
        state.last_error = probe_error;
        state.selection_reason = "auto:unreachable";
        ninfer::lmcache_policy_state_update(state);
        checkpoint_cache_.reset();
        std::fprintf(stderr,
                     "[lmcache] auto probe failed (%s) within %d ms: staying local (%s)\n",
                     state.endpoint.c_str(), probe_ms, probe_error.c_str());
        std::fflush(stderr);
        return false;
      }
    }
  }

    // L2: auto PLE sidecar is enabled only for a reachable auto-policy service. Explicit
    // TIER_PLE=0 has basis=env and is never overridden; recipe/env PLE already on stays as is.
    // This happens after the bounded probe and before backend configure (which reads TIER_PLE).
    {
        auto state = ninfer::lmcache_policy_state_get();
        if (state.policy == "auto" && state.tier_ple_basis == "unset" &&
            !state.tier_ple_requested) {
#ifdef _WIN32
            const int set = _putenv_s("NINFER_TIER_PLE", "1");
#else
            const int set = setenv("NINFER_TIER_PLE", "1", 1);
#endif
            if (set == 0) {
                state.tier_ple_requested = true;
                state.tier_ple_effective = "on";
                state.tier_ple_basis = "auto-lmcache";
                const char* loop_adapter = std::getenv("NINFER_LOOP_ADAPTER");
                const bool loop_configured =
                    loop_adapter != nullptr && *loop_adapter != '\0';
                state.t2_supported = loop_configured;
                state.t2_support = loop_configured ? "loop_adapter_ple_ready"
                                                   : "requires_loop_adapter";
                ninfer::lmcache_policy_state_update(state);
                std::fprintf(stderr,
                             "[lmcache] auto PLE sidecar enabled after reachable probe (%s)\n",
                             state.endpoint.c_str());
                std::fflush(stderr);
            }
        }
    }

    const ninfer::CacheGeometry geometry = cache_geometry();
    const int base_connections =
        static_cast<int>(
            ninfer::core::lmcache::default_lmcache_connections(geometry.max_concurrency));
    const int minimum_connections =
        static_cast<int>(
            ninfer::core::lmcache::lane_fetch_concurrency(geometry.max_concurrency));
    int connections = base_connections;
    if (const char* value = std::getenv("NINFER_LMCACHE_CONNECTIONS")) {
        const int parsed = std::atoi(value);
        if (parsed > 0) { connections = parsed; }
    }
    // A split restore runs one retrieve per part, so it needs one connection per part. With fewer,
    // the extra parts simply wait on the pool and the effective concurrency is the pool size -
    // measured: eight parts over four connections behaved like four. Raising this is safe because
    // the server binds one worker per ZMQ identity; the connection count is the real limit.
    if (const char* split = std::getenv("NINFER_RESTORE_SPLIT")) {
        const int parts = std::atoi(split);
        if (parts > connections) {
            std::fprintf(stderr,
                         "[lmcache] raising connections %d -> %d to match NINFER_RESTORE_SPLIT\n",
                         connections, parts);
            connections = parts;
        }
    }
    if (!checkpoint_cache_->backend->configure(geometry, load_summary().model_name, connections)) {
        // An eight-connection pool failed to register against this server (measured: "receive
        // failed: Resource temporarily unavailable" during REGISTER, while four connections attach
        // reliably). A cache that is off costs a full prefill on every request, so fall back to the
        // pool size that is known to work instead of leaving it disabled; the split is capped by
        // whatever actually opened.
        const std::string first_error = checkpoint_cache_->backend->error();
        if (connections > minimum_connections &&
            checkpoint_cache_->backend->configure(geometry, load_summary().model_name,
                                                  minimum_connections)) {
            std::fprintf(stderr,
                         "[lmcache] attach failed with %d connections (%s); fell back to %d\n",
                         connections, first_error.c_str(), minimum_connections);
            connections = minimum_connections;
            if (const char* split = std::getenv("NINFER_RESTORE_SPLIT")) {
                if (std::atoi(split) > connections) {
                    std::fprintf(stderr,
                                 "[lmcache] NINFER_RESTORE_SPLIT=%s exceeds %d connections; the "
                                 "extra parts will queue on the pool\n",
                                 split, connections);
                }
            }
  } else {
  std::fprintf(stderr, "[lmcache] could not attach (%s); the cache stays off\n",
  first_error.c_str());
  checkpoint_cache_.reset();
    {
    auto state = ninfer::lmcache_policy_state_get();
    if (state.tier_ple_basis == "auto-lmcache") {
        // Configure failed after a reachable probe: restore local PLE-off semantics instead
        // of leaving the auto-enabled sidecar active on a local fallback path.
#ifdef _WIN32
        (void)_putenv_s("NINFER_TIER_PLE", "");
#else
        (void)unsetenv("NINFER_TIER_PLE");
#endif
        state.tier_ple_requested = false;
        state.tier_ple_effective = "off";
        state.tier_ple_basis = "unset";
        state.t2_supported = false;
        state.t2_support = "requires_ple_sidecar";
    }
    state.available = false;
    state.attached = false;
    state.mode = "local";
    state.last_error = first_error;
    state.selection_reason = state.policy == "forced" ? "forced:attach_failed"
                                                       : "auto:unavailable";
    ninfer::lmcache_policy_state_update(state);
  }
  return false;
  }
    }
    const std::size_t chunk = checkpoint_cache_->backend->chunk_tokens();
    const std::size_t chunk_pages = chunk / static_cast<std::size_t>(geometry.page_tokens);
    const std::size_t chunk_bytes = chunk_pages * geometry.page_bytes;
  std::fprintf(stderr,
                 "[lmcache] attached | page %zu B, %lld token(s), chunk %zu token(s) "
                 "(= %zu page(s)) -- the server must run --chunk-size %zu;\n"
                 "          kv %s (tag %u, %u plane(s)), state %zu B "
                 "(= %zu B image + %zu B length + %zu B tail chunk), %d connection(s)\n",
            geometry.page_bytes, static_cast<long long>(geometry.page_tokens), chunk,
            chunk_pages, chunk,
            kv_format_name(geometry.kv_dtype_tag).data(), geometry.kv_dtype_tag,
            geometry.kv_planes,
            ninfer::core::lmcache::state_object_bytes(geometry.state_image_bytes, chunk_bytes),
            geometry.state_image_bytes, ninfer::core::lmcache::kStateLengthBytes, chunk_bytes,
            connections);
  if (checkpoint_cache_->backend->state_v2_active()) {
    std::fprintf(stderr,
                 "[lmcache] state v2: %u pass slot(s), shard %zu B = %zu B image + %zu B tail + "
                 "%zu B sidecar, per-slot salt, header fetch %u part(s); no whole-state padding\n",
                 checkpoint_cache_->backend->state_v2_slots(),
                 ninfer::core::lmcache::kStateShardHeaderBytes + geometry.state_image_bytes +
                     chunk_bytes + checkpoint_cache_->backend->state_v2_sidecar_bytes(),
                 geometry.state_image_bytes, chunk_bytes,
                 checkpoint_cache_->backend->state_v2_sidecar_bytes(),
                 checkpoint_cache_->backend->state_v2_header_parts());
    std::fflush(stderr);
  }
  {
    auto state = ninfer::lmcache_policy_state_get();
    state.available = true;
    state.attached = true;
    state.mode = "attached";
    state.last_error.clear();
    // L0 state leaves salt empty until an observable backend accessor is added; auto-attach only.
    state.cache_salt.clear();
    state.selection_reason = state.policy == "forced" ? "forced:attached" : "auto:attached";
    ninfer::lmcache_policy_state_update(state);
  }
  return true;
#endif
}

struct RequestCapacity {
    explicit RequestCapacity(std::size_t limit) : maximum(limit) {}

    std::mutex mutex;
    std::size_t active = 0;
    const std::size_t maximum;
};

struct RequestLifetime {
    RequestLifetime(std::shared_ptr<RequestCapacity> owner,
                    std::chrono::steady_clock::time_point begin,
                    std::chrono::steady_clock::time_point limit)
        : capacity(std::move(owner)), started(begin), deadline(limit) {}

    ~RequestLifetime() {
        std::lock_guard lock(capacity->mutex);
        --capacity->active;
    }

    std::shared_ptr<RequestCapacity> capacity;
    std::chrono::steady_clock::time_point started;
    std::chrono::steady_clock::time_point deadline;
};

ApiError request_error_to_api_error(const ninfer::RequestError& exception,
                                    std::string_view constraint_param,
                                    std::span<const std::string> tool_schema_params) {
    ApiError error;
    error.param   = "messages";
    error.message = exception.what();
    const auto tool_param = [&] {
        const std::string_view pointer = exception.pointer();
        const auto split               = pointer.find('/', 1);
        std::size_t index              = 0;
        if (pointer.starts_with('/') && split != std::string_view::npos) {
            const auto number = pointer.substr(1, split - 1);
            const auto parsed =
                std::from_chars(number.data(), number.data() + number.size(), index);
            if (parsed.ec == std::errc{} && parsed.ptr == number.data() + number.size() &&
                index < tool_schema_params.size() && !tool_schema_params[index].empty() &&
                (pointer.substr(split) == "/parameters" ||
                 pointer.substr(split).starts_with("/parameters/")))
                return tool_schema_params[index] + std::string(pointer.substr(split + 11));
        }
        return "tools" + exception.pointer();
    };
    switch (exception.kind()) {
    case ninfer::RequestErrorKind::InvalidToolOutput:
        error.status = 500;
        error.type   = "server_error";
        error.code   = "invalid_tool_output";
        error.param.clear();
        break;
    case ninfer::RequestErrorKind::InvalidToolConstraint:
        error.status = 400;
        error.code   = "invalid_tool_constraint";
        error.param  = tool_param();
        break;
    case ninfer::RequestErrorKind::InvalidGrammar:
    case ninfer::RequestErrorKind::InvalidChoice:
    case ninfer::RequestErrorKind::InvalidRegex:
    case ninfer::RequestErrorKind::ConstraintDeadEnd:
        error.status = 400;
        error.param  = constraint_param;
        error.code =
            exception.kind() == ninfer::RequestErrorKind::InvalidGrammar  ? "invalid_grammar"
            : exception.kind() == ninfer::RequestErrorKind::InvalidChoice ? "invalid_choice"
            : exception.kind() == ninfer::RequestErrorKind::InvalidRegex  ? "invalid_regex"
                                                                          : "constraint_dead_end";
        break;
    case ninfer::RequestErrorKind::InvalidJsonSchema:
    case ninfer::RequestErrorKind::UnsupportedJsonSchema:
    case ninfer::RequestErrorKind::UnsatisfiableJsonSchema:
        error.status = 400;
        error.param  = exception.source() == RequestErrorSource::Tools
                           ? tool_param()
                           : std::string(constraint_param) + exception.pointer();
        error.code = exception.kind() == ninfer::RequestErrorKind::InvalidJsonSchema
                         ? "invalid_json_schema"
                     : exception.kind() == ninfer::RequestErrorKind::UnsupportedJsonSchema
                         ? "unsupported_json_schema"
                         : "unsatisfiable_json_schema";
        break;
    case ninfer::RequestErrorKind::ContextLengthExceeded:
        error.status = 400;
        error.code   = "context_length_exceeded";
        break;
    case ninfer::RequestErrorKind::ThinkingBudgetCapacityInsufficient:
        error.param.clear();
        error.status = 400;
        error.code   = "thinking_budget_capacity_insufficient";
        break;
    case ninfer::RequestErrorKind::MediaBudgetExceeded:
        error.status = 400;
        error.code   = "media_budget_exceeded";
        break;
    case ninfer::RequestErrorKind::InvalidMedia:
        error.status = 400;
        error.code   = "invalid_media";
        break;
    case ninfer::RequestErrorKind::Overloaded:
        error.param.clear();
        error.status = 429;
        error.type   = "rate_limit_error";
        error.code   = "server_overloaded";
        break;
    case ninfer::RequestErrorKind::QueueTimeout:
        error.param.clear();
        error.status = 503;
        error.type   = "server_error";
        error.code   = "request_queue_timeout";
        break;
    case ninfer::RequestErrorKind::Cancelled:
        error.param.clear();
        error.status = 499;
        error.type   = "request_cancelled";
        error.code   = "client_disconnected";
        break;
    case ninfer::RequestErrorKind::Unavailable:
        error.param.clear();
        error.status = 503;
        error.type   = "server_error";
        error.code   = "service_unavailable";
        break;
    }
    return error;
}

namespace {

using Clock = std::chrono::steady_clock;

[[noreturn]] void throw_preparation_cancelled();

[[noreturn]] void throw_media_error(const ninfer::product::media_acquire::Error& exception) {
    ApiError error;
    error.param   = "messages";
    error.message = exception.what();
    switch (exception.kind()) {
    case ninfer::product::media_acquire::ErrorKind::BudgetExceeded:
        error.status = 400;
        error.code   = "media_budget_exceeded";
        break;
    case ninfer::product::media_acquire::ErrorKind::RemoteUnavailable:
        error.status = 502;
        error.type   = "server_error";
        error.code   = "media_fetch_failed";
        break;
    case ninfer::product::media_acquire::ErrorKind::RemoteTimeout:
        error.status = 504;
        error.type   = "server_error";
        error.code   = "media_fetch_timeout";
        break;
    case ninfer::product::media_acquire::ErrorKind::DeadlineExceeded:
        error.param.clear();
        error.status = 503;
        error.type   = "server_error";
        error.code   = "request_queue_timeout";
        break;
    case ninfer::product::media_acquire::ErrorKind::Cancelled:
        throw_preparation_cancelled();
    }
    throw ApiException(std::move(error));
}

[[noreturn]] void throw_invalid_input(const std::exception& exception, const char* code) {
    ApiError error;
    error.status  = 400;
    error.param   = "messages";
    error.code    = code;
    error.message = exception.what();
    throw ApiException(std::move(error));
}

[[noreturn]] void throw_preparation_cancelled() {
    ApiError error;
    error.status  = 499;
    error.type    = "request_cancelled";
    error.code    = "client_disconnected";
    error.message = "client disconnected during media preparation";
    throw ApiException(std::move(error));
}

ninfer::OwnedMedia acquire_media(const ContentPart& part, Clock::time_point deadline,
                                 const std::function<bool()>& is_cancelled,
                                 std::size_t& remaining_bytes) {
    if (remaining_bytes == 0) {
        throw_media_error(ninfer::product::media_acquire::Error(
            ninfer::product::media_acquire::ErrorKind::BudgetExceeded,
            "request media exceeds aggregate byte limit"));
    }
    ninfer::product::media_acquire::Policy policy;
    policy.max_bytes    = std::min(policy.max_bytes, remaining_bytes);
    policy.deadline     = deadline;
    policy.is_cancelled = is_cancelled;
    std::vector<std::uint8_t> source_bytes;
    try {
        source_bytes = ninfer::product::media_acquire::acquire_bytes(part.source, policy);
    } catch (const ninfer::product::media_acquire::Error& exception) {
        throw_media_error(exception);
    } catch (const std::invalid_argument& exception) {
        throw_invalid_input(exception, "invalid_media");
    }

    remaining_bytes -= source_bytes.size();
    ninfer::OwnedMedia media;
    media.kind =
        part.kind == ContentKind::Image ? ninfer::MediaKind::Image : ninfer::MediaKind::Video;
    media.media_type = part.source.media_type;
    switch (part.source.kind) {
    case ninfer::product::media_acquire::SourceKind::Path:
    case ninfer::product::media_acquire::SourceKind::Url:
        media.source_name = part.source.value;
        break;
    case ninfer::product::media_acquire::SourceKind::Data:
        media.source_name = "inline-data";
        break;
    case ninfer::product::media_acquire::SourceKind::Bytes:
        media.source_name = "inline-bytes";
        break;
    }
    media.bytes               = std::move(source_bytes);
    media.image_resize_policy = part.image_resize_policy;
    return media;
}

[[noreturn]] void
throw_request_error(const ninfer::RequestError& exception,
                    std::string_view constraint_param               = "structured_outputs.grammar",
                    std::span<const std::string> tool_schema_params = {}) {
    throw ApiException(request_error_to_api_error(exception, constraint_param, tool_schema_params));
}

void check_preparation_control(Clock::time_point deadline,
                               const std::function<bool()>& is_cancelled) {
    if (is_cancelled && is_cancelled()) { throw_preparation_cancelled(); }
    if (Clock::now() >= deadline) {
        throw_request_error(ninfer::RequestError(RequestErrorKind::QueueTimeout,
                                                 "inference request expired during preparation"));
    }
}

class ServiceOutputSink final : public ninfer::OutputSink {
public:
    explicit ServiceOutputSink(const StreamSink& sink) : sink_(&sink) {}

    void start(ninfer::GenerationStart start) override {
        deliver([&] {
            if (sink_->on_start) { sink_->on_start(start); }
        });
    }

    void progress(ninfer::PromptProgress progress) override {
        deliver([&] {
            if (sink_->on_progress) { sink_->on_progress(progress); }
        });
    }

    void timing(ninfer::GenerationTimingObservation timing) override {
        deliver([&] {
            if (sink_->on_timing) { sink_->on_timing(timing); }
        });
    }

    void publish(ninfer::OutputEvent event) override {
        deliver([&] {
            std::visit(
                [&](const auto& delta) {
                    using T = std::decay_t<decltype(delta)>;
                    if constexpr (std::is_same_v<T, ninfer::OutputDelta>) {
                        if (delta.text.empty()) { return; }
                        if (delta.channel == ninfer::OutputChannel::Reasoning) {
                            if (sink_->on_reasoning) { sink_->on_reasoning(delta.text); }
                        } else if (sink_->on_content) {
                            sink_->on_content(delta.text);
                        }
                    } else if constexpr (std::is_same_v<T, ninfer::ToolCallStart>) {
                        if (sink_->on_tool_start) { sink_->on_tool_start(delta); }
                    } else if constexpr (std::is_same_v<T, ninfer::ToolArgumentsDelta>) {
                        if (sink_->on_tool_arguments) { sink_->on_tool_arguments(delta); }
                    } else {
                        if (sink_->on_tool_end) { sink_->on_tool_end(delta); }
                    }
                },
                event);
        });
    }

    [[nodiscard]] bool disconnected() const noexcept { return disconnected_; }

private:
    template <class Callback>
    void deliver(Callback&& callback) {
        if (disconnected_) { return; }
        try {
            callback();
        } catch (const ClientDisconnected&) { disconnected_ = true; }
    }

    const StreamSink* sink_ = nullptr;
    bool disconnected_      = false;
};

} // namespace

// Loop-adapter request gate. An adapter's depth is a process-wide forward-path switch (bypass), so
// the serving layer can only make per-request `loop_passes` correct by draining every other
// request before it flips the switch. Requests without explicit loop_passes share the current
// control-plane mode and run concurrently as before; a request with an explicit loop_passes takes
// the gate exclusively from before its prompt is submitted until its PreparedRequest is destroyed.
// Arriving shared requests wait behind a queued exclusive owner, so an override cannot starve.
struct LoopControlLease {
    LoopRequestGate* gate = nullptr;
    bool exclusive        = false;
    bool restore_mode     = false;
    std::string saved_mode;

    ~LoopControlLease();
};

struct LoopRequestGate {
    std::mutex mutex;
    std::condition_variable cv;
    int active            = 0;
    int exclusive_waiters = 0;
    bool exclusive        = false;
    ninfer::Engine* engine = nullptr;

    std::shared_ptr<LoopControlLease> acquire_shared() {
        std::unique_lock lock(mutex);
        const bool waited = exclusive || exclusive_waiters != 0;
        cv.wait(lock, [this] { return !exclusive && exclusive_waiters == 0; });
        ++active;
        auto lease  = std::make_shared<LoopControlLease>();
        lease->gate = this;
        lock.unlock();
        if (waited && std::getenv("NINFER_LOOP_PROBE") != nullptr) {
            std::fprintf(stderr, "[loop] request waited for exclusive loop mode to finish\n");
            std::fflush(stderr);
        }
        return lease;
    }

    // override_mode: the request's `loop_passes` names a depth to apply for the whole request;
    // the previous control-plane mode is restored when the lease is destroyed. Without it the
    // caller is the control plane and what it applies stays.
    std::shared_ptr<LoopControlLease> acquire_exclusive(bool override_mode, int target_passes) {
        std::unique_lock lock(mutex);
        ++exclusive_waiters;
        cv.wait(lock, [this] { return !exclusive && active == 0; });
        --exclusive_waiters;
        exclusive = true;
        std::string saved_mode;
        if (override_mode) {
            try {
                saved_mode = engine->loop_control_state().mode;
            } catch (...) {
                exclusive = false;
                lock.unlock();
                cv.notify_all();
                throw;
            }
            // set_loop_passes performs a worker-thread graph release/recapture. Do not hold the
            // gate mutex across that wait: a control write queued behind this exclusive owner
            // must not be able to block the worker path that has to complete the switch.
            lock.unlock();
            try {
                (void) engine->set_loop_passes(target_passes);
            } catch (...) {
                lock.lock();
                exclusive = false;
                lock.unlock();
                cv.notify_all();
                throw;
            }
            lock.lock();
        }
        auto lease       = std::make_shared<LoopControlLease>();
        lease->gate      = this;
        lease->exclusive = true;
        if (override_mode) {
            lease->restore_mode = true;
            lease->saved_mode   = std::move(saved_mode);
        }
        lock.unlock();
        if (std::getenv("NINFER_LOOP_PROBE") != nullptr) {
            std::fprintf(stderr, "[loop] exclusive request lease acquired (target T=%d)\n",
                         override_mode ? target_passes : 0);
            std::fflush(stderr);
        }
        cv.notify_all();
        return lease;
    }

    // Control-plane switch. Shared requests no longer have to drain: the engine freezes them at
    // their next token boundary, switches the graph generation, and replays their ledger under the
    // new depth while this lease is held. Explicit per-request loop_passes owners still keep the
    // adapter exclusively, so wait only for those (and another control-plane write) here.
    std::shared_ptr<LoopControlLease> acquire_control() {
        std::unique_lock lock(mutex);
        cv.wait(lock, [this] { return !exclusive; });
        exclusive        = true;
        auto lease       = std::make_shared<LoopControlLease>();
        lease->gate      = this;
        lease->exclusive = true;
        lock.unlock();
        cv.notify_all();
        return lease;
    }

    void release(LoopControlLease& lease) noexcept {
        if (!lease.exclusive) {
            {
                std::lock_guard lock(mutex);
                --active;
            }
            cv.notify_all();
            return;
        }
        bool restore = false;
        std::string saved_mode;
        {
            std::lock_guard lock(mutex);
            restore = lease.restore_mode && engine != nullptr;
            saved_mode = lease.saved_mode;
            lease.restore_mode = false;
            if (!restore) { exclusive = false; }
        }
        if (restore) {
            // Restore outside the gate mutex: set_loop_mode waits for the worker thread to freeze
            // in-flight requests, and that worker must never need this mutex in order to finish.
            try {
                (void) engine->set_loop_mode(saved_mode);
            } catch (const std::exception& error) {
                std::fprintf(stderr, "[loop] failed to restore mode %s: %s\n",
                             saved_mode.c_str(), error.what());
                std::fflush(stderr);
            }
            {
                std::lock_guard lock(mutex);
                exclusive = false;
            }
        }
        cv.notify_all();
    }
};

LoopControlLease::~LoopControlLease() {
    if (gate != nullptr) { gate->release(*this); }
}

struct EffectiveLoopRequest {
    std::shared_ptr<LoopControlLease> lease;
    // Shared requests do not pin the depth they happened to observe during preparation: a
    // control-plane switch may freeze them before or after they enter the engine queue. Their
    // loop key is therefore derived when the engine plans the request (request_plan.cpp), from
    // the adapter generation that will actually execute it. An explicit per-request depth owns
    // the adapter exclusively for its lifetime, so it can pin its key here.
    std::optional<std::uint64_t> loop_key;
};

// Validates the per-request loop controls and turns them into the execution identity used by the
// prompt/cache keys. A request that explicitly names loop_passes owns the adapter's global bypass
// exclusively until its PreparedRequest is destroyed, so the depth cannot change under another
// in-flight or mixed batch; requests without it share the control plane's current mode.
EffectiveLoopRequest make_effective_loop_request(const GenerationRequest& request,
                                                 LoopRequestGate& gate) {
    const auto& adapter = ninfer::loop::loop_adapter();
    const bool loaded   = adapter.loaded();
    const auto float_or_reject = [&](double requested) {
        const double as_float = static_cast<double>(static_cast<float>(requested));
        if (!std::isfinite(static_cast<float>(requested))) {
            bad_request("loop_cd_omega must be a finite number", "loop_cd_omega",
                        "invalid_loop_cd_omega");
        }
        return static_cast<float>(as_float);
    };
    const float requested_omega =
        request.loop.cd_omega ? float_or_reject(*request.loop.cd_omega) : 0.0F;

    if (request.loop.passes) {
        const int passes = *request.loop.passes;
        if (!loaded) {
            if (passes != 1) {
                bad_request("loop_passes: engine was started without a loop adapter (only 1 is "
                            "valid, got " + std::to_string(passes) + ")",
                            "loop_passes", "invalid_loop_passes");
            }
        } else if (passes < 1 || passes > adapter.num_passes) {
            bad_request("loop_passes: expected 1 (stock single-pass) or 2.." +
                            std::to_string(adapter.num_passes) + " (loaded capacity), got " +
                            std::to_string(passes),
                        "loop_passes", "invalid_loop_passes");
        }
    }

    EffectiveLoopRequest out;
    if (!loaded) { return out; }
    const bool explicit_passes = request.loop.passes.has_value();
    if (explicit_passes) {
        out.lease = gate.acquire_exclusive(true, *request.loop.passes);
    } else {
        out.lease = gate.acquire_shared();
    }
    const int active_passes =
        explicit_passes ? *request.loop.passes
                        : (ninfer::loop::loop_adapter_bypass() ? 1 : adapter.active_passes);
    const float cd_omega =
        request.loop.cd_omega ? requested_omega : static_cast<float>(adapter.cd_omega);
    const bool cd_thinking = request.loop.cd_thinking.value_or(adapter.cd_thinking);
    // Strata: LoopCD settings are ignored for the stock single-pass request (omega zeroed before
    // the key), and all T=1 requests share the key 1.
    const float effective_omega = active_passes > 1 ? cd_omega : 0.0F;
    if (explicit_passes) {
        out.loop_key = ninfer::loop::loop_cache_key_for(
            loaded, active_passes, effective_omega, cd_thinking, adapter.think_start_id,
            adapter.think_end_id);
    }
    if (std::getenv("NINFER_LOOP_PROBE") != nullptr) {
        if (out.loop_key) {
            std::fprintf(stderr,
                         "[loop] request mode passes=%d cd_omega=%g cd_thinking=%d "
                         "loop_key=%016llx explicit=%d\n",
                         active_passes, static_cast<double>(effective_omega), cd_thinking ? 1 : 0,
                         static_cast<unsigned long long>(*out.loop_key), explicit_passes ? 1 : 0);
        } else {
            std::fprintf(stderr,
                         "[loop] request mode dynamic cd_omega=%g cd_thinking=%d explicit=0\n",
                         static_cast<double>(effective_omega), cd_thinking ? 1 : 0);
        }
        std::fflush(stderr);
    }
    return out;
}

GenerationService::GenerationService(ServeOptions options, StartupObserver startup_observer)
    : options_(std::move(options)) {
    const bool expert_env_was_set = std::getenv("NINFER_EXPERT_CACHE_MB") != nullptr;
    const bool lmcache_ple_env_explicit = std::getenv("NINFER_TIER_PLE") != nullptr;
    // The unified startup configuration already built the engine options; serving only adds the
    // pieces it owns (the startup observer, and the optional external checkpoint cache below).
    ninfer::EngineOptions engine_options = options_.launch.engine;
    engine_options.startup_observer      = std::move(startup_observer);
    // appendix IL: the idle demotion (9b) is ON by default through the CLI; the environment still
    // wins when it is set, so the recorded experiments stay reproducible.
    if (options_.idle_reclaim_ms != 0 && std::getenv("NINFER_KV_IDLE_RECLAIM_MS") == nullptr) {
        const std::string text = std::to_string(options_.idle_reclaim_ms);
#ifdef _WIN32
        (void)_putenv_s("NINFER_KV_IDLE_RECLAIM_MS", text.c_str());
#else
        (void)setenv("NINFER_KV_IDLE_RECLAIM_MS", text.c_str(), 1);
#endif
    }
    // Two-step handoff. The engine takes the backend through its options, so it has to exist before
    // the engine is built; but it cannot be configured until the pools exist, because it needs the
    // page size and the image size. Hand over an empty one now, fill it in at attach time.
    // Task-35 L1: build the backend holder automatically when LMCache was compiled in, even
    // without NINFER_LMCACHE_RESTORE. Availability/probe outcome is recorded in the observable
    // policy state; absent/unreachable service falls back to local serving. Explicit =0 opts out,
    // explicit nonzero forces the attempt. L1 auto is T1-compatible only (no implicit PLE sidecar;
    // L2 auto T2 policy remains gated).
    {
        ninfer::LmcachePolicyState lmcache_state = ninfer::lmcache_policy_state_get();
        const char* enabled = std::getenv("NINFER_LMCACHE_RESTORE");
        const bool restore_set = enabled != nullptr && *enabled != '\0';
        const bool explicit_off = restore_set && std::strcmp(enabled, "0") == 0;
        if (const char* endpoint = std::getenv("NINFER_LMCACHE_ENDPOINT");
            endpoint != nullptr && *endpoint != '\0') {
            lmcache_state.endpoint = endpoint;
        }
        const char* ple_env = std::getenv("NINFER_TIER_PLE");
        const bool ple_requested =
            ple_env != nullptr && *ple_env != '\0' && std::strcmp(ple_env, "0") != 0;
        lmcache_state.tier_ple_requested = ple_requested;
        lmcache_state.tier_ple_effective = ple_requested ? "on" : "off";
        lmcache_state.tier_ple_basis = lmcache_ple_env_explicit ? "env" : "unset";
        lmcache_state.t2_supported = false;
        lmcache_state.t2_support = "unknown_l2_pending";
#if NINFER_HAVE_LMCACHE
        lmcache_state.compiled = true;
        if (!explicit_off) {
            auto backend                   = std::make_shared<LmcacheBackend>();
            checkpoint_cache_              = std::make_unique<CheckpointCache>();
            checkpoint_cache_->backend     = backend;
            engine_options.checkpoint_cache = backend;
            lmcache_state.policy = restore_set ? "forced" : "auto";
            lmcache_state.auto_detect = !restore_set;
            lmcache_state.selection_reason = restore_set ? "forced:starting" : "auto:starting";
        } else {
            lmcache_state.policy = "off";
            lmcache_state.auto_detect = false;
            lmcache_state.selection_reason = "off:explicit NINFER_LMCACHE_RESTORE=0";
        }
#else
        lmcache_state.compiled = false;
        lmcache_state.policy = restore_set ? "forced" : "off";
        lmcache_state.auto_detect = false;
        lmcache_state.selection_reason = "not_built";
#endif
        ninfer::lmcache_policy_state_update(lmcache_state);
    }
    // v8 section 12, first phase: apply the deployment mode as the controller's INITIAL value.
    // This must run before the engine exists - no worker thread may have read the mode yet - and
    // after this point the mode lives in the controller, not in the environment or the argv.
    // NINFER_CONTROLLER_MODE is the same initial-value channel for launches without the flag,
    // and it is parsed (and logged) by the mode's own first read.
    if (!options_.launch.controller_mode.empty()) {
        // Empty means the caller did not name a mode (family defaults / NINFER_CONTROLLER_MODE then
        // decide). An explicit --controller-mode auto must enter here too: for the resident-expert
        // artifact the family defaults set NINFER_CONTROLLER_MODE=performance under concurrency, and
        // skipping "auto" silently ran performance instead of the mode the operator asked for.
        (void)ninfer::set_controller_mode_initial(options_.launch.controller_mode);
    }
    // The unified controller recipe (default on for q4native; explicit 0 opts out) must land
    // before the request-deadline copy below is used. Engine normalization is too late for this
    // serve-side copy (it would still scale the engine's own copy); apply here, once, and mirror
    // the scaled deadline. The Engine's normalize call is a no-op after this.
    ninfer::runtime::apply_controller_recipe_defaults(options_.launch.engine);
    if (ninfer::controller_recipe_startup().applied) {
        if (!expert_env_was_set && std::getenv("NINFER_EXPERT_CACHE_MB") != nullptr &&
            options_.launch.engine.max_concurrency > 1) {
            options_.launch.engine.pending_timeout_ms *= options_.launch.engine.max_concurrency;
        }
        engine_options.prefill_chunk = options_.launch.engine.prefill_chunk;
    }
    // Refresh PLE policy observability AFTER recipe defaults and apply L2 automatic PLE policy:
    // q4native/precision/q4 e2 recipe defaults set NINFER_TIER_PLE=1 here; Qwen4Exp has no recipe
    // and needs the PLE/two-span state sidecar for LMCache restore. When LMCache is auto/forced
    // and the operator did not explicitly set TIER_PLE, enable the sidecar automatically
    // (tier_ple_basis=auto-lmcache). Explicit NINFER_TIER_PLE=0 remains opt-out and is never
    // overridden. T2 readiness is recorded only when a loop adapter is configured and PLE is on;
    // loading the loop adapter / loop_passes=2 request semantics are unchanged.
    {
        auto state = ninfer::lmcache_policy_state_get();
        const char* ple_env = std::getenv("NINFER_TIER_PLE");
        bool ple_on =
            ple_env != nullptr && *ple_env != '\0' && std::strcmp(ple_env, "0") != 0;
        std::string ple_basis;
        if (lmcache_ple_env_explicit) {
            ple_basis = "env";
        } else if (ple_on && ninfer::controller_recipe_startup().applied) {
            ple_basis = "recipe";
        } else {
            // Auto PLE for Qwen4Exp is decided only after the bounded service probe/attach
            // succeeds (see attach_checkpoint_cache), never in the constructor. An absent or
            // unreachable service must keep the local PLE-off behavior unchanged.
            ple_basis = ple_on ? "env" : "unset";
        }
        state.tier_ple_requested = ple_on;
        state.tier_ple_effective = ple_on ? "on" : "off";
        state.tier_ple_basis = ple_basis;
        const char* loop_adapter = std::getenv("NINFER_LOOP_ADAPTER");
        const bool loop_configured =
            loop_adapter != nullptr && *loop_adapter != '\0';
        state.t2_supported = ple_on && loop_configured;
        state.t2_support = state.t2_supported
                               ? "loop_adapter_ple_ready"
                               : (loop_configured ? "requires_ple_sidecar"
                                                  : "requires_loop_adapter");
        ninfer::lmcache_policy_state_update(state);
    }
    engine_           = std::make_unique<ninfer::Engine>(std::move(engine_options));
    request_capacity_ = std::make_shared<RequestCapacity>(
        static_cast<std::size_t>(options_.launch.engine.max_concurrency) + options_.launch.engine.max_pending_requests);
    loop_gate_ = std::make_shared<LoopRequestGate>();
    loop_gate_->engine = engine_.get();
}

Engine::LoopControlState GenerationService::loop_control_state() const {
    return engine_->loop_control_state();
}

Engine::LoopControlState GenerationService::set_loop_bypass(bool bypass) {
    auto lease = loop_gate_ == nullptr ? nullptr : loop_gate_->acquire_control();
    return engine_->set_loop_bypass(bypass);
}

Engine::LoopControlState GenerationService::set_loop_passes(int passes) {
    auto lease = loop_gate_ == nullptr ? nullptr : loop_gate_->acquire_control();
    return engine_->set_loop_passes(passes);
}

Engine::LoopControlState GenerationService::set_loop_mode(std::string_view mode) {
    auto lease = loop_gate_ == nullptr ? nullptr : loop_gate_->acquire_control();
    return engine_->set_loop_mode(mode);
}

Engine::ControllerControlState
GenerationService::apply_controller_mode(std::string_view mode) {
    // Controller mode changes may resolve an auto loop depth (performance=capacity,
    // stable=T1). Hold the same exclusive gate that protects any other depth change.
    auto lease = loop_gate_ == nullptr ? nullptr : loop_gate_->acquire_control();
    return engine_->apply_controller_mode(mode);
}

std::shared_ptr<RequestLifetime>
GenerationService::acquire_request_lifetime(DeadlinePolicy deadline_policy) const {
    const auto started = Clock::now();
    {
        std::lock_guard lock(request_capacity_->mutex);
        if (request_capacity_->active >= request_capacity_->maximum) {
            throw_request_error(ninfer::RequestError(RequestErrorKind::Overloaded,
                                                     "inference request queue is full"));
        }
        ++request_capacity_->active;
    }
    try {
        const Clock::time_point deadline =
            deadline_policy == DeadlinePolicy::UnboundedStartup
                ? Clock::time_point::max()
                : started + std::chrono::milliseconds(options_.launch.engine.pending_timeout_ms);
        return std::make_shared<RequestLifetime>(request_capacity_, started, deadline);
    } catch (...) {
        std::lock_guard lock(request_capacity_->mutex);
        --request_capacity_->active;
        throw;
    }
}

PreparedRequest GenerationService::prepare(const GenerationRequest& request,
                                           GenerationConsumerMode consumer_mode,
                                           ninfer::GenerationObservationOptions observation,
                                           std::function<bool()> is_cancelled,
                                           std::uint64_t client_request_id,
                                           ContextCacheHints context_cache) const {
    return prepare_impl(request, consumer_mode, std::move(observation), std::move(is_cancelled),
                        client_request_id, std::move(context_cache),
                        options_.launch.engine.context_cache.enabled ? CacheParticipation::ReadWrite
                                                    : CacheParticipation::Disabled,
                        DeadlinePolicy::ClientPendingTimeout);
}

std::function<bool()>
GenerationService::preparation_cancellation(std::function<bool()> external) const {
    return [this, external = std::move(external)] {
        if (!engine_->is_available()) {
            throw RequestError(RequestErrorKind::Unavailable, "inference engine is unavailable");
        }
        return external && external();
    };
}

PreparedRequest GenerationService::prepare_impl(const GenerationRequest& request,
                                                GenerationConsumerMode consumer_mode,
                                                ninfer::GenerationObservationOptions observation,
                                                std::function<bool()> is_cancelled,
                                                std::uint64_t client_request_id,
                                                ContextCacheHints context_cache,
                                                CacheParticipation cache_participation,
                                                DeadlinePolicy deadline_policy) const {
    is_cancelled = preparation_cancellation(std::move(is_cancelled));
    PreparedRequest prepared;
    prepared.constraint_param               = request.constraint_param;
    for (const auto& tool : request.tools) prepared.tool_schema_params.push_back(tool.schema_param);
    EffectiveLoopRequest loop_effective     = make_effective_loop_request(request, *loop_gate_);
    prepared.loop_lease                     = std::move(loop_effective.lease);
    const ResolvedPromptSemantics semantics = resolve_prompt_semantics(request, options_);
    ninfer::RequestOptions request_options  = to_request_options(
        request, options_, semantics, cache_participation == CacheParticipation::ReadWrite);
    if (loop_effective.loop_key) {
        request_options.execution.loop_key = *loop_effective.loop_key;
        request_options.execution.loop_key_pinned = true;
    }
    // One number per request across both halves of the log: the engine prints this one in its own
    // lines, so "req#4 started" (serve) and "[admit] req#4 waits" (engine) are the same request.
    request_options.client_request_id = client_request_id;
    prepared.thinking_budget     = request_options.execution.thinking.budget;
    prepared.reasoning_effort    = semantics.reasoning_effort;
    prepared.preserve_thinking   = semantics.preserve_thinking;
    const bool request_has_media = request.media_item_count() != 0;
    if (request_has_media && !options_.launch.engine.enable_vision) {
        const std::invalid_argument error("Vision is disabled for this server");
        throw_invalid_input(error, "vision_disabled");
    }
    prepared.lifetime = acquire_request_lifetime(deadline_policy);

    try {
        const auto acquisition_started = Clock::now();
        std::size_t remaining_media_bytes =
            std::min(options_.max_request_bytes, ninfer::kMaximumPromptMediaBytes);
        ninfer::PromptInput input =
            to_prompt_input(request, semantics, [&](const ContentPart& part) {
                return acquire_media(part, prepared.lifetime->deadline, is_cancelled,
                                     remaining_media_bytes);
            });
        std::vector<PromptCacheMarker> protocol_markers = std::move(input.context_cache.markers);
        const bool protocol_allows_engine_automatic =
            input.context_cache.allow_engine_automatic_shared_prefixes;
        input.context_cache = std::move(context_cache);
        input.context_cache.markers.insert(input.context_cache.markers.end(),
                                           std::make_move_iterator(protocol_markers.begin()),
                                           std::make_move_iterator(protocol_markers.end()));
        input.context_cache.allow_engine_automatic_shared_prefixes =
            input.context_cache.allow_engine_automatic_shared_prefixes &&
            protocol_allows_engine_automatic;
        prepared.acquisition_seconds =
            std::chrono::duration<double>(Clock::now() - acquisition_started).count();
        check_preparation_control(prepared.lifetime->deadline, is_cancelled);
        const PreparationControl control{
            .deadline     = prepared.lifetime->deadline,
            .cancellation = CancellationView(is_cancelled),
        };
        ninfer::PreparedPrompt prompt = engine_->prepare(std::move(input), control);
        check_preparation_control(prepared.lifetime->deadline, is_cancelled);
        prepared.enable_thinking = prompt.summary().starts_in_reasoning;
        if (!prepared.enable_thinking) {
            request_options.execution.thinking.budget.reset();
            prepared.thinking_budget.reset();
        }
        prepared.prompt_tokens           = static_cast<int>(prompt.summary().prompt_tokens);
        prepared.preparation             = prompt.preparation_stats();
        prepared.service_prepare_seconds = std::max(
            0.0, std::chrono::duration<double>(Clock::now() - prepared.lifetime->started).count() -
                     prepared.preparation.seconds);
        if (observation.first_token) {
            observation.first_token = [callback = std::move(observation.first_token),
                                       seconds  = prepared.service_prepare_seconds](
                                          ninfer::GenerationFirstTokenObservation first) {
                first.prepare_seconds += seconds;
                callback(first);
            };
        }
        // 生成预算不能越过驻留池的剩余空间：prompt 已经占掉 prompt_tokens，而 full-attention
        // 的一步要寻址整段历史，越过就必然在运行期缺页。超出时按剩余空间截断，并明确记一行。
        {
            const std::uint32_t resident  = engine_->resident_token_capacity();
            const std::uint32_t prompt_tk = prompt.summary().prompt_tokens;
            const std::uint32_t room = resident > prompt_tk ? resident - prompt_tk : 0U;
            if (request_options.execution.requested_output_tokens > room) {
                std::fprintf(stderr,
                             "[budget] output budget clamped %u -> %u (resident %u, prompt %u)\n",
                             request_options.execution.requested_output_tokens, room, resident,
                             prompt_tk);
                std::fflush(stderr);
                request_options.execution.requested_output_tokens = room;
            }
        }
        // 队列窗口按"一条满长请求的服务时间"给。容量只够一条车道时，前面最多压着一条请求，
        // 所以等待上界就是它跑完的时间；用保守速率折算，宁可多等一点也不要 30 s 就 503。
        // 短请求不受影响：它们本来就装得进剩余驻留，直接并行准入，不会走到这里排队。
        {
            const std::uint32_t prompt_tk = prompt.summary().prompt_tokens;
            const std::uint32_t budget_tk = request_options.execution.requested_output_tokens;
            const double seconds = prompt_tk / 1200.0 + budget_tk / 60.0;   // 保守 prefill/解码速率
            // 上限 15 分钟：再长的等待对客户端没有意义，不如早点给出可判定的失败。
            const auto want_ms = std::min<long long>(900000, static_cast<long long>(seconds * 1000.0 * 1.2));
            const auto want = Clock::now() + std::chrono::milliseconds(std::max<long long>(0, want_ms));
            if (prepared.lifetime->deadline < want) {
                const auto before =
                    std::chrono::duration_cast<std::chrono::milliseconds>(prepared.lifetime->deadline - Clock::now()).count();
                prepared.lifetime->deadline = want;
                std::fprintf(stderr,
                             "[queue] deadline extended %lld ms -> %lld ms (prompt %u, budget %u)\n",
                             static_cast<long long>(before), want_ms, prompt_tk, budget_tk);
                std::fflush(stderr);
            }
        }
        prepared.generation = engine_->submit(std::move(prompt), std::move(request_options),
                                              consumer_mode == GenerationConsumerMode::Streaming
                                                  ? ninfer::OutputConsumerMode::Streaming
                                                  : ninfer::OutputConsumerMode::Aggregate,
                                              std::move(observation), prepared.lifetime->deadline);
        prepared.sampling   = prepared.generation.resolved_sampling();
    } catch (const ApiException&) { throw; } catch (const ninfer::RequestError& exception) {
        throw_request_error(exception, request.constraint_param, prepared.tool_schema_params);
    } catch (const std::invalid_argument& exception) {
        throw_invalid_input(exception, "invalid_prompt");
    }
    return prepared;
}

int GenerationService::count_prompt_tokens(const GenerationRequest& request,
                                           std::function<bool()> is_cancelled) const {
    is_cancelled                 = preparation_cancellation(std::move(is_cancelled));
    const bool request_has_media = request.media_item_count() != 0;
    if (request_has_media && !options_.launch.engine.enable_vision) {
        const std::invalid_argument error("Vision is disabled for this server");
        throw_invalid_input(error, "vision_disabled");
    }
    const Clock::time_point deadline =
        Clock::now() + std::chrono::milliseconds(options_.launch.engine.pending_timeout_ms);
    const ResolvedPromptSemantics semantics = resolve_prompt_semantics(request, options_);
    try {
        std::size_t remaining_media_bytes =
            std::min(options_.max_request_bytes, ninfer::kMaximumPromptMediaBytes);
        ninfer::PromptInput input =
            to_prompt_input(request, semantics, [&](const ContentPart& part) {
                return acquire_media(part, deadline, is_cancelled, remaining_media_bytes);
            });
        check_preparation_control(deadline, is_cancelled);
        const PreparationControl control{
            .deadline     = deadline,
            .cancellation = CancellationView(is_cancelled),
        };
        const int prompt_tokens =
            static_cast<int>(engine_->count_tokens(std::move(input), control));
        check_preparation_control(deadline, is_cancelled);
        return prompt_tokens;
    } catch (const ApiException&) { throw; } catch (const ninfer::RequestError& exception) {
        throw_request_error(exception);
    } catch (const std::invalid_argument& exception) {
        throw_invalid_input(exception, "invalid_prompt");
    }
}

void GenerationService::wait_for_admission(PreparedRequest& prepared,
                                          std::function<bool()> is_cancelled) const {
    try {
        prepared.generation.wait_for_admission(ninfer::CancellationView(is_cancelled));
    } catch (const ninfer::RequestError& exception) {
        throw_request_error(exception, prepared.constraint_param, prepared.tool_schema_params);
    }
}

GenerationOutcome GenerationService::run(PreparedRequest& prepared, const StreamSink* sink,
                                         std::function<bool()> is_cancelled) {
    std::unique_ptr<ServiceOutputSink> output_sink;
    if (sink != nullptr) { output_sink = std::make_unique<ServiceOutputSink>(*sink); }
    ninfer::OutputSink* public_sink = output_sink.get();
    ninfer::CancellationView cancellation;
    if (is_cancelled || sink != nullptr) {
        cancellation = ninfer::CancellationView(
            [external = std::move(is_cancelled), sink, observed = output_sink.get()]() {
                return (observed && observed->disconnected()) || (external && external()) ||
                       (sink != nullptr && sink->is_cancelled && sink->is_cancelled());
            });
    }

    ninfer::GenerationResult result;
    try {
        result = prepared.generation.wait(public_sink, cancellation);
    } catch (const ninfer::RequestError& exception) {
        throw_request_error(exception, prepared.constraint_param, prepared.tool_schema_params);
    }
    GenerationOutcome outcome;
    outcome.text                = std::move(result.content);
    outcome.reasoning           = std::move(result.reasoning);
    outcome.prompt_tokens       = static_cast<int>(result.prompt.prompt_tokens);
    outcome.completion_tokens   = static_cast<int>(result.generated_token_ids.size());
    outcome.generated_token_ids = std::move(result.generated_token_ids);
    outcome.reasoning_tokens    = static_cast<int>(result.reasoning_tokens);
    outcome.thinking            = result.thinking;
    outcome.constraint          = result.constraint;
    outcome.finish_reason       = result.finish_reason;
    outcome.matched_stop_string = std::move(result.matched_stop_string);

    outcome.metrics.prepare_seconds =
        prepared.service_prepare_seconds + result.timings.prepare_seconds;
    outcome.metrics.ttft_seconds =
        outcome.metrics.prepare_seconds +
        std::max(0.0, result.timings.first_token_seconds - result.timings.prepare_seconds);
    outcome.metrics.vision_seconds          = result.timings.vision_seconds;
    outcome.metrics.prefill_seconds         = result.timings.prefill_seconds;
    outcome.metrics.decode_seconds          = result.timings.decode_seconds;
    outcome.metrics.prompt_wall_seconds     = result.timings.prompt_wall_seconds;
    outcome.metrics.generation_wall_seconds = result.timings.generation_wall_seconds;
    outcome.metrics.total_seconds = prepared.service_prepare_seconds + result.timings.total_seconds;
    outcome.metrics.engine_timing = result.engine_timing;
    outcome.metrics.first_output_timing         = std::move(result.first_output_timing);
    outcome.metrics.scheduling                  = result.scheduling;
    outcome.metrics.admission                   = result.admission;
    outcome.metrics.engine_request_id           = result.engine_request_id;
    outcome.metrics.computed_prefill_tokens     = result.computed_prefill_tokens;
    outcome.metrics.prefix_cache_hit_tokens     = result.reused_prompt_tokens;
    outcome.metrics.prefix_reuse_path           = result.prefix_reuse_path;
    outcome.metrics.speculative_backend         = result.speculative.backend;
    outcome.metrics.speculative_draft_window    = result.speculative.draft_window;
    outcome.metrics.speculative_rounds          = result.speculative.rounds;
    outcome.metrics.speculative_draft_tokens    = result.speculative.drafted_tokens;
    outcome.metrics.speculative_accepted_tokens = result.speculative.accepted_tokens;
    outcome.metrics.speculative_fallback_steps  = result.speculative.fallback_steps;
    outcome.metrics.speculative_accepted_per_position =
        std::move(result.speculative.accepted_per_position);

    // Three-tier telemetry: kv_in_vram_bytes is the engine's device-side KV payload gauge at
    // request completion. tier_fallback is the serve-derived fallback classification of the
    // already-typed outcome; engine-exact tokens (qsa_demand / host_uva / spill_restore) are
    // reserved for the engine patch in docs/maintainer/three-tier-telemetry-2026-12-31.md and
    // will take precedence once the engine publishes them.
    outcome.metrics.kv_in_vram_bytes = engine_->memory_summary().kv_payload_bytes;
    outcome.metrics.tier_fallback    = "none";
    if (result.scheduling.replay_restores != 0) {
        outcome.metrics.tier_fallback = "replay_restore";
    } else if (result.scheduling.snapshot_restores != 0) {
        outcome.metrics.tier_fallback = "snapshot_restore";
    } else if (result.scheduling.direct_restores != 0) {
        outcome.metrics.tier_fallback = "direct_restore";
    } else if (result.admission.fallback_reason ==
               ninfer::AdmissionFallbackReason::CapacityLimit) {
        outcome.metrics.tier_fallback = "admission_capacity";
    }

    outcome.tool_calls      = std::move(result.tool_calls);
    outcome.tool_call_parse = result.tool_call_parse;
    return outcome;
}

void GenerationService::warmup() {
    // Exclude both startup prefills (short "hi" and 4096-token prompt-shaped warmup) from the R1
    // prompt-warm prior; clearing happens on scope exit before the server starts listening.
    ninfer::ExpertPromptWarmWarmupScope prompt_warm_warmup_scope;
    GenerationRequest request;
    ChatTurn turn;
    turn.role = ChatRole::User;
    ContentPart content;
    content.kind     = ContentKind::Text;
    content.text     = "hi";
    content.type_raw = "text";
    turn.content.push_back(std::move(content));
    request.messages.push_back(std::move(turn));
    request.max_tokens = 4;
    PreparedRequest prepared =
        prepare_impl(request, GenerationConsumerMode::Aggregate, {}, {}, {}, {},
                     CacheParticipation::Disabled, DeadlinePolicy::UnboundedStartup);
    run(prepared, nullptr);

    // V13-warm: one prompt-sized prefill before the server accepts requests. The first full chunk of
    // a request pays several one-time costs (Device-alias first use, the host expert tier's first
    // fill, the resident expert pool's first touch, and the graph/pool warm-up) that a 22-token
    // warmup cannot reach: the delivery/host-leg artifact's first 4K request measured 5.03k against
    // 6.68k steady (audit 194), and the fully resident int8-expert artifact measured 7.17k against
    // 11.9k steady (audit 196). One chunk-length prompt here moves that cost into startup, where it
    // is paid once instead of inside a user's request. No arithmetic changes: the request is
    // discarded and never enters the prefix cache. NINFER_SERVE_WARMUP_PREFILL=0 opts out.
    const bool prefill_warmup = [] {
        const char* value = std::getenv("NINFER_SERVE_WARMUP_PREFILL");
        return value == nullptr || *value == '\0' || value[0] != '0';
    }();
    if (!prefill_warmup) { return; }
    const std::uint32_t chunk = options_.launch.engine.prefill_chunk;
    const std::uint32_t cap   = options_.launch.engine.max_context;
    // One full chunk: the first chunk of any 4K request has this exact shape, and it routes enough
    // tokens to touch every expert of every layer. Leave room for the requested output token.
    const std::uint32_t target = std::min(chunk, cap > 32 ? cap - 32 : 0);
    if (target < 256) { return; }
    // ASCII at 4-5 characters per token; overshoot a little so the tokenizer's merges cannot leave
    // the prompt short of the chunk.
    const std::size_t chars = static_cast<std::size_t>(target) * 5;
    std::string text;
    text.reserve(chars + 64);
    while (text.size() < chars) { text += "The quick brown fox jumps over the lazy dog. "; }
    GenerationRequest prefill_request;
    ChatTurn        long_turn;
    long_turn.role = ChatRole::User;
    ContentPart long_content;
    long_content.kind     = ContentKind::Text;
    long_content.text     = std::move(text);
    long_content.type_raw = "text";
    long_turn.content.push_back(std::move(long_content));
    prefill_request.messages.push_back(std::move(long_turn));
    prefill_request.max_tokens = 1;
    PreparedRequest long_prepared =
        prepare_impl(prefill_request, GenerationConsumerMode::Aggregate, {}, {}, {}, {},
                     CacheParticipation::Disabled, DeadlinePolicy::UnboundedStartup);
    run(long_prepared, nullptr);
}

} // namespace ninfer::serve
