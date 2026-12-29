#pragma once

#include <atomic>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace ninfer {

using TokenId = std::int32_t;

// How many candidates one scored position may report. A KL between two distributions needs the
// candidate lists themselves, not just the observed token's logprob; the cap bounds both the
// per-position payload and the work the top-K selection costs.
inline constexpr std::uint32_t kScoreTopkCapacity = 64;

// The top-K view of a causal-scoring window. Candidates are ordered by logit descending with the
// lower token id breaking ties, and the log-probabilities are the same natural-log values
// score_tokens reports for the observed token.
struct ScoreTopK {
    // Row-major [position, rank]: position p owns the k entries [p*k, (p+1)*k).
    std::vector<std::uint32_t> ids;
    std::vector<float> logprobs;
    // log(sum_v exp(logit_v)) of the same column, one entry per position. Reported separately
    // because KL needs the mass the candidate list does not cover.
    std::vector<float> log_normalizer;
};

inline constexpr std::uint32_t kMaximumConcurrency               = 8;
inline constexpr std::size_t kMaximumContextCacheSessionKeyBytes = 256;
inline constexpr std::size_t kMaximumExplicitPromptCacheMarkers  = 4;
// Aggregate encoded image/video payload retained by one prompt, independent of item count.
inline constexpr std::size_t kMaximumPromptMediaBytes = 256ULL << 20;
inline constexpr std::size_t kDefaultMediaCacheBytes  = 1ULL << 30;
inline constexpr std::size_t kDefaultMediaLiveBytes   = 2ULL << 30;

enum class KvCacheStorage : std::uint8_t {
    BFloat16,
    Int8Group64,
    Fp8E4M3Row256,
    Nvfp4Group16,
    Fp8KeyNvfp4Value,
    // Rank-compressed KV layouts ported from the v2 RTX 4090 reference. All use the
    // Hadamard-rotated group-64 quantization already present in the int8 path, with
    // progressively lower bit widths:
    //   RK8V4      8-bit Hadamard K + 4-bit V     (~0.39 B/elem, 99.4% cosine)
    //   RK4V4      4-bit Hadamard K + 4-bit V     (~0.27 B/elem, 97.8% cosine)
    //   RK4V4E8    4-bit E8-lattice K + 4-bit V  (~0.27 B/elem, 98.7% cosine)
    //   RK2V4E8    2-bit E8-cylinder K + 4-bit V  (~0.20 B/elem, 96.2% cosine)
    //   RK4V2E8    4-bit E8-lattice K + 2-bit E8-cylinder V (~0.20 B/elem)
    RotatedInt8KeyInt4ValueGroup64,
    RotatedInt4KeyInt4ValueGroup64,
    RK4V4E8,
    RK2V4E8,
    RK4V2E8,
};

// True when the V plane is int4-packed (the rk family). These layouts only
// implement the fused grouped (width <= 8) and parallel-grouped
// (width <= kGroupedPrefillMaxWidth = 256) attention paths; the tiled family
// has no int4/E8 unpack, so prefill chunks must stay on the parallel path.
[[nodiscard]] inline constexpr bool kv_cache_storage_packs_v4(KvCacheStorage storage) noexcept {
    return storage == KvCacheStorage::RotatedInt8KeyInt4ValueGroup64 ||
           storage == KvCacheStorage::RotatedInt4KeyInt4ValueGroup64 ||
           storage == KvCacheStorage::RK4V4E8 || storage == KvCacheStorage::RK2V4E8;
}

enum class EnginePurpose : std::uint8_t {
    Generation,
    CausalScoring,
};

enum class KvCapacityMode : std::uint8_t {
    Explicit,
    Automatic,
};

// appendix IK: the eviction contract as a first-class option. `Auto` is decided once at
// startup, where the resolved geometry, the host budget and the KV dtype are all known.
enum class EvictionContract : std::uint8_t {
    Off,
    On,
    Auto,
};

// KV sizing headroom: the slack `--kv-capacity auto` leaves free when it fits the Main KV arena
// into whatever device memory remains after the weights. It is a sizing reserve, NOT the startup
// planning allowance (see kDefaultStartupPlanningHeadroomBytes below).
inline constexpr std::size_t kDefaultKvSizingHeadroomBytes = 1024ULL * 1024ULL * 1024ULL;
// Former spelling, kept addressable for one release after the T020 J3 split (the value is the KV
// sizing headroom, nothing else).
inline constexpr std::size_t kDefaultKvCapacityHeadroomBytes = kDefaultKvSizingHeadroomBytes;

// Startup planning headroom: device memory held back from the expert-pool split so startup
// allocations (Graph capture, weight staging) may consume it. Allocating it is what the pool split
// gives up; it is not memory that has to be free once initialization finishes. The port keeps the
// measured 1 GiB it has always held back (upstream 6dd2b1b4 uses 512 MiB); lower it only with
// measurements in hand.
inline constexpr std::size_t kDefaultStartupPlanningHeadroomBytes = 1024ULL * 1024ULL * 1024ULL;

struct KvCapacityPolicy {
    KvCapacityMode mode                  = KvCapacityMode::Explicit;
    std::uint32_t explicit_tokens        = 2048;
    // KV sizing headroom, deducted once from the automatic arena budget. Never the startup
    // planning allowance, and rejected outright with an explicit (fixed) capacity.
    std::size_t automatic_headroom_bytes = 0;

    [[nodiscard]] static constexpr KvCapacityPolicy
    explicit_capacity(std::uint32_t tokens) noexcept {
        return KvCapacityPolicy{KvCapacityMode::Explicit, tokens, 0};
    }

    [[nodiscard]] static constexpr KvCapacityPolicy
    automatic(std::size_t headroom_bytes = kDefaultKvSizingHeadroomBytes) noexcept {
        return KvCapacityPolicy{KvCapacityMode::Automatic, 0, headroom_bytes};
    }
};

enum class ProposalHead : std::uint8_t {
    Full,
    Optimized,
};

enum class SpeculativeBackend : std::uint8_t {
    None,
    Mtp,
    DFlash,
    DFlash2,
};

struct SpeculativeOptions {
    SpeculativeBackend backend = SpeculativeBackend::None;
    // Startup-fixed K: MTP 1..5; DFlash and DFlash2 1..15 (query width K+1).
    std::uint32_t draft_tokens = 0;
    ProposalHead proposal_head = ProposalHead::Full;
    // Per-column draft confidence floor: a column whose pick scores below it stops the window at
    // that column, so the target never verifies a suffix the draft itself does not believe.
    // 0 disables, which is the shipped default.
    float draft_conf = 0.0F;
};

enum class StartupPhase : std::uint8_t {
    EngineStartup,
    CudaInitialize,
    ArtifactInspect,
    TargetPlan,
    WeightsMaterialize,
    WeightsStagingPin,
    TargetFinalize,
    FrontendInitialize,
    ProgramInitialize,
    HostContextPin,
    CudaGraphPrepare,
    EngineFinalize,
};

enum class StartupStatus : std::uint8_t {
    Begin,
    Progress,
    Complete,
    Failed,
};

enum class StartupProgressUnit : std::uint8_t {
    None,
    Bytes,
};

struct StartupEvent {
    StartupPhase phase                = StartupPhase::EngineStartup;
    StartupStatus status              = StartupStatus::Begin;
    StartupProgressUnit progress_unit = StartupProgressUnit::None;
    std::uint64_t current             = 0;
    std::uint64_t total               = 0;
    std::uint64_t elapsed_ns          = 0;
};

struct StartupObserver {
    // Startup diagnostics never participate in Engine control flow. Callback exceptions are
    // ignored by the publishing boundary so a logging failure cannot invalidate model startup.
    std::function<void(const StartupEvent& event)> callback;
};

// What an external cache hands back: the raw checkpoint, in the shape the import path already
// takes. The transport lives outside the engine, so nothing here names a protocol.
struct CachedCheckpoint {
    // Tokens the checkpoint covers. The caller derives it from the request, because the cache only
    // stores bytes and a wrong frontier silently makes the record unmatchable.
    std::uint32_t frontier   = 0;
    // L7-b: the length the capture really committed, as opposed to the whole-page bound the KV run
    // happens to have. A backend that can carry it puts it in the payload so a reader can tell where
    // the prefix ends inside the padding; zero means "not reported", and the reader falls back to
    // frontier, which is the same number whenever a capture set it.
    std::uint32_t valid_tokens = 0;
    std::size_t page_bytes   = 0;
    // Pages the record covers. A backend that fills the payload on demand has no byte vector to
    // divide, so it states the count here; one that carries bytes may leave it zero and the count
    // comes from kv_bytes.size() / page_bytes as before.
    std::uint32_t page_count = 0;
    // Bytes already in hand. Mutually exclusive with `fill`: a producer either has the payload or can
    // write it into a destination, never both.
    std::vector<std::byte> kv_bytes;
    // Payload written on demand, straight into the destination the engine will import from -- one
    // contiguous host view of page_count x page_bytes. Called exactly once, after the engine has
    // reserved the pages and knows how many there are, so the whole prefix never exists as a second
    // copy. A network cache streams its parts here; a producer holding the bytes leaves it empty and
    // passes kv_bytes. Both shapes meet at the same import code, which is the point: the streaming
    // path is not a second importer with its own rules.
    std::function<bool(std::span<std::byte> destination, std::string* error)> fill;
    // One entry for a whole state image. The sharded layout exists for transport sizing, not for
    // import, so a cache that sends the image whole passes a single element.
    std::vector<std::string> state_shards;
    // Q54: PLE n-gram history + QSA tail / page-major index / streamed-QSA blocks, in the versioned
    // `core/lmcache_sidecar.h` format. The state image and KV page payload do not carry these.
    // Empty on a non-PLE/non-QSA model. A PLE/QSA model treats an empty sidecar as a miss.
    std::vector<std::byte> sidecar;
};

// Geometry-only hint for the engine's prefetch deadline policy. No network I/O: a backend reports
// what its primary (v2) and fallback (v1 whole-object) reads would cost so admission can decide
// whether waiting for the fallback is worth it for a short prompt.
struct CheckpointFetchCost {
    std::uint64_t primary_bytes  = 0; // expected v2 primary payload (shards/whole)
    std::uint64_t fallback_bytes = 0; // expected v1 whole-object payload
    std::uint32_t prompt_tokens  = 0;
};

// Per-request observation shared between the prefetch worker and the admission waiter. The
// backend sets v1_fallback_started immediately before it commits to the first v1 whole-object
// read, i.e. after the v2 primary phase has missed.
struct CheckpointFetchObserver {
    std::atomic<bool> v1_fallback_started{false};
    std::atomic<std::uint64_t> v1_fallback_bytes{0};
};

// A checkpoint cache the engine does not own. Deliberately narrow: a lookup either yields an
// importable checkpoint or nothing, and a miss is not an error -- the request prefills as before.
class CheckpointCacheBackend {
public:
    CheckpointCacheBackend()                                     = default;
    virtual ~CheckpointCacheBackend()                            = default;
    CheckpointCacheBackend(const CheckpointCacheBackend&)            = delete;
    CheckpointCacheBackend& operator=(const CheckpointCacheBackend&) = delete;

    // loop_key is the request's Strata loop_cache_key: the cache identity must include it, exactly
    // as the in-process checkpoints and the third-tier blocks do. 0 keeps the historical key.
    [[nodiscard]] virtual std::optional<CachedCheckpoint>
    fetch(std::span<const TokenId> prompt_tokens, std::uint64_t loop_key = 0) = 0;

    // Optional restore hint: the lane/state slot the admission chose for this request. A transport
    // that shards state per lane can use it to fetch only that lane's shard; a lane-agnostic
    // transport ignores it. The default forwards to the historical two-argument call so existing
    // backends and tests stay valid, and callers that do not know the lane yet can omit it.
    [[nodiscard]] virtual std::optional<CachedCheckpoint>
    fetch(std::span<const TokenId> prompt_tokens, std::uint64_t loop_key,
          std::optional<std::uint32_t> destination_slot) {
        (void)destination_slot;
        return fetch(prompt_tokens, loop_key);
    }

    // Optional observer-bearing overload. Backends that stage a v1 fallback report it here so a
    // waiting admission can stop waiting for a short prompt and cold-prefill while the prefetch
    // worker keeps the read (and v1->v2 migration) alive.
    [[nodiscard]] virtual std::optional<CachedCheckpoint>
    fetch(std::span<const TokenId> prompt_tokens, std::uint64_t loop_key,
          std::optional<std::uint32_t> destination_slot, CheckpointFetchObserver* observer) {
        (void)observer;
        return fetch(prompt_tokens, loop_key, destination_slot);
    }

    // Optional geometry-only cost hint; an empty/default hint means "no opinion". Must not block
    // or perform network I/O.
    [[nodiscard]] virtual CheckpointFetchCost
    fetch_cost_hint(std::span<const TokenId> prompt_tokens, std::uint64_t loop_key) const {
        (void)prompt_tokens;
        (void)loop_key;
        return {};
    }

    // Optional. Called when a checkpoint is worth keeping; the default keeps nothing, so a
    // restore-only backend stays valid. Takes the same struct fetch returns, because the two are the
    // same shape and a backend that stores what it can serve is the only kind that stays consistent
    // with itself.
    virtual void store(std::span<const TokenId> /*prompt_tokens*/,
                       const CachedCheckpoint& /*checkpoint*/, std::uint64_t /*loop_key*/ = 0) {}

    // Q64: an explicit shutdown, separate from destruction. A backend that owns a worker has to be
    // able to stop it and say so - "writer stopped" was only reachable from the destructor, so the
    // only way to verify that entry was to end the process. `stop()` is idempotent; the default does
    // nothing for backends without a worker.
    virtual void stop() {}
};

struct ContextCacheOptions {
    // Controls cross-request history reads and writes. Request pause/replay resources remain
    // available when history is disabled.
    bool enabled = true;
    // Extra Device StateImage slots beyond max_concurrency. Defaults to max_concurrency.
    std::optional<std::uint32_t> device_state_slots;
    // Shared Host quota for StateImages, KV, pause snapshots and in-flight destinations. Native
    // startup defaults to 8 GiB plus eight Host StateImages using the model's actual layout.
    // This does not bound total process RAM.
    // Engine::options() returns both resolved capacities after construction.
    std::optional<std::size_t> host_capacity_bytes;
};

struct ContextCostOptions {
    // Empty selects generic defaults plus any matching values compiled into the binary. A
    // nonempty runtime preset independently overrides its matching machine transfer and
    // artifact-prefill components; absent entries retain the preceding numerical layer.
    std::filesystem::path preset_path;
};

struct EngineOptions {
    std::filesystem::path artifact_path;
    std::filesystem::path chat_template_path;
    std::size_t grammar_cache_bytes    = 256ULL * 1024 * 1024;
    EnginePurpose purpose              = EnginePurpose::Generation;
    int device                         = 0;
    std::uint32_t max_context          = 2048; // Logical ceiling of one request or score window.
    KvCapacityPolicy kv_capacity       = KvCapacityPolicy::explicit_capacity(2048);
    // Per-startup allowance held back from the expert-pool split; Graph capture and staging may
    // consume it, and nothing requires it to be free after initialization. Distinct from the KV
    // sizing headroom inside KvCapacityPolicy.
    std::size_t startup_planning_headroom_bytes = kDefaultStartupPlanningHeadroomBytes;
    std::uint32_t max_concurrency      = 1;
    std::uint32_t max_pending_requests = 16;
    // How long a request may wait for a lane before it is answered with a queue timeout.
    // 0 means "derive from max_context" (default_pending_timeout_ms below): a fixed number cannot
    // be right for both a 1k chat turn and a 256k document, and the wrong one either expires a
    // healthy queue or keeps a stuck client forever. Measured on this box: 163k tokens prefill in
    // 103.5 s, so a full 256k request needs ~180-200 s of service before its own decode starts.
    std::uint32_t pending_timeout_ms   = 0;
    std::uint32_t prefill_chunk        = 1024;
    KvCacheStorage kv_cache            = KvCacheStorage::BFloat16;
    // appendix IK: resolved once at startup; `On`/`Auto` only ever install a window when the KV
    // dtype has an absent-page path (nvfp4 does not).
    EvictionContract evict_contract    = EvictionContract::Off;
    std::uint32_t    evict_sink_pages  = 1;
    std::uint32_t    evict_window_pages = 4;
    SpeculativeOptions speculative;
    std::size_t media_cache_bytes = kDefaultMediaCacheBytes;
    std::size_t media_live_bytes  = kDefaultMediaLiveBytes;
    // Zero selects a bounded worker count from the detected host concurrency.
    std::uint32_t media_preprocess_threads = 0;
    bool enable_vision                     = false;
    bool use_cuda_graph                    = true;
    bool wddm_evictable_budget              = false; // Windows: budget against total VRAM minus DWM floor
    // port (sm_89): routed expert weights live in the artifact and stream into a Device pool of
    // this many bytes instead of staying resident. Zero keeps every expert resident.
    std::size_t expert_cache_bytes          = 0;
    // port (sm_89): stream from a retained Host replica instead of the artifact file.
    bool expert_host_copy                   = false;
    ContextCacheOptions context_cache;
    ContextCostOptions context_cost;
    StartupObserver startup_observer;
    // Optional. When set, the request path asks it for a checkpoint once the local pool has no
    // candidate, and prefills as usual if it has nothing. Empty means the engine never looks
    // outside itself. It lives here for the same reason startup_observer does: options already
    // carry the runtime pieces the engine calls back into, and this is one more.
    std::shared_ptr<CheckpointCacheBackend> checkpoint_cache;
};

// The queue timeout a context length asks for, used when EngineOptions::pending_timeout_ms is 0.
//
// A fixed timeout cannot serve both ends of the range: 30 s answered a healthy 8-request queue with
// 503s at 30.48 s (measured: the third batch was two seconds from admission), while a 256k request
// does not even finish its prefill in 180 s. So the default scales with the context:
//   * one full-context prefill at a conservative 1400 tok/s - measured 1600 tok/s at 163k on this box
//     (103.5 s), and attention is quadratic in the prefix, so 256k extrapolates to ~1.8x that time;
//   * 1.5x that figure, which covers the quadratic tail plus the decode that follows the prefill;
//   * floored at 60 s (a 1k turn must not be judged by a 1 s budget) and capped at 15 minutes, the
//     same ceiling the engine's own deadline extension uses.
// Computed: 8k -> 69 s, 32k -> 94 s, 131k -> 201 s, 256k -> 334 s.
[[nodiscard]] inline std::uint32_t default_pending_timeout_ms(std::uint32_t max_context) {
    const double prefill_seconds = static_cast<double>(max_context) / 1400.0;
    double milliseconds          = prefill_seconds * 1500.0 + 60000.0;
    if (milliseconds < 60000.0) { milliseconds = 60000.0; }
    if (milliseconds > 900000.0) { milliseconds = 900000.0; }
    return static_cast<std::uint32_t>(milliseconds);
}

enum class SamplingMode : std::uint8_t {
    Thinking,
    NonThinking,
};

// Immutable model-owned values used when a request does not override a sampling field. Seed is
// deliberately excluded: it is an execution choice rather than a model recommendation.
struct SamplingPreset {
    float temperature       = 0.0F;
    std::int32_t top_k      = 0;
    float top_p             = 1.0F;
    float min_p             = 0.0F;
    float presence_penalty  = 0.0F;
    float frequency_penalty = 0.0F;
};

struct ModelSamplingDefaults {
    SamplingPreset thinking;
    SamplingPreset non_thinking;

    [[nodiscard]] constexpr const SamplingPreset& for_mode(SamplingMode mode) const noexcept {
        return mode == SamplingMode::Thinking ? thinking : non_thinking;
    }
};

// Public request-side overrides. std::nullopt means "use the registered model/mode default";
// explicit zero remains a real override (including temperature=0 for exact argmax).
struct SamplingOverrides {
    std::optional<float> temperature;
    std::optional<std::int32_t> top_k;
    std::optional<float> top_p;
    std::optional<float> min_p;
    std::optional<float> presence_penalty;
    std::optional<float> frequency_penalty;
    std::optional<std::uint64_t> seed;
};

// Complete parameters after Engine resolution. Target runtimes consume only this type.
struct ResolvedSamplingParameters {
    float temperature       = 0.0F;
    std::int32_t top_k      = 20;
    float top_p             = 1.0F;
    float min_p             = 0.0F;
    float presence_penalty  = 0.0F;
    float frequency_penalty = 0.0F;
    std::uint64_t seed      = 0;
};

enum class OutputChannel : std::uint8_t {
    Content,
    Reasoning,
};

struct StopString {
    std::string text;
    OutputChannel channel  = OutputChannel::Content;
    bool include_in_output = false;
};

struct StopPolicy {
    std::vector<TokenId> token_ids;
    std::vector<StopString> strings;
    bool include_model_defaults = true;
    bool publish_stop_token     = false;
};

struct ThinkingControlOptions {
    // Positive maximum accepted model-origin tokens while the Qwen thinking phase remains open.
    // Omitted means unlimited. Injected target-control tokens consume the total output budget but
    // not this model-origin budget.
    std::optional<std::uint32_t> budget;
};

struct ExecutionOptions {
    SamplingOverrides sampling;
    std::uint32_t requested_output_tokens = 0;
    bool allow_prefix_reuse               = true;
    ThinkingControlOptions thinking;
    // Loop-adapter cache identity for this request: 0 = no adapter, 1 = loaded adapter running its
    // stock single-pass bypass, >= 2 = Strata-compatible loop_cache_key hash of the active depth
    // and LoopCD settings. Unset lets the program derive it from the loaded adapter and the global
    // bypass; serving sets it explicitly so per-request loop_passes/LoopCD overrides are isolated.
    std::optional<std::uint64_t> loop_key;
    // True when this request owns the adapter depth for its whole lifetime (explicit per-request
    // loop_passes). A control-plane loop switch may rebase shared requests to a new loop_key but
    // must never rebase a pinned request.
    bool loop_key_pinned = false;
};

struct OutputOptions {
    bool raw                     = false;
    bool preserve_special_tokens = false;
    // Presentation constraint supplied by the protocol adapter. It bounds only Qwen's emitted
    // function-name grammar; it does not require the name to match a currently declared tool.
    std::uint32_t tool_name_max_length = 128;
};

enum class OutputConstraintKind : std::uint8_t { Grammar, JsonObject, JsonSchema, Choice, Regex };

// Constrains generated content; Chat reasoning retains the model's framing. Source is owning
// GBNF, JSON Schema or regex text. Choice owns literal alternatives; JsonObject has no payload.
struct OutputConstraint {
    OutputConstraintKind kind = OutputConstraintKind::Grammar;
    std::string source;
    std::vector<std::string> choices;

    [[nodiscard]] static OutputConstraint grammar(std::string source) {
        return {OutputConstraintKind::Grammar, std::move(source), {}};
    }

    [[nodiscard]] static OutputConstraint json_object() {
        return {OutputConstraintKind::JsonObject, {}, {}};
    }

    [[nodiscard]] static OutputConstraint json_schema(std::string source) {
        return {OutputConstraintKind::JsonSchema, std::move(source), {}};
    }

    [[nodiscard]] static OutputConstraint choice(std::vector<std::string> values) {
        return {OutputConstraintKind::Choice, {}, std::move(values)};
    }

    [[nodiscard]] static OutputConstraint regex(std::string pattern) {
        return {OutputConstraintKind::Regex, std::move(pattern), {}};
    }

    bool operator==(const OutputConstraint&) const = default;
};

enum class ToolChoiceMode : std::uint8_t { Auto, None, Required };
// Basic protects every tool call. Automatic applies constraints only for strict tools or an
// explicit selection/count policy.
enum class ToolConstraintMode : std::uint8_t { Automatic, Basic };

// Declarations belong to PromptOptions. Selection and cardinality affect this generation only.
struct ToolChoice {
    ToolChoiceMode mode = ToolChoiceMode::Auto;
    std::optional<std::vector<std::string>> allowed_names;
    bool parallel                  = true;
    ToolConstraintMode constraints = ToolConstraintMode::Basic;
};

struct RequestOptions {
    std::optional<OutputConstraint> constraint;
    ToolChoice tool_choice;
    ExecutionOptions execution;
    StopPolicy stop;
    OutputOptions output;
    // The number the caller's own request log uses. serve numbers requests at its HTTP edge and
    // prints `req#<n> started` / `req#<n> done`; the engine's lines ([admit], [queue], [ckpt]) are
    // about the same request, so they print this number too and one request keeps ONE id across both
    // halves of the log. 0 means the caller has no such number (CLI, tests, warmup) and the engine's
    // own counter is printed instead - the two are never mixed for one request.
    std::uint64_t client_request_id = 0;
};

enum class MediaKind : std::uint8_t {
    Image,
    Video,
};

enum class ImageResizePolicy : std::uint8_t {
    Downsize,
    RejectOversized,
};

struct OwnedMedia {
    MediaKind kind = MediaKind::Image;
    std::vector<std::uint8_t> bytes;
    std::string media_type;
    std::string source_name;
    ImageResizePolicy image_resize_policy = ImageResizePolicy::Downsize;
};

struct ToolCall {
    std::string id;
    std::string name;
    std::string arguments_json;
};

enum class ToolCallStatus : std::uint8_t { InProgress, Complete, Incomplete };

// Model-origin structured output. Incomplete arguments are an unmodified JSON prefix, not an
// executable call. Protocol adapters own wire identifiers and their incomplete-result projection.
struct GeneratedToolCall {
    std::string name;
    std::string arguments_json;
    ToolCallStatus status = ToolCallStatus::Complete;

    [[nodiscard]] friend constexpr bool
    operator==(const GeneratedToolCall&, const GeneratedToolCall&) noexcept = default;
};

// Diagnostics for model-origin tool-call markup. Free generation can return an unrecognized tool
// header as text. Once a declared function has started, malformed output is a request error and
// previously published arguments are never retracted. DuplicateParameter and TrailingContent are
// retained for the request-log schema but are no longer produced by the incremental decoder.
enum class ToolCallParseFallbackReason : std::uint8_t {
    None,
    MalformedStructure,
    DuplicateParameter,
    InvalidToolName,
    UndeclaredTool,
    TrailingContent,
};

[[nodiscard]] inline constexpr const char*
tool_call_parse_fallback_reason_name(ToolCallParseFallbackReason reason) noexcept {
    switch (reason) {
    case ToolCallParseFallbackReason::None:
        return "none";
    case ToolCallParseFallbackReason::MalformedStructure:
        return "malformed_structure";
    case ToolCallParseFallbackReason::DuplicateParameter:
        return "duplicate_parameter";
    case ToolCallParseFallbackReason::InvalidToolName:
        return "invalid_tool_name";
    case ToolCallParseFallbackReason::UndeclaredTool:
        return "undeclared_tool";
    case ToolCallParseFallbackReason::TrailingContent:
        return "trailing_content";
    }
    return "malformed_structure";
}

struct ToolCallParseDiagnostics {
    bool marker_seen                            = false;
    std::uint32_t structured_call_count         = 0;
    std::uint32_t empty_arguments_omitted       = 0;
    std::uint32_t schema_mismatch_arguments     = 0;
    ToolCallParseFallbackReason fallback_reason = ToolCallParseFallbackReason::None;

    [[nodiscard]] friend constexpr bool
    operator==(const ToolCallParseDiagnostics&, const ToolCallParseDiagnostics&) noexcept = default;
};

// Wire-independent conversation authority. Protocol adapters preserve these roles and their
// ordering; a target frontend owns any model-specific role lowering.
enum class ChatRole : std::uint8_t {
    System,
    Developer,
    User,
    Assistant,
    Tool,
};

enum class MessagePartKind : std::uint8_t {
    Text,
    Media,
};

struct MessagePart {
    MessagePartKind kind = MessagePartKind::Text;
    std::string text;
    OwnedMedia media;
};

struct ChatMessage {
    ChatRole role = ChatRole::User;
    std::vector<MessagePart> parts;
    std::string reasoning_content;
    std::vector<ToolCall> tool_calls;
    std::string tool_call_id;
};

enum class ReasoningEffort : std::uint8_t {
    None,
    Minimal,
    Low,
    Medium,
    High,
    XHigh,
    Max,
};

[[nodiscard]] constexpr std::string_view reasoning_effort_name(ReasoningEffort effort) noexcept {
    switch (effort) {
    case ReasoningEffort::None:
        return "none";
    case ReasoningEffort::Minimal:
        return "minimal";
    case ReasoningEffort::Low:
        return "low";
    case ReasoningEffort::Medium:
        return "medium";
    case ReasoningEffort::High:
        return "high";
    case ReasoningEffort::XHigh:
        return "xhigh";
    case ReasoningEffort::Max:
        return "max";
    }
    return {};
}

enum class PromptContinuationMode : std::uint8_t {
    NewAssistantTurn,
    ContinueFinalAssistant,
};

struct PromptOptions {
    PromptContinuationMode continuation = PromptContinuationMode::NewAssistantTurn;
    std::optional<bool> enable_thinking;
    std::optional<ReasoningEffort> reasoning_effort;
    std::optional<bool> preserve_thinking;
    // JSON object of template parameters. Unset typed fields leave template defaults intact.
    std::string chat_template_kwargs_json;
    bool add_vision_id = false;
    std::vector<std::string> tool_jsons;
};

enum class PromptCacheMarkerKind : std::uint8_t {
    SharedStablePrefix,
    PrivateLongAnchor,
};

enum class SharedCandidateEvidence : std::uint8_t {
    None               = 0,
    ExplicitBoundary   = 1U << 0U,
    RequestedAutomatic = 1U << 1U,
    DefaultAutomatic   = 1U << 2U,
    EngineStructural   = 1U << 3U,
};

[[nodiscard]] constexpr SharedCandidateEvidence operator|(SharedCandidateEvidence left,
                                                          SharedCandidateEvidence right) noexcept {
    return static_cast<SharedCandidateEvidence>(static_cast<std::uint8_t>(left) |
                                                static_cast<std::uint8_t>(right));
}

constexpr SharedCandidateEvidence& operator|=(SharedCandidateEvidence& left,
                                              SharedCandidateEvidence right) noexcept {
    left = left | right;
    return left;
}

[[nodiscard]] constexpr bool has_shared_candidate_evidence(SharedCandidateEvidence value,
                                                           SharedCandidateEvidence evidence) {
    return (static_cast<std::uint8_t>(value) & static_cast<std::uint8_t>(evidence)) != 0;
}

enum class PromptCacheMarkerLocation : std::uint8_t {
    MessageBoundary,
    MessagePartBoundary,
    LeadingInstructionBoundary,
    ToolBoundary,
};

struct PromptCacheMarker {
    std::uint32_t after_message_count  = 0;
    PromptCacheMarkerKind kind         = PromptCacheMarkerKind::SharedStablePrefix;
    SharedCandidateEvidence evidence   = SharedCandidateEvidence::ExplicitBoundary;
    PromptCacheMarkerLocation location = PromptCacheMarkerLocation::MessageBoundary;
    // Byte count within the untrimmed leading System/Developer message.
    std::uint32_t leading_instruction_bytes = 0;
    std::uint32_t after_tool_count          = 0;
    // For MessagePartBoundary, after_message_count identifies the containing message using a
    // one-based count and this value identifies the number of serialized parts within it.
    std::uint32_t after_message_part_count = 0;

    [[nodiscard]] friend constexpr bool operator==(PromptCacheMarker,
                                                   PromptCacheMarker) noexcept = default;
};

struct ContextCacheHints {
    std::optional<std::string> session_key;
    std::vector<PromptCacheMarker> markers;
    // Protocols with their own automatic/explicit write policy disable the Engine's structural
    // candidates. Exact reads from already-published shared prefixes remain enabled.
    bool allow_engine_automatic_shared_prefixes = true;
    // Advance the named session lineage when session_key is present. This does not require an
    // anonymous content-matched source to be retained.
    bool update_session_index = true;
};

struct PromptInput {
    std::vector<ChatMessage> messages;
    PromptOptions options;
    ContextCacheHints context_cache;
};

enum class RequestErrorKind : std::uint8_t {
    InvalidToolConstraint,
    InvalidToolOutput,
    InvalidGrammar,
    InvalidChoice,
    InvalidRegex,
    InvalidJsonSchema,
    UnsupportedJsonSchema,
    UnsatisfiableJsonSchema,
    ConstraintDeadEnd,
    ContextLengthExceeded,
    ThinkingBudgetCapacityInsufficient,
    MediaBudgetExceeded,
    InvalidMedia,
    Overloaded,
    QueueTimeout,
    Cancelled,
    Unavailable,
};

enum class RequestErrorSource : std::uint8_t { OutputConstraint, Tools };

class RequestError final : public std::invalid_argument {
public:
    RequestError(RequestErrorKind kind, std::string message, std::string pointer = {},
                 RequestErrorSource source = RequestErrorSource::OutputConstraint)
        : std::invalid_argument(std::move(message)), kind_(kind), pointer_(std::move(pointer)),
          source_(source) {}

    [[nodiscard]] RequestErrorKind kind() const noexcept { return kind_; }

    [[nodiscard]] RequestErrorSource source() const noexcept { return source_; }

    [[nodiscard]] const std::string& pointer() const noexcept { return pointer_; }

private:
    RequestErrorKind kind_;
    std::string pointer_;
    RequestErrorSource source_;
};

struct PromptSummary {
    bool starts_in_reasoning    = false;
    std::uint32_t prompt_tokens = 0;
    bool has_media              = false;
};

struct PromptPreparationStats {
    double seconds                       = 0.0;
    double media_preprocess_seconds      = 0.0;
    double media_preprocess_work_seconds = 0.0;
    double tokenize_seconds              = 0.0;
    std::size_t media_items              = 0;
    std::size_t media_bytes              = 0;
    std::uint64_t raw_patches            = 0;
    std::uint64_t vision_tokens          = 0;
    std::size_t patch_bytes              = 0;
    std::size_t media_cache_hits         = 0;
    std::size_t media_cache_misses       = 0;
    std::size_t media_singleflight_waits = 0;
    std::size_t built_patch_bytes        = 0;
    std::size_t reused_patch_bytes       = 0;
};

struct MediaCacheSummary {
    std::size_t capacity_bytes       = 0;
    std::size_t live_capacity_bytes  = 0;
    std::size_t retained_bytes       = 0;
    std::size_t live_bytes           = 0;
    std::size_t entries              = 0;
    std::size_t inflight             = 0;
    std::size_t queued_tasks         = 0;
    std::size_t active_tasks         = 0;
    std::uint32_t preprocess_threads = 0;
    std::uint64_t hits               = 0;
    std::uint64_t misses             = 0;
    std::uint64_t singleflight_waits = 0;
    std::uint64_t evictions          = 0;
    std::uint64_t oversize_bypasses  = 0;
};

enum class FinishReason : std::uint8_t {
    None,
    OutputLimit,
    ContextCapacity,
    StopToken,
    StopString,
    Cancelled,
};

struct OutputDelta {
    OutputChannel channel = OutputChannel::Content;
    std::string text;
};

struct ToolCallStart {
    std::uint32_t index = 0;
    std::string name;
};

struct ToolArgumentsDelta {
    std::uint32_t index = 0;
    std::string text;
    // A complete parameter value has been decoded. Protocols requesting buffered parameters can
    // flush here without parsing or interpreting the model's private framing themselves.
    bool parameter_complete = false;
};

struct ToolCallEnd {
    std::uint32_t index   = 0;
    ToolCallStatus status = ToolCallStatus::Complete;
};

// Committed output is an ordered stream: text/reasoning deltas and tool-call lifecycle events.
using OutputEvent = std::variant<OutputDelta, ToolCallStart, ToolArgumentsDelta, ToolCallEnd>;

// Exact prompt accounting selected at admission. Streaming consumers receive this once before any
// OutputEvent, after the prefix choice and materialization reservation are committed and before
// transfer/prefill execution.
struct GenerationStart {
    PromptSummary prompt;
    std::uint32_t reused_prompt_tokens = 0;
};

// Cumulative prompt frontier published only after the corresponding Program work has completed.
// The Engine owns the request-relative clock and accounting; protocol adapters choose names and
// units for the wire representation.
struct PromptProgress {
    std::uint32_t total_prompt_tokens     = 0;
    std::uint32_t reused_prompt_tokens    = 0;
    std::uint32_t processed_prompt_tokens = 0;
    std::uint64_t elapsed_ns              = 0;
};

// Cumulative timing snapshot at one stable output-commit boundary. Generated tokens count model
// and Engine-injected tokens accepted into the sequence, independently of whether the Frontend has
// enough visible bytes to publish an OutputEvent for that boundary.
struct GenerationTimingObservation {
    std::uint32_t generated_tokens      = 0;
    std::uint64_t prompt_elapsed_ns     = 0;
    std::uint64_t generation_elapsed_ns = 0;
};

class OutputSink {
public:
    virtual ~OutputSink()                                   = default;
    virtual void start(GenerationStart start)               = 0;
    virtual void progress(PromptProgress progress)          = 0;
    virtual void timing(GenerationTimingObservation timing) = 0;
    virtual void publish(OutputEvent event)                 = 0;
    // Convenience for text-only producers and consumers; every event still travels as OutputEvent.
    void publish(OutputDelta delta) { publish(OutputEvent(std::move(delta))); }
};

enum class OutputConsumerMode : std::uint8_t {
    Aggregate,
    Streaming,
};

enum class GenerationSchedulingTransition : std::uint8_t {
    PauseStarted,
    Paused,
    RestoreStarted,
    Restored,
    ReplayComplete,
    RecoveryComplete,
    SnapshotRevoked,
    Terminal,
};

enum class GenerationRecoveryRoute : std::uint8_t { None, Direct, Snapshot, Replay };

// Session-owned mathematical frontiers for one restoration. A replay rebuilds
// [begin_frontier, target_frontier); `frontier` advances only with completed work. Completing that
// range does not release recovery protection: the first NEW unit must commit.
//
// Direct is the zero-history case: a request paused before its first committed unit has nothing to
// rebuild, so it resumes into its saved lifecycle instead of entering Replay with an empty range -
// a replay whose target equals its cursor can never complete, and that was the stall.
struct RecoveryProgress {
    GenerationRecoveryRoute route = GenerationRecoveryRoute::None;
    std::uint32_t begin_frontier  = 0;
    std::uint32_t frontier        = 0;
    std::uint32_t target_frontier = 0;
};

// One live request, as the Engine publishes it for monitoring. A PROJECTION, not the record: only
// the fields an operator can act on, copied under the engine's own lock so a reader never touches
// worker state. `state` and `owner` are static strings, never per-call allocations.
struct RequestSnapshot {
    std::uint64_t id                = 0;
    std::uint32_t prompt_tokens     = 0;
    std::uint32_t generated_tokens  = 0;
    std::uint64_t preemptions       = 0;
    std::uint64_t snapshot_restores = 0;
    std::uint64_t direct_restores   = 0;
    std::uint64_t replay_restores   = 0;
    std::uint64_t replayed_tokens   = 0;
    // Which route restored this request and how far its rebuild has got. None before any resume.
    RecoveryProgress recovery;
    // True while the request still holds the recovery capacity of its last restoration, i.e. until
    // the first NEW unit commits.
    bool recovery_pending = false;
    bool resident         = false;
    // "waiting" / "materializing" / "prefill" / "decode" / "replay" / "paused" / "finishing".
    const char* state = "waiting";
    // Which service owns the request: "generation" or "scoring".
    const char* owner = "generation";
    // Steady-clock time of the last committed token, 0 when nothing has committed yet.
    std::uint64_t last_progress_ns = 0;
};

// Sparse lifecycle observations captured by the Engine worker and delivered by wait() on the
// consumer thread. Counter deltas between boundaries, less the request's own deltas, measure
// other requests' completed work during recovery. Decode includes forced control tokens.
struct GenerationSchedulingObservation {
    GenerationSchedulingTransition transition = GenerationSchedulingTransition::PauseStarted;
    GenerationRecoveryRoute route             = GenerationRecoveryRoute::None;
    std::uint64_t engine_request_id           = 0;
    std::uint64_t steady_ns                   = 0;
    std::uint64_t elapsed_ns                  = 0;
    std::uint64_t preemption_index            = 0;
    std::uint64_t global_prefill_tokens       = 0;
    std::uint64_t global_decode_tokens        = 0;
    std::uint64_t global_replayed_tokens      = 0;
    std::uint64_t request_prefill_tokens      = 0;
    std::uint64_t request_decode_tokens       = 0;
    std::uint64_t request_replayed_tokens     = 0;
};

using GenerationSchedulingObserver = std::function<void(const GenerationSchedulingObservation&)>;

// Emitted once on the first accepted model/control token, delivered by wait() in either consumer
// mode. Submission elapsed includes queueing and binding; preparation is reported separately.
struct GenerationFirstTokenObservation {
    double prepare_seconds              = 0.0;
    double elapsed_since_submit_seconds = 0.0;
    double queue_wait_seconds           = 0.0;
};

using GenerationFirstTokenObserver = std::function<void(const GenerationFirstTokenObservation&)>;

// Observation affects only request publication. It never changes model execution, output
// semantics, scheduling, or cache selection. Live output timings and prompt progress require a
// Streaming consumer; phase timings and scheduling observations also support Aggregate consumers.
struct GenerationObservationOptions {
    bool phase_timings   = false;
    bool live_timings    = false;
    bool prompt_progress = false;
    // Optional for either consumer mode. No scheduling events are retained when unset.
    GenerationSchedulingObserver scheduling;
    GenerationFirstTokenObserver first_token;
};

class CancellationView {
public:
    CancellationView() = default;
    explicit CancellationView(std::function<bool()> requested);

    [[nodiscard]] bool requested() const;

private:
    std::function<bool()> requested_;
};

// Deadline and cancellation apply to all host-side prompt preparation work. Empty values mean
// unbounded preparation.
struct PreparationControl {
    std::chrono::steady_clock::time_point deadline;
    CancellationView cancellation;
};

// Request-stage wall timings retained for end-to-end latency/rate reporting. Prefill/decode are
// Program execution elapsed time and include Device completion waits; total also includes queueing
// and other request lifetime. They are not Host-work phases. GenerationEngineTiming below is the
// direct, mutually-exclusive Host observation contract.
struct GenerationTimings {
    double prepare_seconds     = 0.0;
    double first_token_seconds = 0.0;
    double vision_seconds      = 0.0;
    double prefill_seconds     = 0.0;
    double decode_seconds      = 0.0;
    // Prompt wall time begins at the successful initial binding attempt and ends at the first
    // accepted output token. Generation spans the first through last accepted output token and
    // therefore has N-1 token intervals.
    double prompt_wall_seconds     = 0.0;
    double generation_wall_seconds = 0.0;
    double total_seconds           = 0.0;
};

// Wall elapsed time directly observed in Engine-owned regions. "Exposed" values are latency
// exposure: every active request delayed by one compact-batch unit observes that unit's full
// elapsed time, so values from concurrent requests must not be summed. Device wait is reported
// separately from Host-active work.
struct GenerationEngineTiming {
    double queue_wait_seconds                    = 0.0;
    double engine_boundary_exposed_seconds       = 0.0;
    double program_submit_exposed_seconds        = 0.0;
    double program_post_exposed_seconds          = 0.0;
    double engine_commit_output_exposed_seconds  = 0.0;
    double engine_maintenance_exposed_seconds    = 0.0;
    double device_wait_exposed_seconds           = 0.0;
    double constraint_draft_wait_exposed_seconds = 0.0;
    double decode_host_exposed_seconds           = 0.0;
    double decode_device_wait_exposed_seconds    = 0.0;
    std::uint64_t prefill_units                  = 0;
    std::uint64_t decode_rounds                  = 0;
    std::uint64_t control_units                  = 0;
};

// Request-owned scheduling observations. Restore counters count completed restorations;
// replayed_tokens counts tokens actually recomputed, including previously generated output;
// these tokens are separate from initial prompt prefill and delivered output. paused_ns covers
// pause preparation, waiting and binding restoration, excluding replay computation.
// Transfer bytes count request-owned payload submitted for binding, capture,
// pause and restore; background cache maintenance remains in the Engine-wide counters.
struct GenerationSchedulingStats {
    std::uint64_t preemptions          = 0;
    std::uint64_t snapshot_restores    = 0;
    std::uint64_t replay_restores      = 0;
    std::uint64_t direct_restores      = 0;
    std::uint64_t replayed_tokens      = 0;
    std::uint64_t paused_ns            = 0;
    std::uint64_t device_to_host_bytes = 0;
    std::uint64_t host_to_device_bytes = 0;
};

// Request-owned execution work. GPU stream intervals overlap Host submission and completion
// waits; they are evidence about Device work, not an additional wall-time component.
struct GenerationWorkTiming {
    double submit_seconds = 0.0;
    double wait_seconds   = 0.0;
    double post_seconds   = 0.0;
    double gpu_seconds    = 0.0;
};

struct GenerationTransferTiming {
    std::uint64_t bytes = 0;
    double seconds      = 0.0;
};

// Frozen immediately before the first nonempty public output delta is published. This boundary
// differs from the first accepted model token and from the client's first HTTP output. Elapsed
// starts at Engine submission, excluding Frontend preparation. Initial queue, initial binding,
// paused time and the remaining resident interval partition this Engine wall time.
struct GenerationFirstOutputTiming {
    double elapsed_seconds         = 0.0;
    double initial_binding_seconds = 0.0;
    GenerationEngineTiming engine;
    GenerationWorkTiming prefill;
    GenerationWorkTiming replay;
    GenerationSchedulingStats scheduling;
    std::uint32_t computed_prefill_tokens = 0;
    // Resources: State, Main KV, Backend KV. Directions: D2H, H2D, D2D.
    // Completed request-owned transfers only; background reclamation remains Engine-wide.
    std::array<std::array<GenerationTransferTiming, 3>, 3> context_transfers{};
};

struct SpeculativeStats {
    SpeculativeBackend backend    = SpeculativeBackend::None;
    bool enabled                  = false;
    std::uint32_t draft_window    = 0;
    std::uint64_t rounds          = 0;
    std::uint64_t drafted_tokens  = 0;
    std::uint64_t accepted_tokens = 0;
    std::uint64_t fallback_steps  = 0;
    std::vector<std::uint64_t> accepted_per_position;
};

struct ThinkingBudgetStats {
    std::optional<std::uint32_t> configured_budget;
    // Model-origin tokens accepted while thinking remained open, with or without a budget.
    std::uint32_t model_thinking_tokens = 0;
    // Complete tokenizer-derived target-control suffix committed by Engine.
    std::uint32_t injected_tokens = 0;
    bool applied                  = false;
};

enum class ConstraintCacheAccess : std::uint8_t { Hit, Built, Waited };
enum class ConstraintOutputBranch : std::uint8_t { Undecided, Content, Tools };

// State describes the committed output language, including an assistant continuation prefix.
// Work includes speculative lookahead that was subsequently rolled back. Times are subintervals
// of existing request timings, not extra latency to add to them.
struct ConstraintObservation {
    ConstraintOutputBranch branch   = ConstraintOutputBranch::Undecided;
    bool complete                   = false;
    bool terminated                 = false;
    ConstraintCacheAccess cache     = ConstraintCacheAccess::Hit;
    bool timings_collected          = false;
    double prepare_seconds          = 0.0;
    double mask_seconds             = 0.0;
    double matcher_seconds          = 0.0;
    std::uint64_t mask_positions    = 0;
    std::uint64_t mask_upload_bytes = 0;
};

enum class PrefixReusePath : std::uint8_t {
    Root,
    Checkpoint,
};

enum class AdmissionFallbackReason : std::uint8_t {
    None,
    SourceInvalid,
    SourceRevoked,
    CostChanged,
    CapacityLimit,
    IsolatedCapacity,
};

struct GenerationAdmissionStats {
    std::uint32_t preferred_reused_tokens = 0;
    // Subset of initial queue wait, not additional TTFT. Includes waiting for a lane
    // after a useful source has been selected.
    double source_wait_seconds              = 0.0;
    std::uint32_t revoked_checkpoints       = 0;
    AdmissionFallbackReason fallback_reason = AdmissionFallbackReason::None;
};

struct GenerationResult {
    // Unique within this Engine instance; diagnostic correlation only.
    std::uint64_t engine_request_id = 0;
    PromptSummary prompt;
    std::vector<TokenId> generated_token_ids;
    std::string content;
    std::string reasoning;
    std::vector<GeneratedToolCall> tool_calls;
    ToolCallParseDiagnostics tool_call_parse;
    std::uint32_t reasoning_tokens = 0;
    FinishReason finish_reason     = FinishReason::None;
    std::optional<std::string> matched_stop_string;
    std::uint32_t reused_prompt_tokens = 0;
    // Completed initial prefill, excluding cached tokens and separately counted replay work.
    std::uint32_t computed_prefill_tokens = 0;
    PrefixReusePath prefix_reuse_path     = PrefixReusePath::Root;
    GenerationTimings timings;
    GenerationEngineTiming engine_timing;
    GenerationSchedulingStats scheduling;
    GenerationAdmissionStats admission;
    std::optional<GenerationFirstOutputTiming> first_output_timing;
    SpeculativeStats speculative;
    ThinkingBudgetStats thinking;
    std::optional<ConstraintObservation> constraint;
};

struct ArenaMemorySummary {
    std::size_t capacity_bytes  = 0;
    std::size_t used_bytes      = 0;
    std::size_t peak_used_bytes = 0;
};

// Logical regions within the one physical workspace allocation. These byte values describe
// layout and live extents and must not be added to workspace.capacity_bytes.
struct VisionWorkspaceMemorySummary {
    std::uint32_t aggregate_prompt_tokens = 0;
    std::uint32_t max_item_tokens         = 0;
    std::size_t general_capacity_bytes    = 0;
    std::size_t encode_peak_bytes         = 0;
    std::size_t handoff_offset_bytes      = 0;
    std::size_t handoff_capacity_bytes    = 0;
    std::size_t handoff_active_bytes      = 0;
    std::size_t handoff_peak_bytes        = 0;
};

struct GraphMemorySummary {
    // What captured execution costs to build again: the measured capture growth of this startup's
    // full configured graph set. Graphs are never released while serving, so this equals the
    // capture increment rather than a separately probed reconstruction.
    std::size_t rebuild_estimate_bytes = 0;
    // Signed free-memory deltas; negative when the driver returned more than it took.
    std::int64_t preparation_increment_bytes = 0;
    std::int64_t calibration_increment_bytes = 0;
    std::int64_t calibration_retained_bytes  = 0;
};

struct MemorySummary {
    int device                                = 0;
    std::uint32_t max_context                 = 0;
    KvCapacityMode kv_capacity_mode           = KvCapacityMode::Explicit;
    std::uint32_t kv_capacity                 = 0; // Resolved page-aligned Main KV capacity.
    std::uint32_t kv_capacity_page_groups     = 0;
    std::uint32_t kv_capacity_max_page_groups = 0;
    KvCacheStorage kv_cache                   = KvCacheStorage::BFloat16;
    ArenaMemorySummary weights;
    ArenaMemorySummary sequence;
    ArenaMemorySummary workspace;
    std::optional<VisionWorkspaceMemorySummary> vision_workspace;
    std::size_t minimum_runtime_reservation_bytes = 0;
    std::size_t kv_capacity_increment_bytes       = 0;
    std::size_t runtime_reservation_bytes         = 0;
    std::size_t available_after_weights_bytes     = 0;
    // Free device memory when the capacity plan was made (after weights, before our own pools):
    // the same instant as kv_planned_slack_bytes, so a shortfall means the device really changed.
    std::size_t available_after_startup_bytes     = 0;
    // Free device memory after every pool exists. Small here is expected and not a leak: the
    // expert cache, KV pages and state slots are this process's own allocations.
    std::size_t free_after_startup_bytes          = 0;
    // appendix IK: what the startup contract decision actually did, and why (bit 1 capacity
    // short, bit 2 retention inside the measured <2% band, bit 4 host budget sufficient,
    // bit 8 the KV dtype has an absent-page path). Reported so a skip is never silent.
    EvictionContract evict_contract_effective = EvictionContract::Off;
    std::uint32_t    evict_contract_reasons   = 0;
    std::size_t kv_capacity_headroom_bytes        = 0;
    std::size_t planned_slack_bytes               = 0;
    std::size_t workspace_logical_peak_bytes      = 0;
    // The plan's static, topology-based reservation for CUDA Graph driver/module storage. Kept
    // as the planning term; cuda_graph below is what startup actually measured.
    std::size_t cuda_graph_allowance_bytes        = 0;
    // Measured graph preparation cost, present only when this Program captured graphs. The
    // allowance above is the plan; this is the observed value, so the two can be compared.
    std::optional<GraphMemorySummary> cuda_graph;
    // Growth between the free-memory reading before final Program backing and the one after,
    // minus the explicit reservation. Driver/module storage and delayed loading land here.
    std::int64_t startup_retained_bytes = 0;
    std::size_t kv_payload_bytes                  = 0;
    // port (sm_89): the residency split as the running Program sees it. `kv_payload_bytes` above is
    // the Device-side payload of the resident page groups; `kv_host_payload_bytes` is the payload of
    // the logical pages that live in the Host tier. `kv_fetched_*` / `kv_spilled_*` are the live
    // counters for the swap paths, so "did a fetch actually happen" is a number, not an inference.
    std::uint32_t kv_logical_page_groups  = 0;
    std::uint32_t kv_resident_page_groups = 0;
    std::size_t kv_host_payload_bytes     = 0;
    std::uint64_t kv_fetched_pages        = 0;
    std::uint64_t kv_spilled_pages        = 0;
    std::uint64_t kv_fetched_bytes        = 0;
    std::uint64_t kv_spilled_bytes        = 0;
    // True when the Host context backing is pinned (DMA-able). False is the documented pageable
    // degradation, not a failure: the demotion/fetch copies then stage through the driver.
    bool host_context_pinned = false;
    // One shared physical Host context backing. Reserved bytes are included in occupied bytes;
    // State/KV occupancy below is a breakdown and must not be added to this ledger again.
    std::size_t host_context_capacity_bytes = 0;
    std::size_t host_context_occupied_bytes = 0;
    std::size_t host_context_reserved_bytes = 0;
    std::uint32_t host_state_occupied_slots = 0;
    std::size_t host_kv_occupied_bytes      = 0;
};

// Worker-owned monotonic nanosecond counters. Top-level Host phases are mutually exclusive;
// device_wait_ns is blocked wall time and is intentionally excluded from their sum. Detail values
// are subsets of a top-level phase and must not be added to Host-active time again.
struct RuntimeHostWorkStats {
    std::uint64_t engine_boundary_ns       = 0;
    std::uint64_t program_submit_ns        = 0;
    std::uint64_t program_post_ns          = 0;
    std::uint64_t engine_commit_output_ns  = 0;
    std::uint64_t engine_maintenance_ns    = 0;
    std::uint64_t device_wait_ns           = 0;
    std::uint64_t constraint_draft_wait_ns = 0;

    std::uint64_t decode_host_ns         = 0;
    std::uint64_t decode_device_wait_ns  = 0;
    std::uint64_t prefill_host_ns        = 0;
    std::uint64_t prefill_device_wait_ns = 0;
    std::uint64_t control_host_ns        = 0;
    std::uint64_t control_device_wait_ns = 0;
    std::uint64_t prefill_units          = 0;
    std::uint64_t control_units          = 0;

    std::uint64_t stats_publication_ns          = 0;
    std::uint64_t stats_publication_invocations = 0;
};

// Monotonic execution counters, boundary-consistent current gauges, and explicitly named last
// decision observations. Consumers derive interval counters by subtracting two snapshots.
struct RuntimeStats {
    RuntimeHostWorkStats host_work;
    // Full prompt counted once when initial binding succeeds; includes reused tokens.
    std::uint64_t prompt_tokens = 0;
    // All committed output tokens, including the first token and Engine-injected control tokens.
    std::uint64_t generated_tokens = 0;
    // Native verification work, using the same acceptance semantics as SpeculativeStats.
    std::uint64_t speculative_rounds          = 0;
    std::uint64_t speculative_draft_tokens    = 0;
    std::uint64_t speculative_accepted_tokens = 0;
    std::uint64_t speculative_fallback_steps  = 0;
    // Initial prompt tokens evaluated by prefill. Reused checkpoint-prefix tokens and replay
    // recomputation are excluded; replayed_tokens separately counts that additional model work.
    std::uint64_t computed_prefill_tokens = 0;
    // Tokens committed by decode rounds; the first token emitted by prefill is excluded.
    std::uint64_t committed_decode_tokens = 0;
    // Decode batch executions and the sum of their batch sizes.
    std::uint64_t decode_rounds             = 0;
    std::uint64_t decode_row_rounds         = 0;
    std::uint32_t running_requests          = 0;
    std::uint32_t prefilling_requests       = 0;
    std::uint32_t decode_ready_requests     = 0;
    std::uint32_t waiting_requests          = 0;
    std::uint32_t paused_requests           = 0;
    std::uint32_t replaying_requests        = 0;
    std::uint32_t materializing_requests    = 0;
    std::uint32_t capture_pending_requests  = 0;
    std::uint32_t terminal_pending_requests = 0;
    std::uint64_t active_captures_completed = 0;
    std::uint64_t active_captures_aborted   = 0;
    std::uint64_t preemptions               = 0;
    std::uint64_t snapshot_restores         = 0;
    std::uint64_t replay_restores           = 0;
    // Restorations that had no committed history to rebuild (paused before the first unit).
    std::uint64_t direct_restores = 0;
    std::uint64_t replayed_tokens           = 0;
    // appendix HX (plan item 9b; the counter itself dates from appendix HJ plan item 4): the idle
    // trigger is a SEPARATE trigger from the capacity path, so it gets its own counters.
    // `spilled_pages` cannot serve here: it counts the demote path and stays 0 while residency is kept
    // (appendix HH.2). `idle_reclaims` counts demotions of idle retained SharedPrefix checkpoints past
    // NINFER_KV_IDLE_RECLAIM_MS - the bytes stay in the Host arena, so a later request still reuses the
    // prefix by fetching (appendix HW); `idle_reclaims_refused` counts the demotions NOT made because
    // the Host arena could not hold the bytes - refusing rather than degrading to a recompute is the
    // designed behaviour there (appendix HC.1.3, ~8.4 s vs ~28 ms); `idle_reclaims_deferred` counts the
    // sweeps that stood down because the device arena was under capacity pressure (appendix IE,
    // criterion 5). One sweep produces at most one of the three.
    std::uint64_t idle_reclaims          = 0;
    std::uint64_t idle_reclaims_refused  = 0;
    std::uint64_t idle_reclaims_deferred = 0;

    std::uint64_t root_selections               = 0;
    std::uint64_t checkpoint_selections         = 0;
    std::uint64_t reused_prompt_tokens          = 0;
    std::uint32_t last_selected_frontier_tokens = 0;

    std::uint64_t state_moves                 = 0;
    std::uint64_t state_forks                 = 0;
    std::uint64_t materialization_state_forks = 0;
    std::uint64_t state_restores              = 0;
    std::uint64_t state_d2h_count             = 0;
    std::uint64_t state_h2d_count             = 0;
    std::uint64_t state_d2d_count             = 0;
    std::uint64_t state_d2h_bytes             = 0;
    std::uint64_t state_h2d_bytes             = 0;
    std::uint64_t state_d2d_bytes             = 0;
    double state_d2h_seconds                  = 0.0;
    double state_h2d_seconds                  = 0.0;
    double state_d2d_seconds                  = 0.0;

    std::uint64_t main_kv_d2h_pages    = 0;
    std::uint64_t main_kv_h2d_pages    = 0;
    std::uint64_t main_kv_d2d_pages    = 0;
    std::uint64_t main_kv_d2h_bytes    = 0;
    std::uint64_t main_kv_h2d_bytes    = 0;
    std::uint64_t main_kv_d2d_bytes    = 0;
    double main_kv_d2h_seconds         = 0.0;
    double main_kv_h2d_seconds         = 0.0;
    double main_kv_d2d_seconds         = 0.0;
    std::uint64_t backend_kv_d2h_pages = 0;
    std::uint64_t backend_kv_h2d_pages = 0;
    std::uint64_t backend_kv_d2d_pages = 0;
    std::uint64_t backend_kv_d2h_bytes = 0;
    std::uint64_t backend_kv_h2d_bytes = 0;
    std::uint64_t backend_kv_d2d_bytes = 0;
    double backend_kv_d2h_seconds      = 0.0;
    double backend_kv_h2d_seconds      = 0.0;
    double backend_kv_d2d_seconds      = 0.0;

    std::uint64_t pressure_spill_pages             = 0;
    std::uint64_t partial_tail_cow_pages           = 0;
    std::uint32_t device_state_occupied_slots      = 0;
    std::uint32_t host_state_occupied_slots        = 0;
    std::uint32_t device_main_kv_occupied_pages    = 0;
    std::uint32_t device_backend_kv_occupied_pages = 0;
    std::size_t host_kv_occupied_bytes             = 0;
    // Unified physical Host context occupancy. Reserved destinations are included in occupied.
    std::size_t host_context_occupied_bytes = 0;
    std::size_t host_context_reserved_bytes = 0;
    // Allocator lifetime high-water mark, including reserved transfer destinations.
    std::size_t host_context_peak_occupied_bytes = 0;
    double actual_context_transfer_seconds       = 0.0;
    // V10-85: the streaming leg's cost, measured where a layer pays it - the Host tier's artifact
    // read (models/common/text_arch/execution/host_expert_residency.h), the upload turn's submission plus
    // drain (core/expert_cache.cpp), and the whole FFN wall of a layer that staged a copy
    // (models/common/text_arch/execution/ffn.cpp), which is the term the price uses. Seconds since the process
    // started, like the KV tier counters; `expert_stage_layers` counts the layers that staged, so a
    // run that streams nothing reports zero of them and therefore a zero fill, and
    // core/expert_stage_stats.h turns the four into the per-layer number the bet prices.
    double        expert_stage_read_seconds  = 0.0;
    double        expert_stage_copy_seconds  = 0.0;
    double        expert_stage_layer_seconds = 0.0;
    std::uint64_t expert_stage_layers        = 0;
};

enum class ContextCostPresetSource : std::uint8_t {
    GenericDefault,
    CompiledDefault,
    External,
};

[[nodiscard]] inline constexpr const char*
context_cost_preset_source_name(ContextCostPresetSource source) noexcept {
    switch (source) {
    case ContextCostPresetSource::GenericDefault:
        return "generic-default";
    case ContextCostPresetSource::CompiledDefault:
        return "compiled-default";
    case ContextCostPresetSource::External:
        return "external";
    }
    return "unknown";
}

struct ContextCostSummary {
    ContextCostPresetSource transfer_source = ContextCostPresetSource::GenericDefault;
    ContextCostPresetSource prefill_source  = ContextCostPresetSource::GenericDefault;
    std::string hardware_class;
    std::string prefill_signature;
    std::filesystem::path preset_path;
};

struct LoadSummary {
    std::string architecture;
    std::string model_name;
    std::string cuda_sync_mode;
    std::vector<std::string> weight_formats;
    std::string prefill_signature;
    double load_seconds                = 0.0;
    double upload_seconds              = 0.0;
    std::uint64_t artifact_bytes_read  = 0;
    std::uint64_t host_to_device_bytes = 0;
    std::uint64_t peak_staging_bytes   = 0;
    std::size_t device_object_count    = 0;
    std::size_t host_object_count      = 0;
    ContextCostSummary context_cost;
    // Resolved KV page capacity (see runtime/engine/kv_capacity.cpp): how many 64-token pages the
    // pool got, how many the curve would allow, and how much device memory is left. Without these
    // an operator cannot tell how many KV pages were allocated or how much slack remains.
    std::uint32_t kv_main_page_groups                = 0;
    std::uint32_t kv_max_main_page_groups            = 0;
    std::uint32_t kv_resolved_tokens                 = 0;
    std::uint64_t kv_runtime_reservation_bytes       = 0;
    std::uint64_t kv_planned_slack_bytes             = 0;
    std::uint64_t kv_available_after_weights_bytes   = 0;
    std::uint64_t kv_available_after_startup_bytes   = 0;
    std::uint64_t kv_bytes_per_additional_page_group = 0;
    // port (sm_89): the residency split the plan was priced with - logical page groups (execution
    // tables / resolved tokens) vs the resident Device page groups, plus the payload each tier holds.
    std::uint32_t kv_logical_page_groups  = 0;
    std::uint32_t kv_resident_page_groups = 0;
    std::uint64_t kv_device_payload_bytes = 0;
    std::uint64_t kv_host_payload_bytes   = 0;
    // port (sm_89): the Device memory the residency plan held back on purpose (default 2 GiB,
    // NINFER_KV_RESIDENCY_SLACK_MB overrides). Priced out of the budget before the split is solved,
    // so it is the margin that keeps the driver from paging the KV pool after startup.
    std::uint64_t kv_residency_slack_bytes = 0;
};

} // namespace ninfer
