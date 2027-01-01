#pragma once

// v8 section 12 (runtime parameter bus), first phase: the controller mode.
//
// Three deployment modes name WHO the controller is optimizing for, not which rules it may read
// (v8 12.4 "lambda follows the SLO mode"):
//
//   auto         three measured criteria live, 3% revert protection, balanced lambda.
//   stable       host-backed and predictable: the freeze criterion is kept, the concurrency actuator
//                only lowers (static<80 goes serial immediately, never rises back), the score's
//                latency weight is 4x, and the KV host tier stays ON with just two physical
//                StateImages so a tight Device does not refuse startup: experts stream through the
//                Host tier and KV pages that do not fit the Device live in the Host tier.
//   performance  the concurrency rise is allowed to cost up to 5% before it is reverted, and the
//                prefetch actuator re-explores after its park instead of waiting for usefulness to
//                recover from below.
//
// The environment/CLI flag is the INITIAL VALUE channel only (v8 12.1: after startup the owner is
// the controller). set_controller_mode_initial() therefore refuses to run once any thread has read
// the mode: a mode that could be changed under a running engine is a different feature.

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string_view>

namespace ninfer {

enum class ControllerMode : std::uint8_t {
    Auto = 0,
    Stable = 1,
    Performance = 2,
};

[[nodiscard]] inline constexpr const char* controller_mode_name(ControllerMode mode) {
    switch (mode) {
    case ControllerMode::Stable: return "stable";
    case ControllerMode::Performance: return "performance";
    case ControllerMode::Auto: break;
    }
    return "auto";
}

// Parses "auto" / "stable" / "performance" (ASCII case-insensitive). Anything else is refused so a
// typo on a flag that steers a live controller cannot silently mean "auto".
[[nodiscard]] inline bool parse_controller_mode(std::string_view text, ControllerMode& out) {
    auto equals = [](std::string_view value, std::string_view lower) {
        if (value.size() != lower.size()) { return false; }
        for (std::size_t i = 0; i < value.size(); ++i) {
            const char c = value[i] | 0x20;
            if (c != lower[i]) { return false; }
        }
        return true;
    };
    if (equals(text, "auto")) {
        out = ControllerMode::Auto;
        return true;
    }
    if (equals(text, "stable")) {
        out = ControllerMode::Stable;
        return true;
    }
    if (equals(text, "performance")) {
        out = ControllerMode::Performance;
        return true;
    }
    return false;
}

namespace detail {

inline std::atomic<ControllerMode>& controller_mode_cell() {
    static std::atomic<ControllerMode> value{ControllerMode::Auto};
    return value;
}

// Whether controller_mode() has ever been read - the point after which the initial value is fixed.
inline std::atomic<bool>& controller_mode_read() {
    static std::atomic<bool> read{false};
    return read;
}

} // namespace detail

[[nodiscard]] inline ControllerMode controller_mode() {
    if (!detail::controller_mode_read().exchange(true)) {
        // First reader initializes from the environment: NINFER_CONTROLLER_MODE is the initial
        // value only, exactly like every other NINFER_* knob this phase.
        if (const char* text = std::getenv("NINFER_CONTROLLER_MODE");
            text != nullptr && *text != '\0') {
            ControllerMode parsed = ControllerMode::Auto;
            if (parse_controller_mode(text, parsed)) {
                detail::controller_mode_cell().store(parsed);
                std::fprintf(stderr, "[ctl] controller mode: %s (initial from "
                                     "NINFER_CONTROLLER_MODE)\n",
                             controller_mode_name(parsed));
                std::fflush(stderr);
            } else {
                std::fprintf(stderr,
                             "[ctl] NINFER_CONTROLLER_MODE='%s' is not "
                             "auto|stable|performance; keeping auto\n",
                             text);
                std::fflush(stderr);
            }
        }
    }
    return detail::controller_mode_cell().load();
}

// Applies a serve/CLI flag as the mode's initial value. Call before any engine exists (no worker
// thread may have read the mode yet). Returns false - with a printed reason - when the value is
// invalid or the mode has already been read; both are refusals, not silent clamps.
[[nodiscard]] inline bool set_controller_mode_initial(std::string_view text) {
    ControllerMode parsed = ControllerMode::Auto;
    if (!parse_controller_mode(text, parsed)) {
        std::fprintf(stderr,
                     "[ctl] controller mode '%.*s' is not auto|stable|performance; ignored\n",
                     static_cast<int>(text.size()), text.data());
        std::fflush(stderr);
        return false;
    }
    if (detail::controller_mode_read().exchange(true)) {
        std::fprintf(stderr,
                     "[ctl] controller mode already initialized; '%.*s' ignored "
                     "(the flag is an initial value only)\n",
                     static_cast<int>(text.size()), text.data());
        std::fflush(stderr);
        return false;
    }
    detail::controller_mode_cell().store(parsed);
    std::fprintf(stderr, "[ctl] controller mode: %s (initial from the command line)\n",
                 controller_mode_name(parsed));
    std::fflush(stderr);
    return true;
}

// T131: the RUNTIME owner's write. v8 12.1 says the environment/flag is the initial value and
// after startup the controller owns the mode - this is that ownership expressed as one write,
// made by the engine worker when the control plane delivers a mode (EngineCore's parked-request
// scheduling point). It marks the mode as read (so a late --controller-mode cannot overwrite it)
// and stores the value in the same cell every reader already consults - one value, one home.
inline void set_controller_mode_runtime(ControllerMode mode) {
    detail::controller_mode_read().store(true);
    detail::controller_mode_cell().store(mode);
}

// The mode's residency policy: WHO the tiering decision is taken for. It is a property of the
// deployment mode, exactly like the prefetch/concurrency rules the controller already derives from
// it, and it is what replaces the NINFER_KV_HOST_RESIDENCY / NINFER_STATE_IMAGE_DEVICE_SLOTS
// switches as the source of the default:
//
//   auto         Device + Host KV tiering on, eight physical StateImages - one per lane a
//                --max-concurrency 8 deployment can admit. Measured on the 24 GB card (N=8,
//                200-token greedy requests): two images expose only the two lanes a round can
//                address with a Device image, so eight concurrent requests serialize into ~4 waves
//                (46 tok/s aggregate, ~2 rows/round, 13.6 s TTFT) and a single 4K prompt pays a
//                ~40 s host-side prefill submission. Eight images give every admitted lane a Device
//                image: 81 tok/s counted on the same prompt (89 tok/s on a 300-word story prompt
//                that runs all eight lanes to 200 tokens), 1.5-2.2 s TTFT, 4.9 rows/round, and the
//                same 4K prompt returns in ~3.3 s. Single-stream does not regress: one lane still
//                reads exactly one image (CLI lanes=1, serve c=1 tok/token median 32.7 ms at two
//                images vs 32.8-33.1 ms at eight) and the 660 MiB the extra six images take from
//                the expert pool costs no measurable decode rate. The eight-image arm is therefore
//                the default in every dimension measured; the environment switch still wins when
//                set so a recorded two-image arm can be reproduced.
//   stable       Host-backed startup, not a refusal: KV host tiering stays ON with two physical
//                StateImages (the rest are Host replicas), so a 24 GB card can start a long-context
//                deployment without the KV capacity rejecting it. The capacity bet keeps the KV
//                target first and lets the expert Host tier cover the pool; the mode still sells
//                predictability through the only-lower concurrency actuator, the 1:1 prefill/decode
//                quota and the dial-free pool/KV edges. (Previously stable refused tiering and
//                required the whole KV in Device; that made 262k/4-lane starts fail instead of
//                streaming, which is the opposite of what the stable deployment is for.)
//   performance  Tiering on with four physical StateImages: more lanes can stay Device-resident,
//                which is what pays when requests are accepted in bursts.
//
// The environment switches still win when they are set (reproducing a recorded arm is a contract of
// its own), but no default depends on them any more.
// How a pass chooses between the two kinds of work (P0-7). The three modes do not share one answer:
// a deployment that refuses tiering sells predictability, and a burst-oriented one can afford to
// reshape the pass. Keeping this next to the residency policy is what stops a future env switch from
// contradicting the controller.
enum class PrefillDecodeOrder : std::uint8_t {
    // One pass runs either decode or prefill; the other kind waits its turn. Today's behaviour.
    SerialDecodeFirst,
    // Decode rows and a prefill chunk share one rectangle, so neither starves the other.
    MixedBatch,
    // Mixed, plus the wider quota a burst-oriented deployment can afford.
    MixedBatchAggressive,
};

[[nodiscard]] inline constexpr const char* prefill_decode_order_name(PrefillDecodeOrder order) noexcept {
    switch (order) {
    case PrefillDecodeOrder::SerialDecodeFirst: return "serial-decode-first";
    case PrefillDecodeOrder::MixedBatch: return "mixed-batch";
    case PrefillDecodeOrder::MixedBatchAggressive: return "mixed-batch-aggressive";
    }
    return "unknown";
}

struct ControllerResidencyPolicy {
    bool          kv_host_tiering        = true;
    // Physical Device StateImages. `all_device_images` means "one per logical slot", which is what a
    // deployment with no Host tiering needs: a lane whose image is not Device-resident is exactly a
    // Host replica, i.e. tiering by another name.
    std::uint32_t device_state_images    = 8;
    bool          all_device_images      = false;
    PrefillDecodeOrder prefill_decode_order = PrefillDecodeOrder::MixedBatch;
    // P0-7: passes per prefill turn while a decode lane is ready. Every pass runs its decode round
    // with its own unit reservation; only every N-th pass also runs a prefill turn. One is the strict
    // alternation that starves a decode lane down to a few tok/s while a long chunk owns the pass;
    // larger values buy decode rate with prefill latency.
    std::uint32_t decode_turns_per_prefill = 1;
};

[[nodiscard]] inline constexpr ControllerResidencyPolicy
controller_residency_policy(ControllerMode mode) noexcept {
    switch (mode) {
    case ControllerMode::Stable:
        return {.kv_host_tiering = true, .device_state_images = 2, .all_device_images = false,
                .prefill_decode_order = PrefillDecodeOrder::SerialDecodeFirst,
                .decode_turns_per_prefill = 1};
    case ControllerMode::Performance:
        return {.kv_host_tiering = true, .device_state_images = 8, .all_device_images = false,
                .prefill_decode_order = PrefillDecodeOrder::MixedBatchAggressive,
                .decode_turns_per_prefill = 8};
    case ControllerMode::Auto: break;
    }
    return {.kv_host_tiering = true, .device_state_images = 8, .all_device_images = false,
            .prefill_decode_order = PrefillDecodeOrder::MixedBatch,
            .decode_turns_per_prefill = 3};
}

// KV-stream host-tier rolling/demand-paging controls follow the same deployment mode.
//   stable       conservative bounded pinned window and host-driven misses only (no batch pager):
//                correctness/predictability over throughput.
//   auto         balanced pinned window; the mapped miss-list batch pager handles rolling misses
//                in moderate (8192-block) transactions.
//   performance large pinned window under the measured ~4GiB physical budget, demand paging on
//                with the largest (16384-block) batch transactions.
// Environment overrides (NINFER_QSA_HOST_TIER_WINDOW / _DEMAND / _BATCH_BLOCKS) remain explicit
// operator channels for experiments.
struct QsaHostTierControllerPolicy {
    std::uint64_t window_cap_blocks                = 131072;
    std::uint64_t large_geometry_window_cap_blocks = 32768;
    bool          demand_paging                    = true;
    std::uint32_t pager_batch_blocks               = 8192;
};

[[nodiscard]] inline constexpr QsaHostTierControllerPolicy
qsa_host_tier_policy(ControllerMode mode) noexcept {
    switch (mode) {
    case ControllerMode::Stable:
        // Stable shares auto's bounded host-tier window/pager so 262k/c=4 long-context requests
        // are servable (with the old 65536/no-demand policy they died in kv stream host upload:
        // "resolver overflow"). Predictability remains in the serial-decode / no-rise rules.
        return {.window_cap_blocks = 131072, .large_geometry_window_cap_blocks = 32768,
                .demand_paging = true, .pager_batch_blocks = 8192};
    case ControllerMode::Performance:
        return {.window_cap_blocks = 131072, .large_geometry_window_cap_blocks = 131072,
                .demand_paging = true, .pager_batch_blocks = 16384};
    case ControllerMode::Auto: break;
    }
    return {.window_cap_blocks = 131072, .large_geometry_window_cap_blocks = 32768,
            .demand_paging = true, .pager_batch_blocks = 8192};
}

// task-18: the one owner of the mode/geometry host-tier window ceiling. The constructor
// (tier_window_blocks in qsa_stream_runtime.cpp) and the runtime resize executor both call this,
// so a runtime shrink/grow can never disagree with the startup policy about which cap applies to
// the current table geometry.
[[nodiscard]] inline constexpr std::uint64_t
qsa_host_tier_window_cap(ControllerMode mode, std::uint64_t n_blocks) noexcept {
    const auto policy = qsa_host_tier_policy(mode);
    return n_blocks <= 262144 ? policy.window_cap_blocks
                              : policy.large_geometry_window_cap_blocks;
}

// P1 two-tier MTP proposal vocabulary is a deployment-mode policy, not an opt-in experiment.
//   stable       full proposal head only: predictable acceptance and no extra weight memory.
//   auto         tier-0 prefix enabled with a 65,536-row starting prefix; a miss holds the full
//                head for 32 rounds to avoid thrashing between the two heads.
//   performance  tier-0 prefix starts at 131,072 rows with a shorter 8-round hold, returning to the
//                prefix sooner after a rare out-of-tier token.
// The starting row count is a tuning baseline, not a hard ceiling. After a licensed token falls
// outside the active prefix, observe_mtp_tier0_tokens() promotes the process-lifetime tuned value
// along the ladder below; the next idle window rebuilds the prefix cache and recaptures the merged
// Round family, so neither the starting rows nor a live mode change requires a process restart.
// Operators can lock rows/hold with NINFER_MTP_TIER0_ROWS/_HOLD.
struct MtpTier0VocabPolicy {
    bool          enabled     = true;
    std::uint32_t rows        = 65536;
    std::uint32_t hold_rounds = 32;
};

// Ladder values are whole 64-row prefixes of the Q5 [*,2560] proposal head. A promotion always
// clears the observed token id while remaining below the model's public vocabulary.
inline constexpr std::uint32_t mtp_tier0_vocab_rows_ladder[] = {
    65536U, 131072U, 196608U, 248256U};

[[nodiscard]] inline constexpr std::uint32_t
mtp_tier0_vocab_next_rows(std::uint32_t current_rows, std::uint32_t maximum_token,
                          std::uint32_t vocab_size) noexcept {
    if (current_rows == 0 || vocab_size == 0 || maximum_token < current_rows) { return 0; }
    for (const std::uint32_t rows : mtp_tier0_vocab_rows_ladder) {
        if (rows > current_rows && rows > maximum_token && rows < vocab_size) { return rows; }
    }
    // Smaller-vocabulary heads (for example a 151,936-token model) may not fit the next rung.
    // Fall back to the smallest 64-row prefix that still clears this observation and stays valid
    // for the public vocabulary; the cache and graph refresh path accept any 64-row prefix.
    const std::uint64_t wanted = (static_cast<std::uint64_t>(maximum_token) + 1ULL + 63ULL) & ~63ULL;
    if (wanted > current_rows && wanted < vocab_size) { return static_cast<std::uint32_t>(wanted); }
    return 0;
}

[[nodiscard]] inline constexpr MtpTier0VocabPolicy
mtp_tier0_vocab_policy(ControllerMode mode) noexcept {
    switch (mode) {
    case ControllerMode::Stable:
        return {.enabled = false, .rows = 65536, .hold_rounds = 32};
    case ControllerMode::Performance:
        return {.enabled = true, .rows = 131072, .hold_rounds = 8};
    case ControllerMode::Auto: break;
    }
    return {.enabled = true, .rows = 65536, .hold_rounds = 32};
}

// task-18 runtime resize targets. The construction baseline is what the policy actually allocated
// (it may be below the cap when the constructor's allocation fallback lowered it). WDDM pressure
// keeps half of that baseline for both the pinned window and the device slot pool; the floor is
// the live table-row count, the demand pager's minimum working set (one 4-token block per row).
// These are fractions of observed capacity and geometry, not new window literals; the caller
// additionally clamps the window to qsa_host_tier_window_cap(mode, n_blocks).
[[nodiscard]] inline constexpr std::uint64_t
qsa_host_tier_pressure_window_target(std::uint64_t baseline_window_blocks,
                                     std::uint64_t table_rows) noexcept {
    const std::uint64_t floor = table_rows > 0 ? table_rows : 1;
    const std::uint64_t target = baseline_window_blocks / 2;
    return target < floor ? (baseline_window_blocks < floor ? baseline_window_blocks : floor)
                          : target;
}

[[nodiscard]] inline constexpr std::int32_t
qsa_stream_pressure_slots_target(std::int32_t baseline_slots,
                                 std::uint64_t table_rows) noexcept {
    if (baseline_slots <= 0) return 0;
    const std::uint64_t floor64 =
        std::min<std::uint64_t>(table_rows > 0 ? table_rows : 1,
                                static_cast<std::uint64_t>(baseline_slots));
    const std::int32_t target = baseline_slots / 2;
    return target < static_cast<std::int32_t>(floor64) ? static_cast<std::int32_t>(floor64)
                                                       : target;
}

// task-83: active QSA stream table rows for the current state residency. The startup table has
// `table_rows = max_concurrency * loop_capacity` rows; loop pass p starts at p * max_concurrency
// (the kernels derive pass p's KV row as lane + p * max_concurrency). When the elastic StateImage
// store currently holds only `active_state_base_slots` base lanes, only lanes [0, active) in each
// pass can be addressed. Using the full startup row count for the host-tier direct-branch budget
// made a state1 C8 scene look like a 16-row table (window / 16 blocks) instead of the C1-equivalent
// 2-row table. 0 = no elastic state information -> keep the full table (stock behaviour).
struct QsaActiveTableRows {
    std::uint32_t lane_slots = 0;
    std::uint32_t passes = 1;
    std::uint32_t max_concurrency = 0; // row stride between loop passes
    std::uint32_t rows = 0;            // lane_slots * passes
};

[[nodiscard]] inline constexpr QsaActiveTableRows
qsa_active_table_rows(std::uint64_t table_rows, std::uint32_t loop_capacity,
                      std::uint32_t active_state_base_slots) noexcept {
    if (table_rows == 0 || loop_capacity == 0) return {};
    const std::uint64_t stride64 = table_rows / loop_capacity;
    if (stride64 == 0 || stride64 > 0xffffffffULL) return {};
    const auto stride = static_cast<std::uint32_t>(stride64);
    const auto lanes =
        active_state_base_slots == 0 || active_state_base_slots > stride
            ? stride
            : active_state_base_slots;
    return {.lane_slots = lanes, .passes = loop_capacity, .max_concurrency = stride,
            .rows = lanes * loop_capacity};
}

// task-83: state-residency-driven QSA capacity targets for the small-residency band (1..2 base
// state lanes). That is the C1/C2-equivalent profile: a loop table of <= 4 effective rows, the
// engine's auto stream-slot default min(n_blocks, 32768), and the normal-geometry host-tier
// window cap (131072) for the effective geometry. State counts >= 3 return slots == 0: the caller
// keeps (or restores) the construction profile. Stable is handled by the caller (no live change).
// These are policy targets only; EngineCore applies them through the idle QSA resize executor.
struct QsaStateProfileTarget {
    std::int32_t slots = 0;
    std::uint64_t window_blocks = 0;
};

// task-92: a real change of the streamed-QSA slots or host-tier window invalidates the retained
// checkpoint/prefix geometry epoch (EngineCore releases retained contexts before the resize).
// Identical target geometry (e.g. a recapture-only call) does not.
[[nodiscard]] inline constexpr bool
qsa_geometry_changed(std::int32_t current_slots, std::uint64_t current_window_min,
                     std::uint64_t current_window_max, std::int32_t target_slots,
                     std::uint64_t target_window_blocks,
                     std::uint64_t current_index_rows = 0,
                     std::uint64_t target_index_rows = 0) noexcept {
    return current_slots != target_slots || current_window_min != target_window_blocks ||
           current_window_max != target_window_blocks || current_index_rows != target_index_rows;
}

[[nodiscard]] inline constexpr QsaStateProfileTarget
qsa_state_profile_target(ControllerMode mode, std::uint32_t state_base_slots,
                         std::uint32_t loop_capacity, std::uint64_t blocks_per_row,
                         std::uint64_t n_blocks) noexcept {
    if (state_base_slots == 0 || state_base_slots > 2U || loop_capacity == 0 ||
        blocks_per_row == 0 || n_blocks == 0) {
        return {};
    }
    const std::uint64_t effective_rows =
        static_cast<std::uint64_t>(state_base_slots) * loop_capacity;
    const std::uint64_t effective_blocks =
        std::min<std::uint64_t>(n_blocks, effective_rows * blocks_per_row);
    const std::uint64_t window_cap = qsa_host_tier_window_cap(mode, effective_blocks);
    const std::uint64_t window = std::min<std::uint64_t>(effective_blocks, window_cap);
    // QsaStreamRuntime's construction default when no recipe/env pins a stream-slot count.
    constexpr std::uint64_t kAutoStreamSlots = 32768;
    const auto slots =
        static_cast<std::int32_t>(std::min<std::uint64_t>(effective_blocks, kAutoStreamSlots));
    return {.slots = slots, .window_blocks = window};
}

// task-87: state-profile QSA enablement. The environment is a tri-state operator channel:
//   unset / "auto"  -> Auto/Performance on, Stable conservative (off)
//   "0"             -> explicit opt-out for every mode
//   any other value -> forced on for A/B (including Stable; the explicit operator experiment)
// -1 = unset/default, 0 = off, 1 = forced.
[[nodiscard]] inline int qsa_state_profile_env_override() noexcept {
    const char* value = std::getenv("NINFER_STATE_PROFILE_QSA");
    if (value == nullptr || *value == '\0') return -1;
    if (value[0] == '0' && value[1] == '\0') return 0;
    if (value[0] == 'a' && value[1] == 'u' && value[2] == 't' && value[3] == 'o' &&
        value[4] == '\0') {
        return -1;
    }
    return 1;
}

// task-96: steady-free floor for EC headroom growth while the QSA small-state profile is active.
// Default 1400 MiB (LOW + 550) prevents discretionary EC growth from eating the WDDM margin during
// the large QSA profile; explicit "0" opts out (mode band only). It never shrinks EC and is
// cleared at state>=3 restore / Stable / profile off. Invalid/negative values use the default.
[[nodiscard]] inline double qsa_state_profile_headroom_floor_mib() noexcept {
    const char* value = std::getenv("NINFER_STATE_PROFILE_QSA_HEADROOM_FLOOR_MIB");
    if (value == nullptr || *value == '\0') return 1400.0;
    char* end = nullptr;
    const double parsed = std::strtod(value, &end);
    if (end == value || *end != '\0' || !(parsed >= 0.0)) return 1400.0;
    return parsed;
}

[[nodiscard]] inline constexpr bool
qsa_state_profile_mode_enabled(ControllerMode mode, int env_override) noexcept {
    if (env_override == 0) return false;
    if (env_override > 0) return true;
    return mode == ControllerMode::Auto || mode == ControllerMode::Performance;
}

// task-87: lanes 1..2 share one C1/C2-equivalent target, lanes 3.. share the construction
// target. A resize applied at state_lanes=2 already covers state_lanes=1 (same band, same target).
enum class QsaStateProfileBand : std::uint8_t { Unknown = 0, Small = 1, Construction = 2 };

[[nodiscard]] inline constexpr QsaStateProfileBand
qsa_state_profile_band(std::uint32_t state_base_slots) noexcept {
    if (state_base_slots == 0) return QsaStateProfileBand::Unknown;
    return state_base_slots <= 2 ? QsaStateProfileBand::Small
                                 : QsaStateProfileBand::Construction;
}

[[nodiscard]] inline constexpr const char* qsa_state_profile_band_name(
    QsaStateProfileBand band) noexcept {
    switch (band) {
    case QsaStateProfileBand::Small: return "small(1..2)";
    case QsaStateProfileBand::Construction: return "construction(3..)";
    default: break;
    }
    return "unknown";
}

[[nodiscard]] inline constexpr bool qsa_state_profile_same_band(std::uint32_t a,
                                                                std::uint32_t b) noexcept {
    return qsa_state_profile_band(a) != QsaStateProfileBand::Unknown &&
           qsa_state_profile_band(a) == qsa_state_profile_band(b);
}

// task-87: target resolution with the construction fallback made explicit: lanes 1..2 use the
// small-state ladder; lanes 3+ (or missing ladder) restore the construction profile.
[[nodiscard]] inline constexpr QsaStateProfileTarget
qsa_state_profile_target_for(ControllerMode mode, std::uint32_t state_base_slots,
                             std::uint32_t loop_capacity, std::uint64_t blocks_per_row,
                             std::uint64_t n_blocks, std::int32_t construction_slots,
                             std::uint64_t construction_window_blocks) noexcept {
    // task-87: lanes 1 and 2 are one state-profile band with ONE target, so an idle apply parked
    // at state_lanes=2 also covers a following state_lanes=1 (and a loop-off state1 gets the same
    // C2-equivalent geometry instead of a smaller 65536 window that would bounce on 1<->2).
    const std::uint32_t band_slots =
        (state_base_slots >= 1U && state_base_slots <= 2U) ? 2U : state_base_slots;
    const auto ladder = qsa_state_profile_target(mode, band_slots, loop_capacity,
                                                 blocks_per_row, n_blocks);
    if (ladder.slots > 0 && ladder.window_blocks > 0) return ladder;
    return {.slots = construction_slots, .window_blocks = construction_window_blocks};
}

// task-102/R1: the construction-band window is a pure function of the live policy mode and the
// block-table width, clamped to the table. A state=1 launch that grew to 8 lanes must restore the
// same window as an 8-lane startup in the same mode (Auto/Stable large geometry = 32768,
// Performance large geometry = 131072), not the startup-mode record.
[[nodiscard]] inline constexpr std::uint64_t
qsa_state_profile_restore_window_blocks(ControllerMode mode, std::uint64_t n_blocks) noexcept {
    return std::min<std::uint64_t>(n_blocks, qsa_host_tier_window_cap(mode, n_blocks));
}

// task-102/R1: scene-level target resolution for the state-profile executor. Lanes 1..2 keep the
// small-state ladder (32768/131072). Lanes >=3 restore the canonical construction slots owned by
// the applied recipe/scene (not the startup-override-affected actual capacity) and the current
// mode's window cap. canonical_slots <= 0 falls back to no target (caller supplies the actual
// construction capacity via the older helper).
[[nodiscard]] inline constexpr QsaStateProfileTarget qsa_state_profile_target_for_scene(
    ControllerMode mode, std::uint32_t state_base_slots, std::uint32_t loop_capacity,
    std::uint64_t blocks_per_row, std::uint64_t n_blocks,
    std::int32_t canonical_construction_slots) noexcept {
    const std::uint32_t band_slots =
        (state_base_slots >= 1U && state_base_slots <= 2U) ? 2U : state_base_slots;
    const auto ladder = qsa_state_profile_target(mode, band_slots, loop_capacity,
                                                 blocks_per_row, n_blocks);
    if (ladder.slots > 0 && ladder.window_blocks > 0) return ladder;
    if (canonical_construction_slots <= 0) return {};
    return {.slots = canonical_construction_slots,
            .window_blocks = qsa_state_profile_restore_window_blocks(mode, n_blocks)};
}

// task-87: bounded retry backoff after a refused/failed state-profile QSA resize:
// 5s, 10s, 20s, 40s, 60s, 60s, ... (argument = consecutive failure count, >= 1).
[[nodiscard]] inline constexpr std::uint64_t
qsa_state_profile_retry_delay_ms(std::uint32_t consecutive_failures) noexcept {
    const std::uint32_t exponent =
        consecutive_failures <= 1U
            ? 0U
            : (consecutive_failures - 1U < 5U ? consecutive_failures - 1U : 5U);
    const std::uint64_t delay = 5000ULL << exponent;
    return delay > 60000ULL ? 60000ULL : delay;
}

// task-87: pure gate for a live state-profile QSA resize. EngineCore fills the snapshot from the
// worker state and this returns the stable defer reason (or None). Priority is the safety order:
// ownership (WDDM/recovery, a parked pressure resize) first, then timing (settle/retry/cooldown,
// growth only), then capture/idle, then the device/host headroom prechecks.
enum class QsaStateProfileDefer : std::uint8_t {
    None = 0,
    Disabled,
    NotEligible,
    AlreadyAtTarget,
    WddmActive,
    WddmRecovery,
    PendingResize,
    Settling,
    RetryBackoff,
    Cooldown,
    Capturing,
    NonIdle,
    DeviceHeadroom,
    HostHeadroom,
};

[[nodiscard]] inline constexpr const char* qsa_state_profile_defer_name(
    QsaStateProfileDefer reason) noexcept {
    switch (reason) {
    case QsaStateProfileDefer::None: return "none";
    case QsaStateProfileDefer::Disabled: return "disabled";
    case QsaStateProfileDefer::NotEligible: return "not-eligible";
    case QsaStateProfileDefer::AlreadyAtTarget: return "already-at-target";
    case QsaStateProfileDefer::WddmActive: return "wddm-active";
    case QsaStateProfileDefer::WddmRecovery: return "wddm-recovery";
    case QsaStateProfileDefer::PendingResize: return "pending-resize";
    case QsaStateProfileDefer::Settling: return "settling";
    case QsaStateProfileDefer::RetryBackoff: return "retry-backoff";
    case QsaStateProfileDefer::Cooldown: return "cooldown";
    case QsaStateProfileDefer::Capturing: return "capturing";
    case QsaStateProfileDefer::NonIdle: return "non-idle";
    case QsaStateProfileDefer::DeviceHeadroom: return "device-headroom";
    case QsaStateProfileDefer::HostHeadroom: return "host-headroom";
    }
    return "unknown";
}

struct QsaStateProfileGate {
    bool enabled = false;
    bool eligible = false;
    bool already_at_target = false;
    bool wddm_active = false;
    bool wddm_recovery = false;
    bool pending_resize = false;
    bool settling = false;      // small-band residency not yet stable for the settle window
    bool retry_ok = true;
    bool growth = false;        // enlarges device slots or pinned window
    bool cooldown_ok = true;    // growth-only cooldown after a previous growth / WDDM bounce
    bool capturing = false;
    bool idle = true;
    bool device_headroom_ok = true;
    bool host_headroom_ok = true;
};

[[nodiscard]] inline constexpr QsaStateProfileDefer
qsa_state_profile_gate(const QsaStateProfileGate& gate) noexcept {
    if (!gate.enabled) return QsaStateProfileDefer::Disabled;
    if (!gate.eligible) return QsaStateProfileDefer::NotEligible;
    if (gate.already_at_target) return QsaStateProfileDefer::AlreadyAtTarget;
    if (gate.wddm_active) return QsaStateProfileDefer::WddmActive;
    if (gate.wddm_recovery) return QsaStateProfileDefer::WddmRecovery;
    if (gate.pending_resize) return QsaStateProfileDefer::PendingResize;
    if (gate.settling) return QsaStateProfileDefer::Settling;
    if (!gate.retry_ok) return QsaStateProfileDefer::RetryBackoff;
    if (gate.growth && !gate.cooldown_ok) return QsaStateProfileDefer::Cooldown;
    if (gate.capturing) return QsaStateProfileDefer::Capturing;
    if (!gate.idle) return QsaStateProfileDefer::NonIdle;
    if (!gate.device_headroom_ok) return QsaStateProfileDefer::DeviceHeadroom;
    if (!gate.host_headroom_ok) return QsaStateProfileDefer::HostHeadroom;
    return QsaStateProfileDefer::None;
}

// Streamed-QSA storage is a deployment-scene decision, not an operator-only env switch.
//   stable       only at the 262k default ceiling and above; when the Device can no longer hold
//                the context, the predictable host-backed streamed layout is the fallback.
//   auto         from 128k upward: the balanced large-context default.
//   performance  from 64k upward: take the streamed/host-tier path sooner for large prefill.
// Below these ceilings the legacy paged QSA layout stays the default (small contexts do not need
// the streamed runtime's host allocations). NINFER_QSA_STREAMED remains an explicit operator
// override: unset = controller default, "0" = force off, any other non-empty value = force on.
[[nodiscard]] inline int qsa_streamed_env_override() noexcept {
    const char* value = std::getenv("NINFER_QSA_STREAMED");
    if (value == nullptr || *value == '\0') return -1;
    return (value[0] == '0' && value[1] == '\0') ? 0 : 1;
}

[[nodiscard]] inline constexpr bool
qsa_streamed_default(ControllerMode mode, std::uint32_t max_context) noexcept {
    switch (mode) {
    case ControllerMode::Stable: return max_context >= 262144U;
    case ControllerMode::Performance: return max_context >= 65536U;
    case ControllerMode::Auto: break;
    }
    return max_context >= 131072U;
}

[[nodiscard]] inline bool
qsa_streamed_enabled(ControllerMode mode, std::uint32_t max_context) noexcept {
    const int override_value = qsa_streamed_env_override();
    if (override_value >= 0) return override_value != 0;
    return qsa_streamed_default(mode, max_context);
}

// LOOP startup depth request. loop_runtime_from_env() keeps the adapter loaded in the stock T=1
// bypass when NINFER_LOOP_BYPASS is non-empty and does not start with '0'; otherwise the startup
// depth is NINFER_LOOP_DEFAULT_PASSES, defaulting to NINFER_LOOP_PASSES (2..8, default 2). The
// auto-discovery path writes BYPASS=1 and DEFAULT_PASSES=1 before this is consulted, so an
// auto-loaded adapter resolves to T=1 unless the operator explicitly requests T>=2. The mapped
// host QSA index default and the full-KV graph plan it pays for are keyed on this request, not on
// loop_adapter().loaded(): the loaded capacity alone does not mean a looped schedule runs.
[[nodiscard]] inline bool loop_startup_looped_requested() noexcept {
    const char* const bypass = std::getenv("NINFER_LOOP_BYPASS");
    if (bypass != nullptr && *bypass != '\0' && *bypass != '0') { return false; }
    long capacity = 2;
    if (const char* const passes_env = std::getenv("NINFER_LOOP_PASSES");
        passes_env != nullptr && *passes_env != '\0') {
        char* end = nullptr;
        const long parsed = std::strtol(passes_env, &end, 10);
        if (end != passes_env && *end == '\0') { capacity = parsed; }
    }
    if (capacity < 2) { return false; }
    const char* const default_env = std::getenv("NINFER_LOOP_DEFAULT_PASSES");
    if (default_env == nullptr || *default_env == '\0') { return true; }
    char* end = nullptr;
    const long parsed = std::strtol(default_env, &end, 10);
    if (end == default_env || *end != '\0') { return false; }
    return parsed >= 2;
}

} // namespace ninfer
