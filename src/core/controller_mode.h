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

#include <atomic>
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
//   stable       conservative bounded pinned window, synchronous host-driven misses (no pager)
//                and slower idle polling: correctness/predictability over throughput.
//   auto         balanced pinned window; demand paging on for rolling misses; medium idle backoff.
//   performance large pinned window under the measured ~4GiB physical budget, demand paging on,
//                and tight pager idle backoff so mailbox latency stays low.
// Environment overrides (NINFER_QSA_HOST_TIER_WINDOW / _DEMAND / _PAGER_IDLE_US) remain explicit
// operator channels for experiments.
struct QsaHostTierControllerPolicy {
    std::uint64_t window_cap_blocks                = 131072;
    std::uint64_t large_geometry_window_cap_blocks = 32768;
    bool          demand_paging                    = true;
    std::uint32_t pager_idle_sleep_us              = 50;
    std::uint32_t pager_prefetch_blocks            = 2;
};

[[nodiscard]] inline constexpr QsaHostTierControllerPolicy
qsa_host_tier_policy(ControllerMode mode) noexcept {
    switch (mode) {
    case ControllerMode::Stable:
        return {.window_cap_blocks = 65536, .large_geometry_window_cap_blocks = 65536,
                .demand_paging = false, .pager_idle_sleep_us = 250,
                .pager_prefetch_blocks = 1};
    case ControllerMode::Performance:
        return {.window_cap_blocks = 131072, .large_geometry_window_cap_blocks = 131072,
                .demand_paging = true, .pager_idle_sleep_us = 10,
                .pager_prefetch_blocks = 2};
    case ControllerMode::Auto: break;
    }
    return {.window_cap_blocks = 131072, .large_geometry_window_cap_blocks = 32768,
            .demand_paging = true, .pager_idle_sleep_us = 50,
            .pager_prefetch_blocks = 2};
}

} // namespace ninfer
