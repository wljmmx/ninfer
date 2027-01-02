#pragma once

// V10-75: how big the pinned, mapped host-tier block asks the allocator for.
//
// `allocate_host_arena` (runtime/engine/model_instance.cpp) answers three different questions with
// one number today, and two of them are not the same question:
//
//   unknown   the box cannot be measured at all (no Windows commit accounting, or the call failed).
//             The ask then stands as named: an unreadable budget must not be read as zero, or a
//             platform without the query would silently run a smaller tier than it asked for.
//   measured  the page file has bytes left. Clamp to them - a mapped block the commit budget
//             cannot back is the failure this clamp exists to prevent.
//   measured  the page file has NOTHING left (headroom 0). This is not "do not clamp", it is the
//             one answer that says the block cannot exist: a refused mapped allocation is terminal
//             in this process (the measurement behind that note lives next to allocate_host_arena),
//             so asking for the full candidate here buys nothing and costs the process's commit.
//
// The third case used to fall into the first: the guard was `headroom != 0`, so a measured zero
// took the "do not clamp" arm and asked for everything - and the refusal line the same function
// carries for "no commit headroom left" could never print. Observed on this box (35B-e2, RTX 4090)
// with the V10-73 arena leak holding commit:
// `[host] arena allocated 8846 MiB (asked 8846, commit headroom 0)` - 8.6 GiB granted against a
// budget that read zero, because Windows happened to grow the page file underneath it. The same ask
// against a page file that does not grow is the terminal refusal.
//
// `exact` is the explicit-override form (NINFER_EXPERT_HOST_ARENA_MB): a size the caller named is
// asked for as named, with no clamp at all, so an impossible experiment cannot silently run at a
// smaller arena and then be compared against a real one. A refusal there is the caller's error.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <optional>
#include <span>

namespace ninfer::runtime {

// Bytes to ask for, given the candidate, the commit budget (nullopt = unknown) and whether the
// caller named the size. Never returns more than `asked` and never invents a budget.
inline std::uint64_t host_arena_ask(std::uint64_t                        asked,
                                    const std::optional<std::uint64_t>& budget, bool exact) {
    if (exact || !budget.has_value()) { return asked; }
    return std::min(asked, *budget);
}

// ---------------------------------------------------------------------------------------------------
// The host expert tier's two allocation modes, and the rule that picks one.
//
// port (sm_89), 2026-11-29: this is a decision, not a preference. The pinned arena and the pageable
// arena answer two different questions, and which question this box is asking is arithmetic:
//
//   pinned    a locked, Device-mapped block: the tier is a WARM CACHE of what fits, and everything
//             else streams in from the artifact on every miss. Correct only when the payload does
//             not fit in RAM, because then some tier must lose and a locked one loses predictably.
//   pageable  ordinary committed RAM: the tier is RESIDENCY of the whole complement. No Device
//             alias, so every Device route is an upload through the pinned staging ring - which is
//             the cost this mode accepts in exchange for never missing.
//
// The reference point is the same machine running Strata on the same artifact: 39.97 GiB of expert
// weights held as pageable RAM plus a 14.70 GiB VRAM cache gives a 92.7-95.0% decode hit rate and
// 86.2-95.5 tok/s without any drafter (ledger 95). A tier that cannot hold the payload cannot reach
// that: it can only shrink the miss, and a miss is PCIe bytes.
//
// The rule below is the arithmetic that decides it. Its two numbers are measured, not chosen: the
// reserve is the same max(8 GiB, free/8) `host_expert_arena_bytes` already applies before it hands a
// pinned block to the allocator, and the payload is the slot-padded complement the tier would have to
// hold. `NINFER_EXPERT_HOST_MODE` names the mode outright, which is what makes a recorded arm
// reproducible; `auto` (the default) runs this rule.
enum class HostTierMode { pinned, pageable };

struct HostTierFacts {
    std::uint64_t payload_bytes      = 0; // slot-padded experts the tier would keep
    std::uint64_t free_bytes         = 0; // free host RAM now; 0 = could not be measured
    std::uint64_t device_pool_bytes  = 0; // the VRAM expert pool (reported beside the decision)
    // Ledger 117: the bytes ONE layer's experts cost at their slot strides (the payload divided by
    // the number of layers), so a pageable grant can be reasoned about in "layers held" instead of
    // "bytes free". A host tier larger than the working set it can reuse is not free: the seats past
    // the working set are pages nothing has touched, and every fill pays a first-touch fault on each
    // of them. Measured on this box: 31.3 GiB of tier against a 0.67 GiB layer ran the read leg at
    // 4.4 GB/s and cost 113 ms/layer; 6 GiB of tier ran it at ~10 GB/s and cost 90 ms/layer.
    std::uint64_t layer_bytes        = 0; // payload_bytes / layers; 0 = not known
};

// Ledger 117: how much pageable RAM the tier should ask for. The tier is the RAM leg of
// SSD -> RAM -> VRAM for the layer being computed (and the step being read ahead of it), so its
// useful size is a small multiple of one layer. The three numbers below are: three layers of
// working set (the current step, the one being read ahead, the one the Device is still draining), an
// eighth of free RAM (the same share the reserve keeps out, so the two cannot disagree), and 2 GiB as
// the floor below which a window fill of a 512-expert layer would not fit.
inline std::uint64_t host_tier_pageable_want(const HostTierFacts& facts) {
    constexpr std::uint64_t kFloor  = 2ull << 30;
    constexpr std::uint64_t kLayers = 3;
    if (facts.free_bytes == 0) { return facts.payload_bytes; }
    std::uint64_t want = std::max(facts.free_bytes / 8, kFloor);
    if (facts.layer_bytes != 0) { want = std::max(want, kLayers * facts.layer_bytes); }
    return std::min(facts.payload_bytes, want);
}

struct HostTierChoice {
    HostTierMode mode     = HostTierMode::pinned;
    const char*  reason   = "";
    // The bytes the chosen mode should try to hold. For `pageable` this is the whole payload (the
    // block is reserved and committed per slot, so an over-large reservation costs address space and
    // nothing else); for `pinned` it is the payload clipped to what the RAM share allows, which is
    // what `host_expert_arena_bytes` has always done.
    std::uint64_t want_bytes = 0;
};

// The reserve kept out of RAM before either mode takes its share: max(8 GiB, free/8). One function so
// the pinned ask and the pageable admission cannot disagree about how much of the box is spoken for.
inline std::uint64_t host_tier_reserve_bytes(std::uint64_t free_bytes) {
    constexpr std::uint64_t kFloor = 8ull << 30;
    return std::max(kFloor, free_bytes / 8);
}

// `override_name` is the value of NINFER_EXPERT_HOST_MODE: "pinned", "pageable", anything else (or
// null) means auto. Case-insensitive on the two names, because an environment variable is typed by
// hand far more often than it is generated.
inline HostTierChoice choose_host_tier_mode(const HostTierFacts& facts, const char* override_name) {
    HostTierChoice choice;
    // Ledger 117: the pageable ask is the payload clipped to the working set a layer can reuse (see
    // host_tier_pageable_want); an explicit NINFER_EXPERT_HOST_ARENA_MB still overrides it in the
    // caller. Filling 31.3 GiB of a 63.7 GiB box with seats that are each touched once is what made
    // the RAM leg 2.5x slower than the NVMe it reads from.
    choice.want_bytes = host_tier_pageable_want(facts);
    const auto same = [](const char* a, const char* b) {
        if (a == nullptr || b == nullptr) { return false; }
        for (; *a != '\0' && *b != '\0'; ++a, ++b) {
            char ca = *a, cb = *b;
            if (ca >= 'A' && ca <= 'Z') { ca = static_cast<char>(ca - 'A' + 'a'); }
            if (cb >= 'A' && cb <= 'Z') { cb = static_cast<char>(cb - 'A' + 'a'); }
            if (ca != cb) { return false; }
        }
        return *a == '\0' && *b == '\0';
    };
    if (same(override_name, "pinned")) {
        choice.mode   = HostTierMode::pinned;
        choice.reason = "NINFER_EXPERT_HOST_MODE=pinned";
        return choice;
    }
    if (same(override_name, "pageable")) {
        // Named outright: the mode is the caller's, the size is still the working-set rule above
        // (ledger 117) because a bigger block is measurably slower, not merely larger.
        choice.mode   = HostTierMode::pageable;
        choice.reason = "NINFER_EXPERT_HOST_MODE=pageable";
        return choice;
    }
    if (facts.free_bytes == 0) {
        // An unmeasurable box is not an empty one. Pinned is the mode whose size is discovered at
        // allocation time against the commit budget, so it is the one that can still start.
        choice.mode   = HostTierMode::pinned;
        choice.reason = "RAM could not be measured: pinned cache (size discovered at allocation)";
        return choice;
    }
    const std::uint64_t reserve = host_tier_reserve_bytes(facts.free_bytes);
    const std::uint64_t usable  = facts.free_bytes > reserve ? facts.free_bytes - reserve : 0;
    // MEASURED (ledger 96, this box: RTX 4090 / 63.7 GiB / IQ3_XXS, three arms, same golden 24
    // tokens all MATCH):
    //
    //   host tier            prefill        decode
    //   pinned   9000 slots  13.1 / 13.2    18.0 / 18.2
    //   pageable 9000 slots   6.0 /  6.0    18.6 / 18.8
    //   pageable 22571 slots  6.0 /  6.0    18.2 / 18.7   (the whole complement resident)
    //
    // Two conclusions, and they point the same way:
    //   1. the Device alias a mapped block carries is load-bearing for PREFILL - without it every
    //      host-share route becomes an upload, and prefill halves (13.2 -> 6.0);
    //   2. holding the entire complement in pageable RAM moves decode by nothing (18.6 at 9000
    //      slots, 18.2-18.7 at 22571), so the decode cost was never host-tier misses. Residency is
    //      not the lever for decode on this artifact; the Device pool's own uploads are.
    //
    // So `auto` is pinned, and it is an arithmetic decision rather than a preference: the mode that
    // is worth 2x on prefill wins over one that is worth 3% on decode. Pageable stays a first-class
    // mode for two reasons that this rule cannot overrule: an arm that wants to measure it, and a
    // machine whose mapped allocation is refused - where a pageable block is the difference between
    // running at 6.0 prefill and not running at all.
    choice.mode   = HostTierMode::pinned;
    choice.reason = facts.payload_bytes <= usable
                        ? "auto: payload fits, but the mapped alias is worth 2x prefill (ledger 96)"
                        : "auto: payload exceeds RAM; the mapped alias is still worth 2x prefill (ledger 96)";
    choice.want_bytes = usable;
    return choice;
}

// ---------------------------------------------------------------------------------------------------
// The startup memory guard, 2026-12-08.
//
// THE WEDGE THIS EXISTS FOR. Twice the box has parked on `LoadModel` while it asked for a 29-30 GiB
// pinned host tier: free memory was already low, the mapped registration exhausted the WDDM budget,
// and every thread of the process (and, once the desktop's own budget was gone, the desktop) stopped
// making progress in a kernel wait. There is no reboot-free recovery; the box had to be hard-cycled.
// The ask does not have to deadlock to be fatal - at this size it stalls long enough under commit
// pressure that nothing can tell it apart from one. The lesson is that the pin must not be TRIED
// against a machine that cannot back it: a clean refusal is the only acceptable failure mode.
//
// The rule below is deliberately arithmetic, and errs in the two directions that cannot hurt:
//   - it never grows an ask - the guarded value is the minimum of the ask and the allowance;
//   - it refuses only when the CURRENT snapshot proves the pin cannot be backed. A platform that
//     cannot report its memory keeps the whole ask, because unreadable is not empty (the same rule
//     the commit clamp above already follows).
//
// The reserves are not tuning knobs: 12 GiB of physical RAM is what the OS, the page cache the
// artifact fill reads through, and the rest of the process need to stay responsive; 4 GiB of commit
// headroom is what the staging ring, the per-layer KV pages and the loader still allocate after the
// tier's pages are committed and locked.
struct HostMemoryFacts {
    std::uint64_t                phys_avail_bytes = 0;    // ullAvailPhys; 0 = not measured
    std::optional<std::uint64_t> commit_headroom_bytes;   // nullopt = no commit accounting
};

inline constexpr std::uint64_t kHostGuardPhysicalReserve = 12ull << 30;
inline constexpr std::uint64_t kHostGuardCommitReserve   = 4ull << 30;

// The largest pinned block the snapshot supports. UINT64_MAX means "not measurable, do not clamp"
// (see host_pin_measurable); a measured zero means nothing may be pinned at all right now.
inline std::uint64_t host_pin_allowance(const HostMemoryFacts& facts) {
    std::uint64_t allowance = std::numeric_limits<std::uint64_t>::max();
    if (facts.phys_avail_bytes != 0) {
        allowance = facts.phys_avail_bytes > kHostGuardPhysicalReserve
                        ? facts.phys_avail_bytes - kHostGuardPhysicalReserve
                        : 0;
    }
    if (facts.commit_headroom_bytes.has_value()) {
        const std::uint64_t commit = facts.commit_headroom_bytes.value();
        const std::uint64_t backed =
            commit > kHostGuardCommitReserve ? commit - kHostGuardCommitReserve : 0;
        allowance = std::min(allowance, backed);
    }
    return allowance;
}

inline bool host_pin_measurable(const HostMemoryFacts& facts) {
    return facts.phys_avail_bytes != 0 || facts.commit_headroom_bytes.has_value();
}

// The guarded size: the ask clipped to what the snapshot supports, never invented beyond it.
inline std::uint64_t host_pin_guarded(std::uint64_t bytes, const HostMemoryFacts& facts) {
    return host_pin_measurable(facts) ? std::min(bytes, host_pin_allowance(facts)) : bytes;
}

// The caller's admission question. A REFUSAL is the case the guard exists for: the snapshot cannot
// back the pin, so the caller must not attempt it (for a mapped static-seat tier there is no safe
// smaller form - the seat plan owns those bytes). When the facts cannot be measured the answer is
// true: keep the ask, and never turn an unreadable snapshot into a refusal.
inline bool host_pin_admitted(std::uint64_t bytes, const HostMemoryFacts& facts) {
    return !host_pin_measurable(facts) || bytes <= host_pin_allowance(facts);
}

// Round 20: the mapped-alias lock budget is derived from the model, not a fixed 29 GiB Windows
// default. The registered-mapped host tier asks for the model's own host complement
// (`routed_ask`); a fixed 29 GiB cut complements larger than that (MTP bf16 31017 MiB, C8 fp8
// 30895 MiB) below the full complement, which disabled the static seat plan and left them on
// the window cache, while a smaller model never needed 29 GiB. The startup guard stays the hard
// ceiling: a measured allowance smaller than the model ask clips the budget to the allowance
// (the whole-block admission still checks the pin against the guard), and an unmeasurable
// snapshot keeps the model ask, matching host_pin_guarded.
inline std::uint64_t host_pin_budget_derived(std::uint64_t model_ask_bytes, bool measurable,
                                             std::uint64_t guard_allowance_bytes) {
    return measurable ? std::min(model_ask_bytes, guard_allowance_bytes) : model_ask_bytes;
}

// ---------------------------------------------------------------------------------------------------
// WDDM shared-segment pin cap (port of Strata 67c2a95ce "cap only CUDA-pinned complement prefix
// under WDDM", with the Windows auto pin ceiling and 2 GiB refusal backoff from e24c03943).
//
// On Windows, CUDA-pinned host pages (cudaHostAlloc or cudaHostRegister) are charged to the GPU's
// non-local WDDM segment as well as to the process's commit. That segment is about half of the
// box's RAM and does not show up in GlobalMemoryStatusEx, so the guard above (free RAM + commit
// headroom) cannot see it. Strata's v0.2.47 fix is that this limit caps ONLY the CUDA-pinned
// prefix of the host complement: the rest of the block stays ordinary host RAM (pageable,
// committed per slot), so the expert budget is not cut and a 32 GB class box does not fail the
// whole tier over a pin it cannot hold.
//
//   * `wddm_auto_pin_cap` is the largest automatic pinned prefix: the WDDM segment left after
//     `reserve` is kept for the engine's later mapped buffers. A segment the host cannot report
//     falls back to Strata's 29 GiB default pin budget on PCs under 96 GB of RAM. UINT64_MAX =
//     uncapped. Zero = lock nothing (the whole arena stays pageable host RAM).
//   * `kWddmPinRefusalReleaseBytes` is Strata's Q4-06 driver-refusal backoff: when the driver
//     refuses the next slice, the trailing ~2 GiB of already-registered slices are released so
//     the streams and buffers that come later still have headroom.
struct WddmSharedSegmentFacts {
    bool          measured     = false; // false = the host cannot report a DXGI budget: do not clamp
    std::uint64_t budget_bytes = 0;
    std::uint64_t usage_bytes  = 0;
};

inline constexpr std::uint64_t kWddmSharedReserveDefaultBytes = 1536ull << 20;
inline constexpr std::uint64_t kWddmAutoPinCapBytes            = 29ull << 30;
inline constexpr std::uint64_t kWddmAutoPinThresholdBytes      = 90ull << 30;
inline constexpr std::uint64_t kWddmPinRefusalReleaseBytes     = 2ull << 30;

inline std::uint64_t wddm_auto_pin_cap(const WddmSharedSegmentFacts& facts,
                                       std::uint64_t reserve_bytes,
                                       std::uint64_t total_phys_bytes) {
    std::uint64_t cap = std::numeric_limits<std::uint64_t>::max();
    if (facts.measured) {
        // Only the segment's own room caps a measured host: an ask that fits inside the WDDM
        // shared budget and the RAM/commit guard keeps the existing whole-pin behaviour.
        const std::uint64_t left =
            facts.budget_bytes > facts.usage_bytes ? facts.budget_bytes - facts.usage_bytes : 0;
        cap = left > reserve_bytes ? left - reserve_bytes : 0;
    } else if (total_phys_bytes > 0 && total_phys_bytes < kWddmAutoPinThresholdBytes) {
        // Strata resolve_by_need_cap / sliced_pin_limit fallback: with no readable WDDM segment
        // on a PC below 96 GB of RAM, the automatic pin prefix is the 29 GiB Windows default.
        cap = kWddmAutoPinCapBytes;
    }
    return cap;
}

// The automatic CUDA-pinned prefix for a host arena of `arena_bytes`: the minimum of the arena,
// the RAM/commit guard (`host_pin_allowance`) and the WDDM allowance above. Never grows the ask.
inline std::uint64_t host_pin_prefix_target(std::uint64_t arena_bytes,
                                            std::uint64_t host_pin_limit,
                                            std::uint64_t wddm_allowance) {
    return std::min(arena_bytes, std::min(host_pin_limit, wddm_allowance));
}

// The pin decision for one non-pageable host arena (the pure part of attach_expert_cache()):
// returns the CUDA-pinned prefix and whether the whole-block cudaHostAlloc arm is still legal.
//   * a named NINFER_HOST_PIN_GIB prefix wins over the automatic WDDM/guard cap (and `full_pin`
//     keeps ignoring it, as it always has);
//   * the WDDM/guard cap applies ONLY when no explicit pin was named and the whole-pin-required
//     alias/freeze paths are off. It never grows the ask and never changes `arena_bytes`;
//   * the whole-block arm is chosen only when `full_pin` was requested AND the pinned prefix still
//     covers the whole arena - i.e. when the arena fits the WDDM shared segment and the guard.
//     Over budget the same arena is kept in host RAM with a smaller pinned prefix.
struct HostPinDecision {
    std::uint64_t pin_bytes   = 0;
    bool          whole_block = false;
};

inline HostPinDecision decide_host_pin(std::uint64_t arena_bytes, bool full_pin, bool pin_named,
                                       std::uint64_t named_pin_bytes,
                                       std::uint64_t host_pin_limit,
                                       std::uint64_t wddm_allowance,
                                       bool          wddm_pin_cap_enabled,
                                       bool          whole_pin_required) {
    HostPinDecision out;
    std::uint64_t   pin_bytes = arena_bytes;
    if (!full_pin && pin_named) {
        pin_bytes = std::min(named_pin_bytes, arena_bytes);
    } else if (wddm_pin_cap_enabled && !whole_pin_required) {
        pin_bytes = host_pin_prefix_target(arena_bytes, host_pin_limit, wddm_allowance);
    }
    out.pin_bytes   = pin_bytes;
    out.whole_block = full_pin && pin_bytes >= arena_bytes;
    return out;
}

// Slices to unregister after a driver refusal: trailing slices (lowest priority, registered last)
// until `target_release_bytes` is reached. `slice_bytes` is in registration order, sizes as given.
inline std::size_t pin_slices_to_release_on_refusal(
    std::span<const std::uint64_t> slice_bytes,
    std::uint64_t target_release_bytes = kWddmPinRefusalReleaseBytes) noexcept {
    std::uint64_t released = 0;
    std::size_t count      = 0;
    for (std::size_t i = slice_bytes.size(); i-- > 0 && released < target_release_bytes;) {
        released += slice_bytes[i];
        ++count;
    }
    return count;
}

// ---------------------------------------------------------------------------------------------------
// Windows commit + WDDM ceiling for the DEFAULT host KV budget (port of the host KV pin ceiling
// from Strata e24c03943, kv_auto_spill.hpp: compute_host_kv_pin_ceiling, including the Q4-74
// later_host_bytes rule from #10908/#11275).
//
// Strata's rule:
//   * `later_host_bytes == 0`: KV may take `avail - os_reserve`.
//   * full experts (+ explicit conversation cache, passed as `later_host_bytes`) fit in available
//     RAM alone within the 1 GiB measurement tolerance (`avail + 1 GiB >= later_host_bytes`):
//     KV gets only what remains beside them minus the fit reserve (2 GiB, or `os_reserve_bytes`
//     when explicitly named). This is the "KV never evicts a full expert arena" branch.
//   * otherwise (4-tier spill): KV gets the bounded share
//     `min(avail - (os_reserve + 2 GiB), 40% * (avail - os_reserve))`.
// Then the Windows commit guard (`commit_avail - os_reserve`) and the WDDM shared-memory ceiling
// (`budget - usage - 3 GiB`, or `total/2 - 3 GiB` when DXGI is unavailable) apply on top.
//
// ninfer derives its default Host KV budget in normalize_engine_options() BEFORE the host expert
// tier exists (attach_expert_cache sizes it later in construct_model_once), so normalize passes
// later_host_bytes = 0. construct_model_once() can apply the later_host_bytes rule to the derived
// default once NINFER_EXPERT_HOST_ARENA_MB names the arena (see the NINFER_HOST_KV_EXPERT_RESERVE
// path there); an arena whose size is only discovered at attach time still has no input here.
// Callers apply this to the derived default only - an explicit --host-context-mib /
// ContextCacheOptions::host_capacity_bytes always wins.
struct HostKvBudgetFacts {
    std::uint64_t avail_host_ram_bytes     = 0; // ullAvailPhys
    std::uint64_t total_phys_ram_bytes     = 0; // ullTotalPhys
    std::uint64_t commit_avail_bytes       = 0; // ullAvailPageFile (0 = unknown / not Windows)
    std::uint64_t wddm_shared_budget_bytes = 0; // DXGI non-local budget (0 = unknown)
    std::uint64_t wddm_shared_usage_bytes  = 0; // DXGI non-local current usage
    std::uint64_t later_host_bytes         = 0; // host expert arena reserved first (0 = none known)
    std::uint64_t os_reserve_bytes         = 0; // explicit OS reserve (0 = auto 4/6 GiB)
    bool          is_windows               = false;
};

inline constexpr std::uint64_t kHostKvWddmHeadroomBytes = 3ull << 30;
inline constexpr std::uint64_t kHostKvFitReserveBytes   = 2ull << 30;
inline constexpr std::uint64_t kHostKvSpillReserveBytes = 2ull << 30;
inline constexpr std::uint64_t kHostKvFitToleranceBytes = 1ull << 30;

inline std::uint64_t host_kv_saturating_add(std::uint64_t a, std::uint64_t b) noexcept {
    return a > std::numeric_limits<std::uint64_t>::max() - b
               ? std::numeric_limits<std::uint64_t>::max()
               : a + b;
}

// task-94 (round 17): derived host-context budget must leave an explicit host-RAM margin for
// Windows / LMCache / other processes when the host expert arena is already pinned beside it.
// Live v1.4.8: free physical 48,577 MiB, derived budget 24,288 MiB (1/2 free) + host expert
// arena 19,000 MiB = 43.3 GiB claimed, leaving only ~5 GiB of headroom before long-run pinned
// extents grow. The default reserve is 8 GiB (env NINFER_HOST_RAM_RESERVE_MIB, 0 restores the
// legacy half-of-free behaviour). Only the DERIVED default goes through this helper; an explicit
// --host-context-mib always wins and the budget remains a lazy cap (nothing is pinned up front).
inline constexpr std::uint64_t kDefaultHostRamReserveMib = 8192;
inline constexpr std::uint64_t kDerivedHostContextFloorBytes = 4ull << 30;

[[nodiscard]] inline std::uint64_t host_ram_reserve_bytes_from_env() noexcept {
    static const std::uint64_t value = [] {
        const char* text = std::getenv("NINFER_HOST_RAM_RESERVE_MIB");
        if (text == nullptr || *text == '\0') { return kDefaultHostRamReserveMib << 20; }
        char* end = nullptr;
        const unsigned long long mib = std::strtoull(text, &end, 10);
        if (end == text) { return kDefaultHostRamReserveMib << 20; }
        if (mib > (~0ULL >> 20)) { return ~0ULL; }
        return static_cast<std::uint64_t>(mib) << 20;
    }();
    return value;
}

// Derived host-context budget (bytes):
//   min(free_host / 2, max(0, free_host - host_expert_arena - reserve))
// floored at 4 GiB (the historical KV floor; on very small boxes the floor can override the
// reserve, which is the documented caller-visible floor). host_arena_bytes == 0 when the arena
// is not named in the environment yet; the reserve still caps the budget when it is binding.
[[nodiscard]] inline std::uint64_t host_context_budget_derived_bytes(
    std::uint64_t free_host_bytes, std::uint64_t host_expert_arena_bytes,
    std::uint64_t reserve_bytes,
    std::uint64_t floor_bytes = kDerivedHostContextFloorBytes) noexcept {
    if (free_host_bytes == 0) { return 0; }
    const std::uint64_t half = free_host_bytes / 2;
    const std::uint64_t claimed =
        host_kv_saturating_add(host_expert_arena_bytes, reserve_bytes);
    const std::uint64_t after_reserve =
        free_host_bytes > claimed ? free_host_bytes - claimed : 0;
    const std::uint64_t capped = std::min(half, after_reserve);
    return std::max(floor_bytes, capped);
}

inline std::uint64_t host_kv_budget_ceiling(const HostKvBudgetFacts& facts) {
    constexpr std::uint64_t kGiB = 1ull << 30;
    if (facts.avail_host_ram_bytes == 0) { return 0; }
    const std::uint64_t os_reserve =
        facts.os_reserve_bytes > 0
            ? facts.os_reserve_bytes
            : ((facts.total_phys_ram_bytes > 0 && facts.total_phys_ram_bytes <= 34ull * kGiB)
                   ? 4ull * kGiB
                   : 6ull * kGiB);
    std::uint64_t cap = 0;
    if (facts.later_host_bytes == 0) {
        cap = facts.avail_host_ram_bytes > os_reserve
                  ? facts.avail_host_ram_bytes - os_reserve
                  : 0;
    } else if (host_kv_saturating_add(facts.avail_host_ram_bytes, kHostKvFitToleranceBytes) >=
               facts.later_host_bytes) {
        // Full experts fit in RAM beside KV: reserve them first, then leave KV what remains.
        const std::uint64_t fit_reserve = facts.os_reserve_bytes > 0 ? facts.os_reserve_bytes
                                                                      : kHostKvFitReserveBytes;
        const std::uint64_t need = host_kv_saturating_add(facts.later_host_bytes, fit_reserve);
        cap = facts.avail_host_ram_bytes > need ? facts.avail_host_ram_bytes - need : 0;
    } else {
        // The full arena does not fit: bounded 4-tier spill share for KV.
        const std::uint64_t spill_floor =
            host_kv_saturating_add(os_reserve, kHostKvSpillReserveBytes);
        if (facts.avail_host_ram_bytes > spill_floor) {
            cap = facts.avail_host_ram_bytes - spill_floor;
            const std::uint64_t share_cap =
                (facts.avail_host_ram_bytes - os_reserve) * 2ull / 5ull;
            cap = std::min(cap, share_cap);
        }
    }
    if (facts.is_windows && facts.commit_avail_bytes > 0 &&
        facts.commit_avail_bytes != ~std::uint64_t{0}) {
        const std::uint64_t commit_cap =
            facts.commit_avail_bytes > os_reserve ? facts.commit_avail_bytes - os_reserve : 0;
        cap = std::min(cap, commit_cap);
    }
    if (facts.is_windows) {
        // WDDM shared-segment accounting (Strata 56cfb772b): CUDA-pinned host pages are charged
        // to the same DXGI non-local segment as the host expert arena and the later mapped
        // buffers. Reserve `later_host_bytes` inside the WDDM budget before letting auto host-KV
        // sizing spend it, or KV pinning consumes what the arena needs and the driver refuses
        // the arena's pinned slices (the refused tail drops to pageable).
        std::uint64_t wddm_total          = std::numeric_limits<std::uint64_t>::max();
        std::uint64_t wddm_used_plus_head = 0;
        if (facts.wddm_shared_budget_bytes > 0) {
            wddm_total          = facts.wddm_shared_budget_bytes;
            wddm_used_plus_head = host_kv_saturating_add(facts.wddm_shared_usage_bytes,
                                                         kHostKvWddmHeadroomBytes);
        } else if (facts.total_phys_ram_bytes > 0) {
            // Strata's fallback when DXGI is unavailable: WDDM's shared-memory ceiling is about
            // half the box's RAM; keep the same 3 GiB headroom inside it.
            wddm_total          = facts.total_phys_ram_bytes / 2;
            wddm_used_plus_head = kHostKvWddmHeadroomBytes;
        }
        if (wddm_total != std::numeric_limits<std::uint64_t>::max()) {
            const std::uint64_t reserved = host_kv_saturating_add(wddm_used_plus_head,
                                                                  facts.later_host_bytes);
            const std::uint64_t wddm_cap =
                wddm_total > reserved ? wddm_total - reserved : 0;
            cap = std::min(cap, wddm_cap);
        }
    }
    return cap;
}

// ---------------------------------------------------------------------------------------------------
// Low-priority WDDM startup/robustness policy (Strata chunk-8: 177e1136f F21, 965ae966b #8817,
// 3c6f02830 F14/F19). Pure arithmetic so the thresholds can be unit-tested without a GPU.
//
//   * F21 (177e1136f): on Windows WDDM CUDA at >100K active context, large automatic prefill
//     chunks (>= 4096) intermittently stalled/faulted in batched prefill; Strata caps the auto
//     chunk to 2048. ninfer's concurrency profile already clamps to 2048 and single-request 262K
//     measured 4096 stable, so the cap is OPT-IN here: NINFER_WIN_LONG_CHUNK names the token cap
//     ("auto" = 2048, or a number >= 512); unset/0 disables it and keeps ninfer's measured chunk.
//   * #8817 (965ae966b): on Windows WDDM CUDA, instantiating a new graph with <192 MiB free VRAM
//     can push WDDM into page-out / Event 153; evict older graphs first. Conversation-cache
//     restore is skipped when any card has <256 MiB free so post-restore graph capture keeps its
//     headroom. Ninfer's graph instantiate (src/core/decode_graph.cpp:201 / program/graphs.cpp)
//     and restore admission (runtime/engine/context_cache/resource_manager.h) are outside
//     task-24's write scope; these predicates are the tested policy for that wiring.
//   * F19 (3c6f02830): a transient <16 MiB free-VRAM reading (WDDM/driver hiccup) is retried
//     after 50/100/200 ms with a cudaDeviceSynchronize before treating the reading as final;
//     ninfer's free==0 throw and current_free_device_bytes() callers use this retry. After an
//     early shrink, Strata regrows the expert cache once when free VRAM rebounds >512 MiB above
//     `want`; ninfer has no startup shrink loop (its fallback is resident->streamed and the
//     runtime pool growth is controller-owned), so the regrow arithmetic is provided/tested for
//     a future load-retry loop and not wired here.
//   * F14 (3c6f02830): Strata's startup OOM retry shrinks 15/16 for the first 16 attempts then
//     3/4 up to 32 attempts instead of stopping at ~35.6%. Same note as the regrow rule: ninfer
//     has no equivalent iterative load-shrink loop, so the step arithmetic is provided/tested
//     without changing startup behavior.
inline constexpr std::uint64_t kWddmWinLongContextTokens     = 100000;
inline constexpr std::uint32_t kWddmWinLongChunkDefault      = 2048;
inline constexpr std::uint32_t kWddmWinLongChunkMinCap       = 512;
inline constexpr std::uint64_t kWddmTransientLowVramBytes    = 16ull << 20;
inline constexpr std::uint32_t kWddmTransientRetryDelaysMs[3] = {50, 100, 200};
inline constexpr std::uint32_t kWddmOomShrinkFastAttempts    = 16;
inline constexpr std::uint32_t kWddmOomShrinkMaxAttempts     = 32;
inline constexpr std::uint64_t kWddmRegrowFreeSurplusBytes   = 512ull << 20;
inline constexpr std::uint64_t kWddmRegrowKeepFreeBytes      = 128ull << 20;
inline constexpr std::uint64_t kWddmRegrowMinGainBytes       = 256ull << 20;
inline constexpr std::uint64_t kWddmGraphEvictFloorBytes     = 192ull << 20;
inline constexpr std::uint64_t kWddmRestoreVramFloorBytes    = 256ull << 20;

inline bool wddm_transient_low_vram(std::uint64_t free_bytes) noexcept {
    return free_bytes < kWddmTransientLowVramBytes;
}

// NINFER_WIN_LONG_CHUNK value -> token cap; 0 = disabled. "auto" (or any word starting with 'a')
// means 2048; otherwise a plain decimal token count >= 512 (small numbers are rejected rather
// than capping a prefill to a handful of tokens).
inline std::uint32_t wddm_win_long_chunk_env_cap(const char* env_value) noexcept {
    if (env_value == nullptr || *env_value == '\0') { return 0; }
    if (env_value[0] == 'a' || env_value[0] == 'A') { return kWddmWinLongChunkDefault; }
    std::uint64_t value = 0;
    for (const char* p = env_value; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') { return 0; }
        value = value * 10 + static_cast<unsigned>(*p - '0');
        if (value > std::numeric_limits<std::uint32_t>::max()) { return 0; }
    }
    if (value < kWddmWinLongChunkMinCap) { return 0; }
    return static_cast<std::uint32_t>(value);
}

// F21: effective prefill chunk for the opt-in Windows >100K guard. Never grows the chunk and
// never changes the non-Windows / non-generation / <=100K paths.
inline std::uint32_t wddm_win_long_prefill_chunk(std::uint32_t current_chunk, bool windows_host,
                                                 bool generation, std::uint64_t max_context,
                                                 std::uint32_t env_cap_tokens) noexcept {
    if (!windows_host || !generation || max_context <= kWddmWinLongContextTokens) {
        return current_chunk;
    }
    if (env_cap_tokens == 0) { return current_chunk; }
    return current_chunk > env_cap_tokens ? env_cap_tokens : current_chunk;
}

// F14: next expert-cache size after an OOM at `failed_attempts` (0-based count before this
// shrink): 15/16 for attempts 0..15, then 3/4 for 16..31. Returns 0 once the retry budget is
// exhausted (the caller stops as before).
inline std::uint64_t wddm_oom_shrink_next(std::uint64_t current_bytes,
                                          std::uint32_t failed_attempts) noexcept {
    if (failed_attempts >= kWddmOomShrinkMaxAttempts) { return 0; }
    if (failed_attempts < kWddmOomShrinkFastAttempts) {
        return (current_bytes / 16) * 15 + ((current_bytes % 16) * 15) / 16;
    }
    return (current_bytes / 4) * 3 + ((current_bytes % 4) * 3) / 4;
}

// F19 regrow decision: returns the new expert-cache byte target (or current_bytes when no
// regrow is warranted). One-shot regrow toward the original allocation after an early shrink,
// when free VRAM has rebounded more than `kWddmRegrowFreeSurplusBytes` above `want_bytes`.
inline std::uint64_t wddm_expert_cache_regrow_target(std::uint64_t free_bytes,
                                                     std::uint64_t want_bytes,
                                                     std::uint64_t current_bytes,
                                                     std::uint64_t original_bytes) noexcept {
    if (current_bytes >= original_bytes) { return current_bytes; }
    if (free_bytes <= host_kv_saturating_add(want_bytes, kWddmRegrowFreeSurplusBytes)) {
        return current_bytes;
    }
    const std::uint64_t surplus = free_bytes - want_bytes - kWddmRegrowKeepFreeBytes;
    const std::uint64_t target =
        std::min(original_bytes, host_kv_saturating_add(current_bytes, surplus));
    return target > host_kv_saturating_add(current_bytes, kWddmRegrowMinGainBytes) ? target
                                                                                 : current_bytes;
}

// #8817: graph-instantiate / conversation-restore WDDM headroom policy (Windows only).
inline bool wddm_graph_needs_eviction(std::uint64_t free_bytes, bool windows_host) noexcept {
    return windows_host && free_bytes < kWddmGraphEvictFloorBytes;
}

inline bool wddm_restore_vram_ok(std::uint64_t free_bytes, bool windows_host) noexcept {
    return !windows_host || free_bytes >= kWddmRestoreVramFloorBytes;
}

// task-36 (#8817): scoped admission hook for DecodeGraphExecutable::instantiate(). graphs.cpp
// installs a ProgramImpl-backed gate around graph-family instantiation; decode_graph.cpp consults
// it on Windows when free VRAM is below kWddmGraphEvictFloorBytes and may evict older graph
// families. Thread-local so concurrent Programs/threads never observe another's context, and
// default-null so every other caller (tests, ad-hoc graphs) keeps the old instantiate path.
using WddmGraphAdmissionGate = bool (*)(void* context, std::uint64_t free_bytes);
inline thread_local WddmGraphAdmissionGate wddm_graph_admission_gate = nullptr;
inline thread_local void* wddm_graph_admission_context = nullptr;

struct WddmGraphAdmissionScope {
    WddmGraphAdmissionGate previous_gate    = nullptr;
    void*                  previous_context = nullptr;
    WddmGraphAdmissionScope(WddmGraphAdmissionGate gate, void* context)
        : previous_gate(wddm_graph_admission_gate),
          previous_context(wddm_graph_admission_context) {
        wddm_graph_admission_gate    = gate;
        wddm_graph_admission_context = context;
    }
    ~WddmGraphAdmissionScope() {
        wddm_graph_admission_gate    = previous_gate;
        wddm_graph_admission_context = previous_context;
    }
    WddmGraphAdmissionScope(const WddmGraphAdmissionScope&)            = delete;
    WddmGraphAdmissionScope& operator=(const WddmGraphAdmissionScope&) = delete;
};

} // namespace ninfer::runtime
