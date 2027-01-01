#pragma once

// Pure, header-only heat policy for adaptive expert residency.
//
// This module is deliberately CPU-only and depends only on the C++ standard library. It mirrors
// the selection rules in engines/strata-dsv41/engine/include/strata/core/async_promo.hpp so the
// policy can be unit tested and reused independently of any GPU or runtime state:
//   - smooth per-round swap budgets under batching;
//   - heat-density admission with a hysteresis margin and additive floor;
//   - bounded prompt-prefill seeding;
//   - decaying per-layer heat and per-slot promotion cooldowns;
//   - deterministic candidate/victim matching and globally ranked swap selection.
//
// All environment variables are read afresh by config_from_env() (and by the environment-driven
// smooth_swap_budget() overload); nothing is cached.

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::heat_policy {

struct Config {
    bool enabled = true;
    float admit_margin = 1.25f;
    float min_heat = 2.0f;
    float prompt_weight = 0.50f;
    float prompt_max_add = 6.0f;
    int cooldown_rounds = 2;
    // General framework default (GPU 2027-01-01): 8192 experts per adaptive hot-set round. On C8
    // state1 (explicit profile + ADAPTIVE=1, spec none, 42-token chat prompt, same prompt repeated
    // to 128 tokens) the old 192 budget swapped 192 experts per round (coverage 0.786 -> 0.837,
    // decode 56-70 tok/s); 8192 swapped 4143 (coverage 0.7874 -> 0.9882, [decode-gpu] mean
    // 14.0 -> 8.0 ms, decode 116.9/115.2/123.1 tok/s). Uniform for every model/variant/scene;
    // NINFER_HEAT_SWAP_BUDGET still overrides it (zero is a valid explicit value).
    int configured_swaps = 8192;
    float decay = 0.5f;
    bool prompt_warm = false;
    // task-107: smooth active-batch-slot capping is opt-in for A/B/debug. Default false =
    // bypass the smooth cap and return configured_swaps directly (GPU A/B 2027-01-01 proved the
    // idle round's full budget is effective with no side effects: state8 no-spec coverage
    // 0.8722 -> 0.9936, decode 63-70 -> 83.6-87.7 tok/s; C8 8-lane k12 within noise). Only an
    // exact NINFER_HEAT_SMOOTH_BUDGET=1 restores the old formula (C2..C3 96, C4..C15 64,
    // C16+ 32); unset/empty/"0"/invalid all bypass. General for every model, variant and scene.
    bool smooth_budget = false;
};

namespace detail {

inline std::string_view trim_env_value(std::string_view value) noexcept {
    std::size_t first = 0;
    while (first < value.size() &&
           std::isspace(static_cast<unsigned char>(value[first])) != 0) {
        ++first;
    }
    std::size_t last = value.size();
    while (last > first &&
           std::isspace(static_cast<unsigned char>(value[last - 1])) != 0) {
        --last;
    }
    return value.substr(first, last - first);
}

inline std::string_view trim_env_value(const char* raw) noexcept {
    if (raw == nullptr) return {};
    return trim_env_value(std::string_view(raw));
}

inline bool ascii_iequals(std::string_view lhs, std::string_view rhs) noexcept {
    if (lhs.size() != rhs.size()) return false;
    for (std::size_t i = 0; i < lhs.size(); ++i) {
        const auto a = static_cast<unsigned char>(lhs[i]);
        const auto b = static_cast<unsigned char>(rhs[i]);
        if (std::tolower(a) != std::tolower(b)) return false;
    }
    return true;
}

// std::getenv is the portable C++ standard interface. Keep this standalone header warning-clean
// at MSVC /W4 by suppressing only the MSVC-specific deprecation warning around that call.
inline const char* read_env(const char* name) noexcept {
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)
#endif
    return std::getenv(name);
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
}

// Parse a complete decimal non-negative finite float. Empty, malformed, non-finite and negative
// values are rejected so the caller can retain its default.
inline bool parse_nonnegative_float(const char* raw, float& out) {
    const std::string_view trimmed = trim_env_value(raw);
    if (trimmed.empty()) return false;
    const std::string text(trimmed);
    char* end = nullptr;
    const float value = std::strtof(text.c_str(), &end);
    if (end == text.c_str() || end != text.c_str() + text.size()) return false;
    if (!std::isfinite(value) || value < 0.0f) return false;
    out = value;
    return true;
}

// Parse a complete decimal non-negative int. Fractions, trailing junk, overflow and negative
// values are rejected.
inline bool parse_nonnegative_int(const char* raw, int& out) {
    const std::string_view trimmed = trim_env_value(raw);
    if (trimmed.empty()) return false;
    const std::string text(trimmed);
    char* end = nullptr;
    const long long value = std::strtoll(text.c_str(), &end, 10);
    if (end == text.c_str() || end != text.c_str() + text.size()) return false;
    if (value < 0 || value > static_cast<long long>(std::numeric_limits<int>::max())) {
        return false;
    }
    out = static_cast<int>(value);
    return true;
}

inline float env_nonnegative_float(const char* name, float fallback) {
    const char* raw = read_env(name);
    float parsed = 0.0f;
    if (raw != nullptr && parse_nonnegative_float(raw, parsed)) return parsed;
    return fallback;
}

inline int env_nonnegative_int(const char* name, int fallback) {
    const char* raw = read_env(name);
    int parsed = 0;
    if (raw != nullptr && parse_nonnegative_int(raw, parsed)) return parsed;
    return fallback;
}

// NINFER_HEAT_SMOOTH_BUDGET: opt-in smooth per-round swap budget switch. Default bypass (false):
// ignore active_batch_slots and use configured_swaps directly. Only an exact trimmed "1" enables
// the old smooth_swap_budget formula (C2..C3 96, C4..C15 64, C16+ 32). Unset, empty, "0" and any
// other value (including "2", "01", "-1", non-numeric) all fall back to the bypass default.
inline bool env_smooth_budget_enabled() {
    const char* raw = read_env("NINFER_HEAT_SMOOTH_BUDGET");
    if (raw == nullptr) return false;
    const std::string_view value = trim_env_value(raw);
    return value == "1";
}

// NINFER_HEAT_POLICY: unset/empty/auto/1/on/true enable, 0/off/false disable. Matching is
// case-insensitive and ignores surrounding whitespace; unknown values keep the default (enabled).
inline bool env_policy_enabled() {
    const char* raw = read_env("NINFER_HEAT_POLICY");
    if (raw == nullptr) return true;
    const std::string_view value = trim_env_value(raw);
    if (value.empty()) return true;
    if (ascii_iequals(value, "auto") || ascii_iequals(value, "1") ||
        ascii_iequals(value, "on") || ascii_iequals(value, "true")) {
        return true;
    }
    if (ascii_iequals(value, "0") || ascii_iequals(value, "off") ||
        ascii_iequals(value, "false")) {
        return false;
    }
    return true;
}

// NINFER_PROMPT_WARM is opt-in for this policy: only an explicit non-zero integer, "true" or
// "on" (case-insensitive) enables it. Unset/empty/0/off/false/malformed all leave it disabled.
inline bool env_prompt_warm_enabled() {
    const char* raw = read_env("NINFER_PROMPT_WARM");
    if (raw == nullptr) return false;
    const std::string_view value = trim_env_value(raw);
    if (value.empty()) return false;
    if (ascii_iequals(value, "true") || ascii_iequals(value, "on")) return true;
    int parsed = 0;
    return parse_nonnegative_int(raw, parsed) && parsed != 0;
}

inline std::uint64_t sanitize_slot_bytes(std::uint64_t slot_bytes) noexcept {
    return slot_bytes == 0 ? 1 : slot_bytes;
}

inline std::uint64_t sanitize_slot_bytes(float slot_bytes) noexcept {
    if (!(slot_bytes > 0.0f) || !std::isfinite(slot_bytes)) return 1;
    const long double wide = static_cast<long double>(slot_bytes);
    const long double max_bytes =
        static_cast<long double>(std::numeric_limits<std::uint64_t>::max());
    if (wide >= max_bytes) return std::numeric_limits<std::uint64_t>::max();
    return static_cast<std::uint64_t>(slot_bytes);
}

struct RankedExpert {
    std::uint32_t expert = 0;
    float heat = 0.0f;
};

// Candidates: heat descending, then expert ascending. NaNs (if injected directly) sort last.
inline bool candidate_precedes(const RankedExpert& a, const RankedExpert& b) noexcept {
    const bool a_nan = std::isnan(a.heat);
    const bool b_nan = std::isnan(b.heat);
    if (a_nan != b_nan) return b_nan;
    if (!a_nan && a.heat != b.heat) return a.heat > b.heat;
    return a.expert < b.expert;
}

// Victims: heat ascending, then expert descending. NaNs (if injected directly) sort last.
inline bool victim_precedes(const RankedExpert& a, const RankedExpert& b) noexcept {
    const bool a_nan = std::isnan(a.heat);
    const bool b_nan = std::isnan(b.heat);
    if (a_nan != b_nan) return b_nan;
    if (!a_nan && a.heat != b.heat) return a.heat < b.heat;
    return a.expert > b.expert;
}

} // namespace detail

// Read the current process environment without caching. Invalid, non-finite or negative numeric
// values fall back to the field defaults; zero is a valid explicit value. NINFER_PROMPT_WARM
// remains opt-in (default false).
[[nodiscard]] inline Config config_from_env() {
    Config cfg;
    cfg.enabled = detail::env_policy_enabled();
    cfg.admit_margin = detail::env_nonnegative_float("NINFER_HEAT_ADMIT_MARGIN", cfg.admit_margin);
    cfg.min_heat = detail::env_nonnegative_float("NINFER_HEAT_MIN_HEAT", cfg.min_heat);
    cfg.prompt_weight =
        detail::env_nonnegative_float("NINFER_HEAT_PROMPT_WEIGHT", cfg.prompt_weight);
    cfg.prompt_max_add =
        detail::env_nonnegative_float("NINFER_HEAT_PROMPT_MAX_ADD", cfg.prompt_max_add);
    cfg.cooldown_rounds =
        detail::env_nonnegative_int("NINFER_HEAT_COOLDOWN_ROUNDS", cfg.cooldown_rounds);
    cfg.configured_swaps =
        detail::env_nonnegative_int("NINFER_HEAT_SWAP_BUDGET", cfg.configured_swaps);
    cfg.smooth_budget = detail::env_smooth_budget_enabled();
    cfg.decay = detail::env_nonnegative_float("NINFER_HEAT_DECAY", cfg.decay);
    cfg.prompt_warm = detail::env_prompt_warm_enabled();
    return cfg;
}

// Smooth per-round swap budget matching Strata's async_promo::smooth_swap_budget. C1 preserves
// the full configured budget; C2..C3 cap at 96, C4..C15 at 64, and C16+ at 32 per round.
// `smooth_budget == false` (the default unless NINFER_HEAT_SMOOTH_BUDGET=1) ignores
// active_batch_slots and returns configured_swaps directly (zero/negative configured_swaps still
// yields zero).
[[nodiscard]] inline int smooth_swap_budget(int configured_swaps, int active_batch_slots,
                                           bool smooth_budget) noexcept {
    if (configured_swaps <= 0) return 0;
    if (!smooth_budget) return configured_swaps;
    if (active_batch_slots <= 1) return configured_swaps;
    int cap = configured_swaps;
    if (active_batch_slots >= 16) {
        cap = 32;
    } else if (active_batch_slots >= 4) {
        cap = 64;
    } else {
        cap = 96;
    }
    return std::min(configured_swaps, cap);
}

// Environment-driven form: reads NINFER_HEAT_SMOOTH_BUDGET afresh. Default is bypass (returns
// configured_swaps); only an exact "1" applies the smooth formula. Kept as the two-argument API
// for callers/tests that do not thread a Config through.
[[nodiscard]] inline int smooth_swap_budget(int configured_swaps, int active_batch_slots) noexcept {
    return smooth_swap_budget(configured_swaps, active_batch_slots,
                              detail::env_smooth_budget_enabled());
}

// Exact Strata async_promo::beats_victim semantics. Heat density is heat / max(1, bytes) in
// double precision. A positive victim density requires cand_density > vict_density * admit_margin
// (strict). A non-positive victim density only requires cand_density > 0. The additive min_gain
// floor is checked first: cand_heat < vict_heat + min_gain rejects the candidate.
[[nodiscard]] inline bool beats_victim(float cand_heat, std::uint64_t cand_bytes, float vict_heat,
                                       std::uint64_t vict_bytes, float min_gain,
                                       float admit_margin) noexcept {
    if (cand_heat < vict_heat + min_gain) return false;
    const double cd = static_cast<double>(cand_heat) /
                      static_cast<double>(std::max<std::uint64_t>(1ull, cand_bytes));
    const double vd = static_cast<double>(vict_heat) /
                      static_cast<double>(std::max<std::uint64_t>(1ull, vict_bytes));
    if (vd <= 0.0) return cd > 0.0;
    return cd > vd * static_cast<double>(admit_margin);
}

// Exact Strata async_promo::seed_usage_from_prefill semantics. An expert routed at the uniform
// rate gets +weight * 2.5, an expert at 2x uniform gets +weight * 5.0, capped at max_add per
// expert. Existing usage is incremented, never overwritten. weight <= 0 is a no-op.
inline void seed_usage_from_prefill(float* layer_usage, const std::int32_t* cnt,
                                    std::int32_t n_expert, std::int64_t n_tokens, std::int32_t k,
                                    float weight = 0.50f, float max_add = 6.0f) {
    if (layer_usage == nullptr || cnt == nullptr || n_expert <= 0 || n_tokens <= 0 || k <= 0 ||
        weight <= 0.0f) {
        return;
    }
    const float expected =
        std::max(1.0f, static_cast<float>(n_tokens * static_cast<std::int64_t>(k)) /
                           static_cast<float>(n_expert));
    const float scale = (weight * 2.5f) / expected;
    for (std::int32_t e = 0; e < n_expert; ++e) {
        if (cnt[e] <= 0) continue;
        const float add = std::min(max_add, static_cast<float>(cnt[e]) * scale);
        layer_usage[e] += add;
    }
}

// Decaying per-layer/per-expert heat, stored row-major with `layers * experts` floats.
// resize() initializes an empty, zeroed table and resets `round`; begin_round() decays all heat
// and advances the round without clearing prompt data. Callers own prompt-data lifecycle.
struct HeatTable {
    std::uint32_t layers = 0;
    std::uint32_t experts = 0;
    std::uint32_t round = 0;
    std::vector<float> heat;

    void resize(std::uint32_t layers_, std::uint32_t experts_) {
        layers = layers_;
        experts = experts_;
        round = 0;
        heat.assign(static_cast<std::size_t>(layers) * static_cast<std::size_t>(experts), 0.0f);
    }

    void begin_round(float decay) {
        for (float& value : heat) value *= decay;
        ++round;
    }

    void add_heat(std::uint32_t layer, std::uint32_t expert, float amount) {
        if (layer >= layers || expert >= experts) return;
        const std::size_t index =
            static_cast<std::size_t>(layer) * static_cast<std::size_t>(experts) + expert;
        if (index < heat.size()) heat[index] += amount;
    }

    // Convert uint64 route counts to int32 (saturating at INT32_MAX), then add the bounded
    // prefill usage to this layer's row. This method intentionally does not check cfg.prompt_warm:
    // the caller decides whether prompt seeding is enabled. It does not decay or clear any data.
    //
    // `n_expert` counters are converted. If it exceeds the table width, only the first
    // min(n_expert, experts) counters are stored and that stored width is used for normalization.
    // A missing/invalid layer, empty counter set, non-positive n_tokens or top_k is a no-op.
    void seed_prefill_layer(std::uint32_t layer, const std::uint64_t* counts,
                            std::uint32_t n_expert, std::int64_t n_tokens, std::uint32_t top_k,
                            const Config& cfg) {
        if (counts == nullptr || layer >= layers || n_expert == 0 || experts == 0 ||
            n_tokens <= 0 || top_k == 0) {
            return;
        }
        constexpr auto kInt32Max = std::numeric_limits<std::int32_t>::max();
        if (top_k > static_cast<std::uint32_t>(kInt32Max)) return;
        const std::size_t width_size = std::min<std::size_t>(n_expert, experts);
        if (width_size == 0 || width_size > static_cast<std::size_t>(kInt32Max)) return;
        const auto width = static_cast<std::int32_t>(width_size);
        const std::size_t row_offset =
            static_cast<std::size_t>(layer) * static_cast<std::size_t>(experts);
        if (row_offset + width_size > heat.size()) return;

        std::vector<std::int32_t> counts32(static_cast<std::size_t>(width), 0);
        for (std::size_t i = 0; i < static_cast<std::size_t>(width); ++i) {
            counts32[i] = counts[i] > static_cast<std::uint64_t>(kInt32Max)
                              ? kInt32Max
                              : static_cast<std::int32_t>(counts[i]);
        }
        seed_usage_from_prefill(heat.data() + row_offset, counts32.data(), width, n_tokens,
                                static_cast<std::int32_t>(top_k), cfg.prompt_weight,
                                cfg.prompt_max_add);
    }

    [[nodiscard]] float get(std::uint32_t layer, std::uint32_t expert) const {
        if (layer >= layers || expert >= experts) return 0.0f;
        const std::size_t index =
            static_cast<std::size_t>(layer) * static_cast<std::size_t>(experts) + expert;
        return index < heat.size() ? heat[index] : 0.0f;
    }

    [[nodiscard]] double total() const {
        double sum = 0.0;
        for (float value : heat) sum += static_cast<double>(value);
        return sum;
    }
};

// Per-bank/per-expert promotion cooldown. `promoted_round == 0` means never promoted. A marked
// slot is protected when cooldown_rounds > 0, marked > 0, round >= marked, and
// (round - marked) < cooldown_rounds. Out-of-range access is safe and never protected.
struct CooldownTracker {
    std::uint32_t banks = 0;
    std::uint32_t experts = 0;
    std::vector<std::uint32_t> promoted_round;

    void resize(std::uint32_t banks_, std::uint32_t experts_) {
        banks = banks_;
        experts = experts_;
        promoted_round.assign(static_cast<std::size_t>(banks) * static_cast<std::size_t>(experts),
                              0);
    }

    void mark_promoted(std::uint32_t bank, std::uint32_t expert, std::uint32_t round) {
        if (bank >= banks || expert >= experts) return;
        const std::size_t index =
            static_cast<std::size_t>(bank) * static_cast<std::size_t>(experts) + expert;
        if (index < promoted_round.size()) promoted_round[index] = round;
    }

    [[nodiscard]] bool protected_slot(std::uint32_t bank, std::uint32_t expert,
                                      std::uint32_t round, int cooldown_rounds) const {
        if (cooldown_rounds <= 0 || bank >= banks || expert >= experts) return false;
        const std::size_t index =
            static_cast<std::size_t>(bank) * static_cast<std::size_t>(experts) + expert;
        if (index >= promoted_round.size()) return false;
        const std::uint32_t marked = promoted_round[index];
        if (marked == 0 || round < marked) return false;
        return (round - marked) < static_cast<std::uint32_t>(cooldown_rounds);
    }
};

struct Swap {
    std::uint32_t bank = 0, layer = 0, in_expert = 0, out_expert = 0;
    float in_heat = 0, out_heat = 0, gain = 0;
};

// Funnel counters aggregated over all mapped, in-range banks (skipped banks contribute nothing):
//   candidates       = non-resident experts scanned, before the min_heat filter;
//   eligible         = scanned experts with heat >= min_heat (the matching candidate pool);
//   victims          = total victim-pool size before greedy pairing, i.e. unprotected residents;
//   protected_skipped= residents excluded from that pool by the promotion cooldown;
//   deferred         = positive-gain matched pairs not applied because they ranked below budget;
//   budget           = configured_swaps directly by default; the old capped
//                      smooth_swap_budget(cfg.configured_swaps, active_batch_slots) only when
//                      NINFER_HEAT_SMOOTH_BUDGET=1;
//   saturated        = deferred > 0.
struct SelectionStats {
    std::uint32_t candidates = 0, eligible = 0, victims = 0, protected_skipped = 0, deferred = 0,
                  budget = 0;
    bool saturated = false;
};

struct Selection {
    std::vector<Swap> swaps;
    SelectionStats stats;
};

// Select deterministic residency swaps.
//
// `banks` is current_seats.size(). bank_layer supplies each bank's layer; banks with a missing
// mapping or a layer >= heat.layers are skipped and keep their current seats. For each processed
// bank, current seats are normalized to unique experts < heat.experts. Eligible non-residents are
// sorted by heat descending (tie: expert ascending); the victim pool is sorted by heat ascending
// (tie: expert descending). Each candidate greedily takes the first unused victim satisfying
// beats_victim(..., min_gain=0, cfg.admit_margin); the first candidate with no match stops that
// bank. Matches are globally sorted by gain descending (ties: bank, in_expert, out_expert
// ascending) and the first `budget` are applied. Applied swaps are removed/inserted while keeping
// unmatched seats in their original order, then incoming experts are appended in global swap
// order. `target_seats` may alias `current_seats`.
//
// Per-bank bytes: if bank_slot_bytes is non-empty and has exactly one entry per bank, it
// overrides slot_bytes for every bank (positive finite values are truncated to uint64; invalid or
// non-positive values become 1). Otherwise slot_bytes applies uniformly, with zero becoming 1.
//
// If !cfg.enabled or budget == 0, target_seats is assigned current_seats verbatim and no swaps or
// funnel counts are produced (stats.budget is still reported). For valid, already-normalized
// current seats the output therefore always has the same shape and unique experts per bank.
// Malformed processed-bank seats are deduplicated/range-filtered before applying swaps.
[[nodiscard]] inline Selection select_swaps(
    const HeatTable& heat, const std::vector<std::uint32_t>& bank_layer,
    const std::vector<std::vector<std::uint32_t>>& current_seats, std::uint64_t slot_bytes,
    const std::vector<float>& bank_slot_bytes, int active_batch_slots, const Config& cfg,
    const CooldownTracker& cooldown,
    std::vector<std::vector<std::uint32_t>>& target_seats) {
    Selection result;
    // task-107: the default is to bypass the smooth active-slot cap for every model; only an
    // exact NINFER_HEAT_SMOOTH_BUDGET=1 restores the old formula. Config::smooth_budget (parsed
    // from the same env by config_from_env) and a fresh env read are OR-ed so a default-constructed
    // Config still sees NINFER_HEAT_SMOOTH_BUDGET=1 set after construction, while unset/empty/"0"/
    // invalid leaves both false and uses the full configured_swaps budget.
    const bool smooth_budget = cfg.smooth_budget || detail::env_smooth_budget_enabled();
    const int budget =
        smooth_swap_budget(cfg.configured_swaps, active_batch_slots, smooth_budget);
    result.stats.budget = static_cast<std::uint32_t>(budget);
    if (!cfg.enabled || budget <= 0) {
        target_seats = current_seats;
        return result;
    }

    const std::size_t bank_count = current_seats.size();
    const bool has_bank_byte_override =
        !bank_slot_bytes.empty() && bank_slot_bytes.size() == bank_count;
    std::vector<std::vector<std::uint32_t>> next = current_seats;
    std::vector<Swap> matches;

    for (std::size_t bank = 0; bank < bank_count; ++bank) {
        if (bank > static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max())) break;
        if (bank >= bank_layer.size()) continue;
        const std::uint32_t layer = bank_layer[bank];
        if (layer >= heat.layers) continue;
        const std::uint32_t experts = heat.experts;

        std::vector<unsigned char> is_resident(static_cast<std::size_t>(experts), 0);
        std::vector<std::uint32_t> resident_ids;
        resident_ids.reserve(current_seats[bank].size());
        for (std::uint32_t expert : current_seats[bank]) {
            if (expert >= experts || is_resident[expert] != 0) continue;
            is_resident[expert] = 1;
            resident_ids.push_back(expert);
        }
        next[bank] = resident_ids;

        std::vector<detail::RankedExpert> candidates;
        candidates.reserve(static_cast<std::size_t>(experts) - resident_ids.size());
        for (std::uint32_t expert = 0; expert < experts; ++expert) {
            if (is_resident[expert] != 0) continue;
            ++result.stats.candidates;
            const float h = heat.get(layer, expert);
            if (!(h >= cfg.min_heat)) continue;
            ++result.stats.eligible;
            candidates.push_back({expert, h});
        }
        std::sort(candidates.begin(), candidates.end(), detail::candidate_precedes);

        std::vector<detail::RankedExpert> victims;
        victims.reserve(resident_ids.size());
        for (std::uint32_t expert : resident_ids) {
            if (cooldown.protected_slot(static_cast<std::uint32_t>(bank), expert, heat.round,
                                        cfg.cooldown_rounds)) {
                ++result.stats.protected_skipped;
                continue;
            }
            victims.push_back({expert, heat.get(layer, expert)});
        }
        result.stats.victims += static_cast<std::uint32_t>(victims.size());
        std::sort(victims.begin(), victims.end(), detail::victim_precedes);

        const std::uint64_t bank_bytes =
            has_bank_byte_override ? detail::sanitize_slot_bytes(bank_slot_bytes[bank])
                                   : detail::sanitize_slot_bytes(slot_bytes);
        std::vector<unsigned char> victim_used(victims.size(), 0);
        for (const detail::RankedExpert& candidate : candidates) {
            std::size_t matched_victim = victims.size();
            for (std::size_t v = 0; v < victims.size(); ++v) {
                if (victim_used[v] != 0) continue;
                if (beats_victim(candidate.heat, bank_bytes, victims[v].heat, bank_bytes,
                                 /*min_gain=*/0.0f, cfg.admit_margin)) {
                    matched_victim = v;
                    break;
                }
            }
            // Candidates are sorted by descending heat, so no later candidate can beat any
            // remaining victim if this one cannot. Stop this bank.
            if (matched_victim == victims.size()) break;
            victim_used[matched_victim] = 1;
            Swap swap;
            swap.bank = static_cast<std::uint32_t>(bank);
            swap.layer = layer;
            swap.in_expert = candidate.expert;
            swap.out_expert = victims[matched_victim].expert;
            swap.in_heat = candidate.heat;
            swap.out_heat = victims[matched_victim].heat;
            swap.gain = candidate.heat - victims[matched_victim].heat;
            matches.push_back(swap);
        }
    }

    std::sort(matches.begin(), matches.end(), [](const Swap& a, const Swap& b) {
        const bool a_nan = std::isnan(a.gain);
        const bool b_nan = std::isnan(b.gain);
        if (a_nan != b_nan) return b_nan;
        if (!a_nan && a.gain != b.gain) return a.gain > b.gain;
        if (a.bank != b.bank) return a.bank < b.bank;
        if (a.in_expert != b.in_expert) return a.in_expert < b.in_expert;
        return a.out_expert < b.out_expert;
    });

    const std::size_t apply_count =
        std::min(matches.size(), static_cast<std::size_t>(budget));
    result.swaps.reserve(apply_count);
    for (std::size_t i = 0; i < matches.size(); ++i) {
        if (i < apply_count) {
            result.swaps.push_back(matches[i]);
        } else if (matches[i].gain > 0.0f) {
            ++result.stats.deferred;
        }
    }
    result.stats.saturated = result.stats.deferred > 0;

    for (const Swap& swap : result.swaps) {
        auto& seats = next[swap.bank];
        const auto it = std::find(seats.begin(), seats.end(), swap.out_expert);
        if (it != seats.end()) seats.erase(it);
        seats.push_back(swap.in_expert);
    }
    target_seats = std::move(next);
    return result;
}

} // namespace ninfer::heat_policy
