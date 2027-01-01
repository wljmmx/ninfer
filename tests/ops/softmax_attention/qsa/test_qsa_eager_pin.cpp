// Host-only table for the eager host-tier direct-branch incremental pin cursor (qsa_layer.cpp).
//
// The eager path may only skip a block when that block's mapping is still present in the pinned
// window. That holds while the window covers the whole block table (pin_blocks() then never evicts)
// and the per-row cursor is dropped whenever the process-wide window epoch moves (resize_window /
// drop_window_mappings). These cases pin the cursor contract without a GPU:
//   * the first step pins every active row's visible prefix and publishes it after pinning,
//   * growth pins only the new tail, and a repeated prefix pins nothing,
//   * a shorter visible prefix (new request / position rollback in a reused table row) never lowers
//     the remembered prefix and never unpins,
//   * a window epoch change resets every row and re-pins the whole prefix,
//   * newly active rows (StateImage residency growth) and multi-pass loop rows pin their prefixes,
//   * rows outside the table are skipped defensively,
//   * a pin batch that throws leaves the prefix unpinned so the next step retries the same tail,
//   * the epoch is published only together with a successfully reset prefix vector.

#include "models/common/text_arch/state/qsa_stream_runtime.h"

#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

using ninfer::models::text_arch::qsa_eager_pin_incremental_step;
using ninfer::models::text_arch::QsaEagerPinCache;

namespace {

int failures = 0;

void check(bool condition, const std::string& label) {
    if (condition) return;
    std::fprintf(stderr, "qsa eager pin: %s failed\n", label.c_str());
    ++failures;
}

// Records the (single) pin batch a step hands to the tier. Set throw_now to model pin_blocks()
// failing after the batch was planned.
struct PinRecorder {
    std::vector<std::uint64_t> pinned;
    std::size_t calls = 0;
    bool throw_now = false;

    void operator()(const std::uint64_t* globals, std::size_t count) {
        ++calls;
        if (throw_now) throw std::runtime_error("pin_blocks failed");
        pinned.insert(pinned.end(), globals, globals + count);
    }
};

struct EvictPinRecorder {
    std::vector<std::uint64_t> pinned;
    std::size_t calls = 0;
    std::uint64_t* mapping_epoch = nullptr;
    bool evict_now = false;
    bool throw_now = false;

    void operator()(const std::uint64_t* globals, std::size_t count) {
        ++calls;
        if (evict_now && mapping_epoch != nullptr) { ++*mapping_epoch; }
        if (throw_now) throw std::runtime_error("pin_blocks failed after eviction");
        pinned.insert(pinned.end(), globals, globals + count);
    }
};

using Prefix = std::vector<std::uint64_t>;

void first_pin_growth_and_rollback() {
    // Geometry: 4 table rows x 8 blocks/row (n_blocks = 32); 1 loop pass, 2 active lanes, stride 4
    // -> active rows 0 and 1 / 2 and 3 stay untouched.
    constexpr std::uint64_t table_rows = 4, blocks_per_row = 8;
    constexpr std::uint32_t passes = 1, lanes = 2, stride = 4;
    std::uint64_t epoch = 0;
    Prefix prefix;

    PinRecorder first;
    qsa_eager_pin_incremental_step(epoch, prefix, 0, table_rows, blocks_per_row, 3, passes, lanes,
                                   stride, first);
    check(prefix == Prefix{3, 3, 0, 0}, "first step publishes the active rows' visible prefix");
    check(first.calls == 1 && first.pinned == Prefix{0, 1, 2, 8, 9, 10},
          "first step pins rows 0-1 blocks 0..2 in table-row-major order");

    PinRecorder repeat;
    qsa_eager_pin_incremental_step(epoch, prefix, 0, table_rows, blocks_per_row, 3, passes, lanes,
                                   stride, repeat);
    check(repeat.calls == 0 && repeat.pinned.empty(), "an unchanged visible prefix pins nothing");
    check(prefix == Prefix{3, 3, 0, 0}, "an unchanged visible prefix keeps the prefix");

    PinRecorder grow;
    qsa_eager_pin_incremental_step(epoch, prefix, 0, table_rows, blocks_per_row, 5, passes, lanes,
                                   stride, grow);
    check(grow.pinned == Prefix{3, 4, 11, 12}, "growth pins only the new tail per active row");
    check(prefix == Prefix{5, 5, 0, 0}, "growth publishes the wider prefix");

    // A second request in the same rows starts again at a short visible prefix; its blocks are
    // already mapped, so nothing may be pinned and nothing may be unpinned or forgotten.
    PinRecorder rollback;
    qsa_eager_pin_incremental_step(epoch, prefix, 0, table_rows, blocks_per_row, 1, passes, lanes,
                                   stride, rollback);
    check(rollback.calls == 0 && rollback.pinned.empty(), "a shorter visible prefix pins nothing");
    check(prefix == Prefix{5, 5, 0, 0}, "a shorter visible prefix never lowers the prefix");

    PinRecorder regrow;
    qsa_eager_pin_incremental_step(epoch, prefix, 0, table_rows, blocks_per_row, 4, passes, lanes,
                                   stride, regrow);
    check(regrow.calls == 0, "positions below the remembered prefix stay mapped");
    check(prefix == Prefix{5, 5, 0, 0}, "regrowing below the remembered prefix keeps it");
}

void epoch_reset_re_pins_everything() {
    constexpr std::uint64_t table_rows = 4, blocks_per_row = 8;
    constexpr std::uint32_t passes = 1, lanes = 2, stride = 4;
    std::uint64_t epoch = 0;
    Prefix prefix;

    PinRecorder warm;
    qsa_eager_pin_incremental_step(epoch, prefix, 7, table_rows, blocks_per_row, 5, passes, lanes,
                                   stride, warm);
    check(prefix == Prefix{5, 5, 0, 0}, "warm-up publishes the prefix at epoch 7");

    // A resize or drop_window_mappings() bumped the process-wide epoch: the same visible prefix
    // must now be pinned from zero even though it is not larger than the cached one.
    PinRecorder after_epoch;
    qsa_eager_pin_incremental_step(epoch, prefix, 8, table_rows, blocks_per_row, 5, passes, lanes,
                                   stride, after_epoch);
    check(after_epoch.calls == 1 &&
              after_epoch.pinned == Prefix{0, 1, 2, 3, 4, 8, 9, 10, 11, 12},
          "an epoch bump re-pins the whole active prefix");
    check(prefix == Prefix{5, 5, 0, 0}, "an epoch bump re-publishes the same prefix");

    // The bump is remembered: the next step at the new epoch only pins its tail.
    PinRecorder next;
    qsa_eager_pin_incremental_step(epoch, prefix, 8, table_rows, blocks_per_row, 6, passes, lanes,
                                   stride, next);
    check(next.pinned == Prefix{5, 13}, "after the epoch reset only the new tail is pinned");
}

void active_rows_grow_and_multi_pass() {
    constexpr std::uint64_t table_rows = 4, blocks_per_row = 8;
    std::uint64_t epoch = 0;
    Prefix prefix;

    // state1..2 residency: 2 lanes per pass are active.
    PinRecorder narrow;
    qsa_eager_pin_incremental_step(epoch, prefix, 0, table_rows, blocks_per_row, 5, 1, 2, 4,
                                   narrow);
    check(prefix == Prefix{5, 5, 0, 0}, "narrow residency publishes only lanes 0-1");

    // Full residency: lanes 2-3 become active at the same epoch and must pin their whole prefix.
    PinRecorder wide;
    qsa_eager_pin_incremental_step(epoch, prefix, 0, table_rows, blocks_per_row, 2, 1, 4, 4, wide);
    check(wide.pinned == Prefix{16, 17, 24, 25}, "newly active rows pin their visible prefix");
    check(prefix == Prefix{5, 5, 2, 2}, "newly active rows publish the shorter prefix");

    // Loop passes: pass p starts at row p * stride. Rows past table_rows are skipped defensively.
    std::uint64_t pass_epoch = 0;
    Prefix pass_prefix;
    PinRecorder pass_pins;
    qsa_eager_pin_incremental_step(pass_epoch, pass_prefix, 0, 6, blocks_per_row, 2, 2, 4, 4,
                                   pass_pins);
    check(pass_prefix == Prefix{2, 2, 2, 2, 2, 2}, "multi-pass prefix covers rows 0..5 only");
    check(pass_pins.pinned == Prefix{0, 1, 8, 9, 16, 17, 24, 25, 32, 33, 40, 41},
          "multi-pass pins each pass row's prefix and skips rows 6-7");
}

void pin_failure_keeps_the_prefix() {
    constexpr std::uint64_t table_rows = 4, blocks_per_row = 8;
    constexpr std::uint32_t passes = 1, lanes = 2, stride = 4;
    std::uint64_t epoch = 0;
    Prefix prefix;

    // A throwing batch must propagate and leave the active prefixes advancing nowhere.
    PinRecorder failing;
    failing.throw_now = true;
    bool threw = false;
    try {
        qsa_eager_pin_incremental_step(epoch, prefix, 0, table_rows, blocks_per_row, 3, passes,
                                       lanes, stride, failing);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    check(threw, "a pin batch failure propagates");
    check(prefix == Prefix{0, 0, 0, 0}, "a pin batch failure does not advance the prefix");

    PinRecorder retry;
    qsa_eager_pin_incremental_step(epoch, prefix, 0, table_rows, blocks_per_row, 3, passes, lanes,
                                   stride, retry);
    check(retry.pinned == Prefix{0, 1, 2, 8, 9, 10}, "the retry re-issues the same tail");
    check(prefix == Prefix{3, 3, 0, 0}, "the retry publishes the prefix only after success");

    // Failure while growing keeps the older (smaller) prefix, so the retry covers [old, visible).
    PinRecorder grow_fail;
    grow_fail.throw_now = true;
    threw = false;
    try {
        qsa_eager_pin_incremental_step(epoch, prefix, 0, table_rows, blocks_per_row, 5, passes,
                                       lanes, stride, grow_fail);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    check(threw, "a failing growth batch propagates");
    check(prefix == Prefix{3, 3, 0, 0}, "a failing growth batch keeps the old prefix");

    PinRecorder grow_retry;
    qsa_eager_pin_incremental_step(epoch, prefix, 0, table_rows, blocks_per_row, 5, passes, lanes,
                                   stride, grow_retry);
    check(grow_retry.pinned == Prefix{3, 4, 11, 12}, "the growth retry re-issues the old tail");
    check(prefix == Prefix{5, 5, 0, 0}, "the growth retry publishes the wider prefix");
}

void empty_geometry_is_inert() {
    std::uint64_t epoch = 0;
    Prefix prefix{9, 9}; // stale shape from an older geometry (not the real table_rows = 0)
    PinRecorder none;
    qsa_eager_pin_incremental_step(epoch, prefix, 0, 0, 8, 3, 1, 2, 4, none);
    check(none.calls == 0 && none.pinned.empty(), "an empty table pins nothing");
    check(prefix.empty(), "an empty table clears the stale prefix shape");
}

// task-98: partial-window incremental pin is safe under the tier mapping/eviction epoch.
void eviction_aware_incremental_pin() {
    constexpr std::uint64_t table_rows = 4, blocks_per_row = 8;
    constexpr std::uint32_t passes = 1, lanes = 2, stride = 4;
    int tier_a = 0, tier_b = 0;
    QsaEagerPinCache cache;
    std::uint64_t mapping_epoch = 1;
    const auto epoch_now = [&]() { return mapping_epoch; };
    const auto step = [&](EvictPinRecorder& rec, std::uint64_t window_epoch, std::uint64_t visible,
                          const void* tier, std::uint32_t lane_count = 2,
                          std::uint32_t max_conc = 4) {
        qsa_eager_pin_incremental_step(cache, tier, window_epoch, table_rows, blocks_per_row,
                                       visible, passes, lane_count, max_conc, rec, epoch_now);
    };

    EvictPinRecorder first;
    step(first, 7, 3, &tier_a);
    check(first.pinned == Prefix{0, 1, 2, 8, 9, 10} && cache.prefix == Prefix{3, 3, 0, 0},
          "evictable helper first step pins the full visible prefix");

    EvictPinRecorder grow;
    step(grow, 7, 5, &tier_a);
    check(grow.pinned == Prefix{3, 4, 11, 12} && cache.prefix == Prefix{5, 5, 0, 0},
          "partial window growth pins only the new tail while the mapping epoch is stable");

    // pin_blocks() evicts a victim while pinning the new tail: the epoch advances inside the
    // pin, so the helper must not publish the advances and clears the cached prefix.
    EvictPinRecorder evicting;
    evicting.mapping_epoch = &mapping_epoch;
    evicting.evict_now = true;
    step(evicting, 7, 6, &tier_a);
    check(evicting.pinned == Prefix{5, 13}, "the evicting step still pins the requested tail");
    check(cache.prefix == Prefix{0, 0, 0, 0} && cache.mapping_epoch == 2,
          "an eviction inside pin_blocks clears the prefix and records the new epoch");

    EvictPinRecorder full_repin;
    step(full_repin, 7, 6, &tier_a);
    check(full_repin.pinned ==
              Prefix{0, 1, 2, 3, 4, 5, 8, 9, 10, 11, 12, 13},
          "the step after an eviction re-pins the whole visible prefix");
    check(cache.prefix == Prefix{6, 6, 0, 0}, "the full re-pin republishes the prefix");

    // A mapping epoch bump from another row / a demand-path eviction between steps also forces
    // a full re-pin even though the visible prefix did not grow.
    ++mapping_epoch;
    EvictPinRecorder external_evict;
    step(external_evict, 7, 6, &tier_a);
    check(external_evict.pinned ==
              Prefix{0, 1, 2, 3, 4, 5, 8, 9, 10, 11, 12, 13},
          "an external mapping epoch bump forces a full re-pin");

    // Window epoch change (resize/drop_window_mappings) still resets the cursor.
    ++mapping_epoch;
    EvictPinRecorder window_bump;
    step(window_bump, 8, 6, &tier_a);
    check(window_bump.pinned.size() == 12, "a window epoch bump re-pins the full prefix");

    // A different tier object or a changed active-row geometry resets the cursor even at the same
    // epoch and visible prefix.
    EvictPinRecorder other_tier;
    step(other_tier, 8, 6, &tier_b);
    check(other_tier.pinned.size() == 12, "a different tier identity resets the cursor");
    EvictPinRecorder wider;
    step(wider, 8, 6, &tier_b, 4, stride);
    check(wider.pinned ==
              Prefix{0, 1, 2, 3, 4, 5, 8, 9, 10, 11, 12, 13, 16, 17, 18, 19, 20, 21, 24, 25, 26,
                     27, 28, 29},
          "newly active rows pin their full visible prefix after a geometry change");
    check(cache.prefix == Prefix{6, 6, 6, 6}, "the wider row geometry publishes the new prefix");

    // A throwing pin that also evicted: the exception propagates and the next step sees the
    // changed epoch and falls back to the full prefix.
    EvictPinRecorder failing;
    failing.mapping_epoch = &mapping_epoch;
    failing.evict_now = true;
    failing.throw_now = true;
    bool threw = false;
    try {
        step(failing, 8, 7, &tier_b, 4, stride);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    check(threw, "a throwing evicting pin propagates");
    EvictPinRecorder retry;
    step(retry, 8, 7, &tier_b, 4, stride);
    check(retry.pinned.size() == 4 * 7, "a throwing evicting pin retries as a full re-pin");
}

} // namespace

int main() {
    first_pin_growth_and_rollback();
    epoch_reset_re_pins_everything();
    active_rows_grow_and_multi_pass();
    pin_failure_keeps_the_prefix();
    empty_geometry_is_inert();
    eviction_aware_incremental_pin();
    if (failures == 0) {
        std::printf("QSA eager pin cursor: PASS\n");
        return 0;
    }
    std::fprintf(stderr, "QSA eager pin cursor: %d failure(s)\n", failures);
    return 1;
}
