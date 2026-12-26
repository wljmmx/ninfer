// Host-only table for the QSA host-tier demand query-window planner (task-41).
//
// One QSA layer owns one device slot pool shared by every table row - i.e. by every lane of a
// merged prefill. A resolver call only commits when the distinct union of the blocks it names
// fits that pool; otherwise it leaves the residency map untouched and qsa_layer halves the query
// window and retries. The same search ran from the operator ceiling in every indexed layer
// before this planner, so a C1..C8 long-context pass paid a run of overflowing resolves per
// layer. These cases pin the arithmetic and the cross-layer state machine without a GPU:
//   * the guaranteed-fit window (n_slots / (selected_blocks + 1)),
//   * the first pass of a geometry starts where it always did (operator ceiling x pass width),
//   * a window accepted in one layer is the next layer's start (no repeated probing),
//   * a narrower tail pass never shrinks the remembered window,
//   * a real overflow still halves, strictly, down to a single query,
//   * the geometry (slots / selection cap) change clears the memory,
//   * a merged C2..C8 pass uses one lane-sized window per layer, without per-lane re-probing.

#include "ops/softmax_attention/qsa/kv_stream_demand_plan.h"

#include <cstdint>
#include <cstdio>
#include <string>

using namespace ninfer::ops::detail::qsa;

namespace {

int failures = 0;

void check(bool condition, const std::string& label) {
    if (!condition) {
        std::fprintf(stderr, "qsa demand group plan: %s failed\n", label.c_str());
        ++failures;
    }
}

// Deterministic stand-in for the distinct union of `len` queries of one lane: each query names
// `cap` ids and `overlap_percent` of them are shared with the rest of the window, so the union
// grows sublinearly. 50% = the shape the measured halving probes saw at 16K slots (32-query
// windows fit); 0% = no overlap at all, the worst case a window can have.
std::int64_t union_blocks(std::int32_t cap, std::int32_t len, int overlap_percent) {
    const std::int64_t total = std::int64_t(cap) * len;
    return (total * (100 - overlap_percent)) / 100 + (total % 100 != 0 ? 1 : 0);
}

struct SimResult {
    int resolves   = 0;
    int overflows  = 0;
    int windows    = 0;
    int covered    = 0;
};

// One layer's demand pass over the rectangle's per-lane query extent `width`, driven exactly
// like qsa_layer.cpp's split loop: begin() picks the first window, an overflowing window halves
// through overflow(), an accepted full window is remembered through accepted().
SimResult simulate_layer(KvStreamDemandGroupSizer& sizer, const KvStreamDemandGroupConfig& config,
                         std::int32_t width, std::int32_t cap, int overlap_percent) {
    SimResult out;
    std::int32_t group = sizer.begin(config, width);
    check(group >= 1 && group <= width && group <= config.max_group,
          "begin window inside the pass and the operator ceiling");
    for (std::int32_t t0 = 0; t0 < width;) {
        const std::int32_t len = group < width - t0 ? group : width - t0;
        ++out.resolves;
        if (union_blocks(cap, len, overlap_percent) > config.n_slots) {
            ++out.overflows;
            const std::int32_t next = sizer.overflow(len, len == group);
            check(len == 1 ? next == 1 : (next >= 1 && next < len),
                  "overflow strictly shrinks a multi-query window");
            if (len == 1) break; // the caller throws at a single-query overflow
            group = next;
            continue;
        }
        if (len == group) sizer.accepted(group);
        ++out.windows;
        out.covered += len;
        t0 += len;
        check(group >= 1 && group <= width && group <= config.max_group,
              "accepted window inside the pass and the operator ceiling");
        check(out.resolves <= out.windows + 64, "the halving search terminates");
    }
    return out;
}

void per_query_cap_and_safe_group() {
    check(kv_stream_demand_per_query_cap(512) == 513, "cap is selection_blocks + tail block");
    check(kv_stream_demand_per_query_cap(0) == 1, "cap without a selection budget is one query");
    for (const std::int32_t slots : {4096, 8192, 16384, 32768}) {
        const KvStreamDemandGroupConfig config{slots, 512, 2048};
        const std::int32_t safe = kv_stream_demand_safe_group(config);
        check(safe == slots / 513, "safe group = n_slots / per-query cap");
        check(std::int64_t(safe) * 513 <= slots, "safe group cannot overflow by count alone");
        check(std::int64_t(safe + 1) * 513 > slots, "safe group is the largest guaranteed window");
    }
    check(kv_stream_demand_safe_group({0, 512, 2048}) == 0, "no pool, no guaranteed window");
    check(kv_stream_demand_safe_group({512, 512, 2048}) == 0, "one query may overflow a tiny pool");
}

void first_pass_starts_at_the_operator_ceiling_clamped_by_the_pass() {
    KvStreamDemandGroupSizer sizer; // no accepted window yet
    const KvStreamDemandGroupConfig config{16384, 512, 2048};
    check(sizer.begin(config, 1024) == 1024, "first pass: width below ceiling");
    check(sizer.begin(config, 8192) == 2048, "first pass: ceiling clamped by the width");
    check(sizer.begin(config, 16) == 16, "first pass: a short tail starts at the pass width");
    check(sizer.hint() == 0, "begin does not invent an accepted window");
}

void accepted_window_is_remembered_across_layers() {
    const KvStreamDemandGroupConfig config{16384, 512, 2048};
    KvStreamDemandGroupSizer sizer;
    const SimResult first = simulate_layer(sizer, config, 1024, 513, 50);
    check(first.covered == 1024, "first layer covers the whole width");
    check(first.overflows > 0, "50% overlap at 16K slots makes the first layer probe");
    check(sizer.hint() > 0 && sizer.hint() <= 1024, "first layer leaves an accepted window");
    const std::int32_t hint = sizer.hint();
    const SimResult second = simulate_layer(sizer, config, 1024, 513, 50);
    check(second.covered == 1024, "second layer covers the whole width");
    check(second.overflows == 0, "second layer starts at the accepted window: no probe");
    check(second.resolves == second.windows, "second layer only resolves accepted windows");
    check(second.windows == first.windows, "same window count across layers");
    check(sizer.begin(config, 1024) == hint, "begin returns the accepted window");
    check(second.resolves < first.resolves, "remembering the window removes the probes");
}

void narrow_tail_does_not_shrink_the_window() {
    const KvStreamDemandGroupConfig config{16384, 512, 2048};
    KvStreamDemandGroupSizer sizer;
    (void)simulate_layer(sizer, config, 1024, 513, 50);
    const std::int32_t wide = sizer.hint();
    const SimResult tail = simulate_layer(sizer, config, 8, 513, 50);
    check(tail.covered == 8 && tail.overflows == 0, "narrow tail still completes");
    check(sizer.hint() == wide, "a narrow tail pass does not lower the remembered window");
    check(sizer.begin(config, 1024) == wide, "next wide pass starts at the remembered window");
    // The caller passes full_window=false for a tail shorter than the remembered size: even an
    // overflow there must leave the next layer's window alone.
    const std::int32_t tail_next = sizer.overflow(8, false);
    check(tail_next == 4, "a short tail overflow still retries smaller for this pass");
    check(sizer.hint() == wide, "a short tail overflow does not lower the remembered window");
}

void an_overflow_still_halves_and_is_remembered() {
    const KvStreamDemandGroupConfig config{16384, 512, 2048};
    KvStreamDemandGroupSizer sizer;
    (void)simulate_layer(sizer, config, 1024, 513, 50); // learns a window by overlap
    const std::int32_t learned = sizer.hint();
    check(learned > 1, "overlap model learns a multi-query window");
    // Next layer's selection has no overlap at all: the remembered window now overflows.
    const SimResult no_overlap = simulate_layer(sizer, config, 1024, 513, 0);
    check(no_overlap.covered == 1024, "no-overlap layer still covers the whole width");
    check(no_overlap.overflows > 0, "a stale remembered window is retried downward");
    check(sizer.hint() < learned, "the overflow lowers the remembered window");
    const SimResult next = simulate_layer(sizer, config, 1024, 513, 0);
    check(next.overflows == 0, "the lowered window is used without probing next layer");
    check(next.covered == 1024, "lowered window still covers the width");
    KvStreamDemandGroupSizer single;
    const KvStreamDemandGroupConfig tiny{8192, 512, 2048};
    check(single.overflow(1) == 1, "a single-query overflow does not loop forever");
    (void)tiny;
}

void geometry_change_clears_the_memory() {
    KvStreamDemandGroupSizer sizer;
    (void)simulate_layer(sizer, {16384, 512, 2048}, 1024, 513, 50);
    check(sizer.hint() > 0, "a window was remembered");
    const std::int32_t slots_changed = sizer.begin({8192, 512, 2048}, 1024);
    check(slots_changed == 1024, "a slot-count change starts the search over");
    check(sizer.hint() == 0, "a slot-count change forgets the old window");
    (void)simulate_layer(sizer, {8192, 512, 2048}, 1024, 513, 50);
    check(sizer.hint() > 0, "new geometry remembers its own window");
    const std::int32_t cap_changed = sizer.begin({8192, 256, 2048}, 1024);
    check(cap_changed == 1024, "a selection-cap change starts the search over");
    KvStreamDemandGroupSizer low_ceiling;
    (void)low_ceiling.begin({16384, 512, 2048}, 1024);
    low_ceiling.accepted(32);
    check(low_ceiling.hint() == 32, "ceiling test starts from an accepted 32-query window");
    check(low_ceiling.begin({16384, 512, 16}, 1024) == 16,
          "the operator ceiling clamps the remembered window");
}

// Merged prefill, C1..C8: the engine's merged rectangle budget is 4096 columns, so a C8 pass is
// 8 lanes x 512 columns at most and a C4 pass 4 x 1024. Every table row shares one slot pool,
// so one lane-sized window serves the pass; the lane loop only multiplies the accepted windows.
void merged_lanes_share_one_geometry_without_reprobing() {
    for (int batch = 1; batch <= 8; ++batch) {
        const std::int32_t width = 4096 / batch;
        for (const std::int32_t slots : {8192, 16384, 32768}) {
            const KvStreamDemandGroupConfig config{slots, 512, 2048};
            KvStreamDemandGroupSizer sizer;
            const SimResult first = simulate_layer(sizer, config, width, 513, 50);
            const std::int32_t accepted = sizer.hint();
            check(first.covered == width, "merged first layer covers every column");
            check(accepted >= 1 && accepted <= width, "merged window is lane-sized");
            const SimResult second = simulate_layer(sizer, config, width, 513, 50);
            check(second.overflows == 0, "merged layer 2..N has no probing per lane");
            check(second.resolves == second.windows, "merged layer 2..N resolves accepted windows");
            check(second.windows == first.windows, "merged windows repeat across layers");
            // The lane loop multiplies the accepted windows: one resolve per (lane, window).
            check(std::int64_t(batch) * second.windows > 0 &&
                      std::int64_t(batch) * second.windows <= std::int64_t(batch) * width,
                  "merged C2..C8 coverage is finite");
        }
    }
    // The C8 default at the 262k ceiling: 8 rows make n_blocks cross the large-geometry cap, so
    // the live auto policy is 32768 slots / 32768 blocks of pinned window. A 512-column lane
    // window must finish within a bounded number of accepted windows.
    KvStreamDemandGroupSizer c8;
    const KvStreamDemandGroupConfig c8_config{32768, 512, 2048};
    const SimResult c8_first = simulate_layer(c8, c8_config, 512, 513, 50);
    check(c8_first.covered == 512, "C8 512-column lane window completes");
    check(c8_first.windows >= 1 && c8_first.windows <= 64, "C8 window count is bounded");
    const SimResult c8_second = simulate_layer(c8, c8_config, 512, 513, 50);
    check(c8_second.overflows == 0 && c8_second.covered == 512,
          "C8 second layer uses the accepted window");
}

} // namespace

int main() {
    per_query_cap_and_safe_group();
    first_pass_starts_at_the_operator_ceiling_clamped_by_the_pass();
    accepted_window_is_remembered_across_layers();
    narrow_tail_does_not_shrink_the_window();
    an_overflow_still_halves_and_is_remembered();
    geometry_change_clears_the_memory();
    merged_lanes_share_one_geometry_without_reprobing();
    std::printf("%s qsa_demand_group_plan (%d failures)\n", failures == 0 ? "OK" : "FAIL",
                failures);
    return failures == 0 ? 0 : 1;
}
