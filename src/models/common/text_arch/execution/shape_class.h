#pragma once

// port (sm_89): S0's first step - the shape classes in one place, so "how wide is a batch" has a
// single answer instead of being re-derived at every call site.
//
// The plan's rule (1b, ????): a kernel's grid may only change with the class, and the class set
// must be small and closed. ragged batches are absorbed by rounding a width UP to its class and
// padding the extra lanes with zero-weight scratch rows, never by letting an arbitrary width reach
// the kernels.
//
// The decode classes are the lane counts a batch may take; the prefill classes are the chunk widths
// the engine actually asks for. 8192 is deliberately absent: it measured 28% slower than 4096 at the
// same prompt (1x.4j), and a class that loses is a class that should not exist.
//
// Nothing here decides memory: the per-class workspace cap is measured at startup and printed as
// "[shape] class width=... bytes=..." (286f6eae). This header only fixes which widths those are.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>

#include "ninfer/types.h"

namespace ninfer::models::text_arch::execution {

inline constexpr std::int32_t kDecodeShapeClasses[] = {1, 2, 4, 8};
// Q67/S1: the prefill ladder starts at 16, not at 128. A batch of queued prompts has to be padded up
// to a class, and the old set - {1024, 2048, 4096} - turned four 26-token prompts into a 1024-row
// pass, which the measurements say is slower than running them one by one (5.1 s against 4.9 s).
// 16 is the floor because an sm_89 MMA tile is 16 rows (m16n8k16): a narrower class would still
// issue a 16-row tile, so 8 and below buy nothing. 1 is deliberately absent - the single-request path
// must stay bit-identical, and that is decode_class_for(1)'s job, not this ladder's.
inline constexpr std::int32_t kPrefillShapeClasses[] = {16,  32,  64,   128,  256,
                                                        512, 1024, 2048, 4096};

// Smallest class that can hold `width`, or `width` itself when it is already a class. A width above
// the largest class is returned unchanged: the caller has to either split it or raise the class set,
// and silently clamping it would be the "sizes are not quotas" mistake in a new place.
constexpr std::int32_t decode_class_for(std::int32_t width) {
    for (const auto candidate : kDecodeShapeClasses) {
        if (width <= candidate) { return candidate; }
    }
    return width;
}

constexpr std::int32_t prefill_class_for(std::int32_t width) {
    for (const auto candidate : kPrefillShapeClasses) {
        if (width <= candidate) { return candidate; }
    }
    return width;
}

// The merged prefill rectangle is row-major (batch-major): row b's token at width index t lives
// in flat column b*width + t of the [hidden, width*batch] tensor. Every batched kernel the pass
// feeds already addresses the rectangle this way - the wide attention kernel strides positions by
// `batch * width` (batch_wide_mma.cuh), the GDN projected conv walks column `batch*width + token`
// (gdn_projected_conv.cu), and the delta net's record access maps the same - so the fill
// (program/prefill.cpp) and the tail-column read (execution::prefill_batch) must agree on exactly
// this mapping too. The fill used to write width-major columns (t*batch + b), a layout no kernel
// in the pass can read: it was never exposed because the pass refused every rectangle before the
// layers ran (the GDN kernel-domain gates).
constexpr std::int32_t prefill_batch_flat_column(std::int32_t width_index, std::int32_t row,
                                                 std::int32_t width) {
    return row * width + width_index;
}

static_assert(prefill_batch_flat_column(0, 0, 2) == 0);
static_assert(prefill_batch_flat_column(0, 1, 2) == 2);
static_assert(prefill_batch_flat_column(1, 0, 2) == 1);
static_assert(prefill_batch_flat_column(5, 0, 2) == 5);
static_assert(prefill_batch_flat_column(7, 1, 2) == 9);
static_assert(prefill_batch_flat_column(8, 1, 2) == 10);

// A single lane must stay a class of its own: the whole point of keeping batches out of the k=1 path
// is that the untuned single-request path is bit-identical to what shipped.
static_assert(decode_class_for(1) == 1);
static_assert(decode_class_for(3) == 4);
static_assert(prefill_class_for(1024) == 1024);
static_assert(prefill_class_for(1025) == 2048);
static_assert(prefill_class_for(5000) == 5000);
// The small end of the ladder, pinned one boundary at a time: these are the widths a merged prefill
// will actually ask for, and an off-by-one here is a 2x pass for nothing.
static_assert(prefill_class_for(1) == 16);
static_assert(prefill_class_for(16) == 16);
static_assert(prefill_class_for(17) == 32);
static_assert(prefill_class_for(64) == 64);
static_assert(prefill_class_for(65) == 128);
static_assert(prefill_class_for(104) == 128);
static_assert(prefill_class_for(256) == 256);
static_assert(prefill_class_for(500) == 512);

// Q67/S1: is a merged prefill actually cheaper than running the queued prompts one by one?
//
// The executed shape is a RECTANGLE, not a concatenation: the batch runs `class(max remaining)` columns
// wide by `lanes` rows, so the work is class(max) * lanes and the short lanes are padded. That is also
// the constraint that decides how many lanes can go together - the rectangle has to stay inside the
// prefill workspace class, and 4096 columns is the largest one.
//
// Two measured constants price it: ~1200 ms before a pass is useful (state setup plus expert fill),
// then ~12 ms per row at small widths (26 tokens = 1232 ms, 74 = 2245, 138 = 2596 on the 4090; the
// marginal drops to ~2 ms above ~490, which keeps this model conservative exactly where it matters).
// Measured on this box (RTX 4090, dense 27B v3 artifact, chunk 1024, --spec none), one lane:
//   4,054-token prompt  2.8 s   (1.4-1.7k tok/s)
//      67-token prompt  0.5 s   (107-155 tok/s - the fixed sweep dominates)
// Solving those two points gives roughly 460 ms fixed + 0.58 ms/token. The defaults used to be
// 1200 ms + 12 ms/token, which priced a 4k prompt at 49 s instead of 2.6 s: every merge looked
// free, so the decision could not be trusted on either side.
struct PrefillCostModel {
    double fixed_ms     = 460.0;
    double per_token_ms = 0.58;
};

struct PrefillBatchFit {
    std::int32_t width   = 0;  // class width (columns per lane); 0 means "do not merge"
    std::size_t lanes    = 0;  // how many of the leading lanes fit that width
    std::uint32_t columns = 0; // width * lanes: what the workspace has to hold
    double merged_ms     = 0.0;
    double separate_ms   = 0.0;
};

// Takes the longest prefix whose padded rectangle still fits the largest class, and picks the prefix
// that costs least. One lane is never a merge: that is the single-request path, which stays
// byte-identical by taking its exact width.
constexpr PrefillBatchFit prefill_batch_fit(std::span<const std::uint32_t> remaining,
                                            const PrefillCostModel model = {},
                                            std::int32_t columns_cap = kPrefillShapeClasses[
                                                std::size(kPrefillShapeClasses) - 1]) {
    PrefillBatchFit best{};
    double separate      = 0.0;
    std::uint32_t widest = 0;
    for (std::size_t i = 0; i < remaining.size(); ++i) {
        separate += model.fixed_ms + static_cast<double>(remaining[i]) * model.per_token_ms;
        if (remaining[i] > widest) { widest = remaining[i]; }
        if (i == 0) { continue; }
        const std::int32_t width = prefill_class_for(static_cast<std::int32_t>(widest));
        const std::uint64_t columns =
            static_cast<std::uint64_t>(width) * static_cast<std::uint64_t>(i + 1);
        // The rectangle has to fit whatever the workspace plan holds: the largest class by default,
        // or the chunk width a caller passes in. A shorter prefix might fit, so stop rather than skip
        // ahead to lanes that would be even wider.
        if (columns > static_cast<std::uint64_t>(columns_cap)) { break; }
        const double merged = model.fixed_ms + static_cast<double>(columns) * model.per_token_ms;
        if (merged >= separate) { continue; }
        best.width       = width;
        best.lanes       = i + 1;
        best.columns     = static_cast<std::uint32_t>(columns);
        best.merged_ms   = merged;
        best.separate_ms = separate;
    }
    return best;
}

// task40: one lane's claim on a merged prefill rectangle. `tokens` is the row count actually
// executed (after the adaptive per-row width, the prefill chunk and the capture-frontier clamp);
// `remaining` is the prompt work the lane still owes and is only the fairness key below.
struct PrefillMergeCandidate {
    std::uint32_t lane      = 0;
    std::uint32_t tokens    = 0;
    std::uint32_t remaining = 0;
};

// task40: the facts about one prefilling lane the merge scan reads. `capture_frontier` is the
// next capture group's frontier, 0 when no capture sits ahead. `capture_pending` is a capture
// transaction in flight (the lane is paused, not refused); `narrow_path` is a single-lane-only
// prefill (a Vision session, an MTP bridge or the MTP proposal head).
struct PrefillMergeLane {
    std::uint32_t lane             = 0;
    std::uint32_t cursor           = 0;
    std::uint32_t prompt_tokens    = 0;
    std::uint32_t capture_frontier = 0;
    bool capture_pending           = false;
    bool narrow_path               = false;
    bool kv                        = true;
};

struct PrefillMergeScan {
    std::size_t count                   = 0;
    bool single_lane_turn_needed        = false;
};

// task40: order merge candidates for the next rectangle. The largest remaining prompt goes first
// (longest-remaining-first is the usual LPT order for the makespan of a queued batch), and the
// lane id breaks ties deterministically. task46's adaptive width normally carries every eligible
// lane in the rectangle (8x512 at 4096 columns), so the order mostly decides which prefix the fit
// prices when it cannot take the whole set: the lanes that were left out keep their remaining
// work and are the largest the next pass, so no lane starves behind a fixed lane-order prefix.
constexpr void prefill_merge_priority_order(std::span<PrefillMergeCandidate> candidates) {
    for (std::size_t i = 1; i < candidates.size(); ++i) {
        const PrefillMergeCandidate value = candidates[i];
        std::size_t at = i;
        while (at > 0 &&
               (candidates[at - 1].remaining < value.remaining ||
                (candidates[at - 1].remaining == value.remaining &&
                 candidates[at - 1].lane > value.lane))) {
            candidates[at] = candidates[at - 1];
            --at;
        }
        candidates[at] = value;
    }
}

// task46: the widest rectangle class that `lanes` rows can use inside the column budget.
// For 2..4 eligible lanes: the largest prefill class W with W * lanes <= columns_cap and
// W <= max_width (the backend ceiling), 0 when not even the smallest class fits. This replaces
// the fixed DFlash2 1024-column row cap of task143: that cap was a workspace-budget choice (the
// transient [feature,width,batch] tap plane was not budgeted yet), later commits reserve the
// plane for the full prefill_chunk columns (startup.cpp dflash_prefill_features), and
// prefill_batch() itself only requires width*batch <= prefill_chunk. So 2 lanes get 2048 columns
// each (4096 columns total), 3..4 get 1024; task48 measured those shapes PASS (2x2048 hash equal,
// +1%). The pack drafter's 2064-slot ring still covers a 2048-wide context (the context() call
// keeps every row when n <= kRing) and all batch ops admit batch <= 8.
//
// task49: five or more eligible lanes go BACK to the 1024-column row cap. task48 measured the C8
// 8x512 adaptive rectangle worse than the task40 4x1024 rotation (246.36 s / 3215 tok/s vs
// 230.31 s / 3439, TTFT spread 69 s, and the measured throughput gate blocked/churned on it), so
// the predicted "better by columns" did not hold on the 8-lane host-heavy path. With the 1024
// cap, prefill_batch_fit() takes the largest prefix of 1024-wide rows that fits the columns
// (four at chunk 4096, two at chunk 2048) and the task40 remaining-order priority rotates which
// lanes those are - the fair C8 rotation. No 8x512 rectangle is produced any more.
constexpr std::uint32_t prefill_merge_width_for_lanes(
    std::size_t lanes, std::uint32_t columns_cap,
    std::uint32_t max_width = static_cast<std::uint32_t>(
        kPrefillShapeClasses[std::size(kPrefillShapeClasses) - 1])) {
    if (lanes == 0 || columns_cap == 0 || max_width == 0) { return 0; }
    if (lanes >= 5) {
        std::uint32_t width = 0;
        for (const auto candidate : kPrefillShapeClasses) {
            const auto value = static_cast<std::uint32_t>(candidate);
            if (value > max_width || value > 1024U) { break; }
            width = value;
        }
        return width;
    }
    const std::uint32_t per_row =
        columns_cap / static_cast<std::uint32_t>(lanes);
    std::uint32_t width = 0;
    for (const auto candidate : kPrefillShapeClasses) {
        const auto value = static_cast<std::uint32_t>(candidate);
        if (value > per_row || value > max_width) { break; }
        width = value;
    }
    return width;
}

// task40: the row a lane can offer a merged pass this turn, or 0 when it cannot join one.
// A capture frontier inside the prompt cannot be expressed by the rectangle - the capture
// bookkeeping (reservation, start_capture, the carrier at commit) is a single-lane handoff - so
// the row ends one token in front of the frontier and the normal single-lane turn takes exactly
// that one step into the capture. A frontier exactly at the prompt end is fine: the merged commit
// already marks the prompt-frontier capture carrier. A frontier that is already behind the cursor
// or beyond the prompt is not a merge candidate either.
constexpr std::uint32_t prefill_merge_row_tokens(std::uint32_t remaining, std::uint32_t cursor,
                                                 std::uint32_t prompt_tokens,
                                                 std::uint32_t capture_frontier,
                                                 std::uint32_t prefill_chunk,
                                                 std::uint32_t row_cap) {
    if (remaining == 0 || prefill_chunk == 0 || row_cap == 0) { return 0; }
    std::uint32_t tokens = std::min(prefill_chunk, std::min(remaining, row_cap));
    if (capture_frontier != 0) {
        if (capture_frontier < prompt_tokens) {
            if (capture_frontier <= cursor) { return 0; }
            const std::uint32_t before = capture_frontier - cursor - 1U;
            if (before == 0) { return 0; }
            tokens = std::min(tokens, before);
        } else if (capture_frontier != prompt_tokens) {
            return 0;
        }
    }
    return tokens;
}

// task40: one pass over every lane with prefill work. A lane that cannot be a merged row is
// skipped, never a reason to drop the other lanes' rows: the old scan returned 0 for the whole
// set on the first capture_pending / Vision / MTP-bridge lane, which turned the controller's
// merge off (queued = 0) while every lane still prefilled single-lane.
//
// `single_lane_turn_needed` records that some lane can only advance on the single-lane path
// (a capture-frontier step, a Vision session, an MTP bridge/head). The merged executor declines
// the rectangle while it is set so the engine's single-lane dispatch runs; without that, a good
// fit among the remaining lanes would keep the merged path selected on every pass and the
// single-lane-only lane would starve.
constexpr PrefillMergeScan prefill_merge_scan(std::span<const PrefillMergeLane> lanes,
                                              std::span<PrefillMergeCandidate> out,
                                              std::uint32_t prefill_chunk,
                                              std::uint32_t columns_cap,
                                              std::uint32_t max_width = static_cast<std::uint32_t>(
                                                  kPrefillShapeClasses[std::size(kPrefillShapeClasses) - 1])) {
    PrefillMergeScan result{};
    if (max_width == 0) { return result; }
    for (const auto& lane : lanes) {
        const std::uint32_t remaining =
            lane.prompt_tokens > lane.cursor ? lane.prompt_tokens - lane.cursor : 0U;
        if (remaining == 0) { continue; }
        // A capture transaction owns the lane's state and KV for its duration. It finishes on
        // its own; the lane is not a row, but it is not a reason to refuse the other lanes.
        if (lane.capture_pending) { continue; }
        if (lane.narrow_path) {
            result.single_lane_turn_needed = true;
            continue;
        }
        if (!lane.kv) { continue; }
        const std::uint32_t tokens = prefill_merge_row_tokens(
            remaining, lane.cursor, lane.prompt_tokens, lane.capture_frontier, prefill_chunk,
            max_width);
        if (tokens == 0) {
            if (lane.capture_frontier != 0) { result.single_lane_turn_needed = true; }
            continue;
        }
        if (result.count < out.size()) {
            out[result.count] = PrefillMergeCandidate{lane.lane, tokens, remaining};
        }
        ++result.count;
    }
    // task46: the width depends on how many rows the pass carries. Clip every row to the largest
    // class whose k rows fit the column budget (capped at the largest ladder class so the engine's
    // prefill_batch_fit() - which uses that default cap - prices the same rectangle); the
    // remaining/frontier clamp above may already have made a row shorter, and prefill_batch_fit()
    // then prices the class of the widest actual row count (a shorter row just pads less).
    const std::uint32_t cap = std::min(
        columns_cap,
        static_cast<std::uint32_t>(kPrefillShapeClasses[std::size(kPrefillShapeClasses) - 1]));
    std::uint32_t width = prefill_merge_width_for_lanes(result.count, cap, max_width);
    if (width == 0) {
        result.count = 0;
        return result;
    }
    if (result.count >= 2) {
        // task46 backoff: the widest rectangle is the requested shape, but a short companion lane
        // can make it price worse than the rows apart (the old fixed 1024-column cap kept those
        // pairs mergeable). If the wider class is not accepted by prefill_batch_fit(), fall back
        // to the known-safe 1024-column shape and price that; if it is not accepted either, keep
        // the widest clip so the engine's fit reports "no fit" exactly as before.
        // The acceptance prices the rows in the same priority order the engine and the executor
        // will use (longest remaining first), not the scan's lane order.
        std::array<PrefillMergeCandidate, kMaximumConcurrency> ordered{};
        for (std::size_t i = 0; i < result.count && i < ordered.size(); ++i) {
            ordered[i] = out[i];
        }
        prefill_merge_priority_order(std::span<PrefillMergeCandidate>(ordered.data(), result.count));
        std::array<std::uint32_t, kMaximumConcurrency> priced{};
        const std::uint32_t widest = width;
        std::uint32_t chosen = 0;
        for (;;) {
            for (std::size_t i = 0; i < result.count; ++i) {
                priced[i] = std::min(ordered[i].tokens, width);
            }
            const auto fit = prefill_batch_fit(
                std::span<const std::uint32_t>(priced.data(), result.count), {},
                static_cast<std::int32_t>(cap));
            if (fit.lanes >= 2 && fit.width > 0) {
                chosen = width;
                break;
            }
            if (width <= 1024) { break; }
            width = 1024;
        }
        width = chosen != 0 ? chosen : widest;
    }
    for (std::size_t i = 0; i < result.count && i < out.size(); ++i) {
        out[i].tokens = std::min(out[i].tokens, width);
    }
    return result;
}

} // namespace ninfer::models::text_arch::execution
