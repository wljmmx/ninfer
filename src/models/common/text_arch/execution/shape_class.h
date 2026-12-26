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

// task40: one lane's claim on a merged prefill rectangle. `tokens` is the row width actually
// executed (after the prefill chunk, the DFlash2 per-row cap and the capture-frontier clamp);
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
// lane id breaks ties deterministically. Because a selected lane's remaining count drops by the
// row it just ran, the next pass prefers the lanes that were left out: with the DFlash2 row cap
// of 1024 only four rows fit a 4096-column rectangle, so lanes 4..7 of an 8-lane burst are served
// on the following pass instead of starving behind lanes 0..3.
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
                                              std::uint32_t row_cap) {
    PrefillMergeScan result{};
    if (row_cap == 0) { return result; }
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
            row_cap);
        if (tokens == 0) {
            if (lane.capture_frontier != 0) { result.single_lane_turn_needed = true; }
            continue;
        }
        if (result.count < out.size()) {
            out[result.count] = PrefillMergeCandidate{lane.lane, tokens, remaining};
        }
        ++result.count;
    }
    return result;
}

} // namespace ninfer::models::text_arch::execution
