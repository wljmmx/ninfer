// Q67/S1: the prefill class ladder and the merge decision.
//
// These are the arithmetic the batch container will run on: which class a set of queued prompts is
// padded up to, and whether padding them up at all is cheaper than running them one at a time. The
// numbers come from the 4090 measurements in the plan (26 tok = 1232 ms, 74 = 2245, 138 = 2596,
// 970 = 5131), so a test that disagrees with them is a test that would have shipped the losing
// 1024-wide merge.

#include "models/common/text_arch/execution/shape_class.h"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <span>

namespace execution = ninfer::models::text_arch::execution;

namespace {

int failures = 0;

void check(bool condition, const char* what) {
    if (condition) { return; }
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++failures;
}

void check_equal(std::uint64_t actual, std::uint64_t expected, const char* what) {
    if (actual == expected) { return; }
    std::fprintf(stderr, "FAIL: %s (got %llu, want %llu)\n", what,
                 static_cast<unsigned long long>(actual),
                 static_cast<unsigned long long>(expected));
    ++failures;
}

template <std::size_t N>
execution::PrefillBatchFit fit(const std::array<std::uint32_t, N>& remaining) {
    return execution::prefill_batch_fit(std::span<const std::uint32_t>(remaining.data(), N));
}

} // namespace

int main() {
    // The ladder itself: 16 is the floor (an sm_89 MMA tile is 16 rows), 1 is not in this set
    // because the single-request path is pinned by decode_class_for(1), not by padding.
    check_equal(execution::prefill_class_for(1), 16, "a one-token width still rounds to 16");
    check_equal(execution::prefill_class_for(16), 16, "16 is a class");
    check_equal(execution::prefill_class_for(17), 32, "17 rounds up to 32");
    check_equal(execution::prefill_class_for(104), 128, "104 rounds up to 128");
    check_equal(execution::prefill_class_for(5000), 5000, "above the ladder the width is unchanged");

    // Four short prompts: this is the case the old {1024,2048,4096} set turned into a 1024-row pass.
    {
        const auto result = fit(std::array<std::uint32_t, 4>{26, 26, 26, 26});
        check_equal(static_cast<std::uint64_t>(result.width), 32, "4x26 merges at 32 columns wide");
        check_equal(result.lanes, 4, "4x26 takes all four lanes");
        check(result.merged_ms < result.separate_ms, "4x26: merging is cheaper");
    }

    // Two one-token prompts: padding is 16x the useful width and still wins, because a pass costs
    // about a second before any row is useful. A padding-ratio rule would have refused this.
    {
        const auto result = fit(std::array<std::uint32_t, 2>{1, 1});
        check_equal(static_cast<std::uint64_t>(result.width), 16, "1+1 merges at 16");
        check_equal(result.lanes, 2, "1+1 takes both lanes");
    }

    // Two long prompts do not fit one class usefully: 1200 tokens would be padded to 2048, which
    // costs more than running both.
    {
        const auto result = fit(std::array<std::uint32_t, 2>{600, 600});
        check_equal(static_cast<std::uint64_t>(result.width), 0, "2x600 does not merge");
        check_equal(result.lanes, 0, "2x600 keeps the single path");
    }

    // Five 1000-token prompts: only the first four fit under 4096, and that prefix wins.
    {
        const auto result = fit(std::array<std::uint32_t, 5>{1000, 1000, 1000, 1000, 1000});
        check_equal(static_cast<std::uint64_t>(result.width), 1024, "4x1000 merges at 1024 columns wide");
        check_equal(result.lanes, 4, "4x1000 stops where the class stops");
    }

    // A prompt wider than the largest class is not merged at all; the caller splits it.
    {
        const auto result = fit(std::array<std::uint32_t, 1>{5000});
        check_equal(static_cast<std::uint64_t>(result.width), 0, "a 5000-token prompt does not merge");
        check_equal(result.lanes, 0, "a 5000-token prompt keeps its own pass");
    }

    // Eight one-chunk prompts: the case the plan quotes as 3.5x.
    {
        const auto result = fit(std::array<std::uint32_t, 8>{128, 128, 128, 128, 128, 128, 128, 128});
        check_equal(static_cast<std::uint64_t>(result.width), 128, "8x128 merges at 128 columns wide");
        check_equal(result.lanes, 8, "8x128 takes all eight lanes");
        // Conservative on purpose: the model charges 12 ms for every padded row, while the measured
        // marginal at ~1000 rows is ~2 ms, so the real ratio is 3.5x (18 s against 5.1 s) and the
        // model only promises 1.6x. A model that errs this way never merges a batch that would lose.
        check(result.separate_ms / result.merged_ms > 1.5, "8x128: merging wins by at least 1.5x");
    }

    // Whatever the mixture, a merged width is always a class and always covers the lanes it names.
    {
        const auto result = fit(std::array<std::uint32_t, 3>{37, 41, 5});
        check_equal(static_cast<std::uint64_t>(result.width), 64, "37+41+5 merges at 64 columns wide");
        check_equal(result.lanes, 3, "37+41+5 takes three lanes");
    }

    // The row-major rectangle the merged pass fills and reads: row b's token at width index t
    // is flat column b*width + t, and the fill and the tail-column read share this one mapping.
    // This is the layout every batched kernel in the pass already addresses (attention positions
    // stride by batch*width, the GDN conv walks batch*width + token, the delta net's record
    // mapping is the same); the fill used to write width-major columns instead, which no kernel
    // in the pass can read, and stayed unexposed only because the pass refused every rectangle
    // before the layers ran.
    for (std::int32_t batch = 1; batch <= 8; ++batch) {
        for (std::int32_t row = 0; row < batch; ++row) {
            for (std::int32_t t = 0; t < 16; ++t) {
                const auto flat = execution::prefill_batch_flat_column(t, row, 16);
                check_equal(static_cast<std::uint64_t>(flat),
                            static_cast<std::uint64_t>(row) * 16 + static_cast<std::uint64_t>(t),
                            "row-major flat column");
                check(flat < 16 * batch, "flat column stays inside the 16-wide rectangle");
            }
        }
    }

    // task46: the adaptive per-row width from the eligible row count: the largest prefill class
    // whose k rows fit the column budget (4096). 2 -> 2048, 3/4 -> 1024, 5..8 -> 512.
    {
        using execution::prefill_merge_width_for_lanes;
        check_equal(prefill_merge_width_for_lanes(2, 4096), 2048, "2 lanes -> 2048 columns each");
        check_equal(prefill_merge_width_for_lanes(3, 4096), 1024, "3 lanes -> 1024 columns each");
        check_equal(prefill_merge_width_for_lanes(4, 4096), 1024, "4 lanes -> 1024 columns each");
        check_equal(prefill_merge_width_for_lanes(5, 4096), 512, "5 lanes -> 512 columns each");
        check_equal(prefill_merge_width_for_lanes(6, 4096), 512, "6 lanes -> 512 columns each");
        check_equal(prefill_merge_width_for_lanes(7, 4096), 512, "7 lanes -> 512 columns each");
        check_equal(prefill_merge_width_for_lanes(8, 4096), 512, "8 lanes -> 512 columns each");
        check_equal(prefill_merge_width_for_lanes(2, 2048), 1024, "chunk 2048: 2 lanes -> 1024");
        check_equal(prefill_merge_width_for_lanes(4, 2048), 512, "chunk 2048: 4 lanes -> 512");
        check_equal(prefill_merge_width_for_lanes(8, 2048), 256, "chunk 2048: 8 lanes -> 256");
        check_equal(prefill_merge_width_for_lanes(2, 4096, 1024), 1024,
                    "a backend ceiling caps the width");
        check_equal(prefill_merge_width_for_lanes(2, 4096, 0), 0, "ceiling 0: no merged width");
        check_equal(prefill_merge_width_for_lanes(0, 4096), 0, "no lanes: no merged width");
        check_equal(prefill_merge_width_for_lanes(2, 16), 0, "too few columns: no class fits");
    }

    // task40: the row count of one merge candidate: the prefill chunk and the explicit row cap
    // bound it, and a capture frontier inside the prompt keeps one token for the single-lane
    // capture step, while a frontier exactly at the prompt end is expressible in the merged commit.
    {
        check_equal(execution::prefill_merge_row_tokens(5000, 0, 5000, 0, 4096, 1024), 1024,
                    "row cap 1024 bounds the row");
        check_equal(execution::prefill_merge_row_tokens(5000, 0, 5000, 0, 2048, 1024), 1024,
                    "the chunk also bounds the row");
        check_equal(execution::prefill_merge_row_tokens(27, 0, 27, 0, 4096, 1024), 27,
                    "a short prompt keeps its exact width");
        check_equal(execution::prefill_merge_row_tokens(5000, 54272, 200000, 55296, 4096, 1024),
                    1023, "capture frontier clamps the row to frontier-cursor-1");
        check_equal(execution::prefill_merge_row_tokens(200000 - 55295, 55295, 200000, 55296,
                                                        4096, 1024),
                    0, "one token before the frontier the lane is not a merge row");
        check_equal(execution::prefill_merge_row_tokens(200000, 0, 200000, 200000, 4096, 1024),
                    1024, "a prompt-frontier capture is expressible in the merged commit");
        check_equal(execution::prefill_merge_row_tokens(200000, 0, 200000, 200001, 4096, 1024),
                    0, "a frontier beyond the prompt is not mergeable");
        check_equal(execution::prefill_merge_row_tokens(200000, 0, 200000, 0, 4096, 0), 0,
                    "row_cap 0 means the backend has no merged sink");
    }

    // task40: the scan skips lanes that cannot be a merged row instead of zeroing the others,
    // and reports when a lane needs the single-lane turn (a capture-frontier step, a Vision
    // session or an MTP bridge/head). A capture transaction in flight does not: it finishes on
    // its own while the other lanes keep merging. task46: the scanned rows are clipped to the
    // adaptive width for the eligible row count.
    {
        const auto lane = [](std::uint32_t id, std::uint32_t cursor, std::uint32_t prompt) {
            execution::PrefillMergeLane l;
            l.lane = id;
            l.cursor = cursor;
            l.prompt_tokens = prompt;
            return l;
        };
        std::array<execution::PrefillMergeLane, 4> lanes{
            lane(0, 0, 8000), lane(1, 0, 8000), lane(2, 0, 8000), lane(3, 0, 8000)};
        std::array<execution::PrefillMergeCandidate, 8> out{};

        auto scan = execution::prefill_merge_scan(lanes, out, 4096, 4096);
        check_equal(scan.count, 4, "four eligible lanes are four candidates");
        check(!scan.single_lane_turn_needed, "four plain rows do not need a single-lane turn");
        check_equal(out[0].tokens, 1024, "four lanes are clipped to the 1024-column class");
        check_equal(out[0].remaining, 8000, "the scan emits the remaining prompt work");

        lanes[1].capture_pending = true;
        scan = execution::prefill_merge_scan(lanes, out, 4096, 4096);
        check_equal(scan.count, 3, "a capture transaction lane is skipped, not the whole set");
        check(!scan.single_lane_turn_needed,
              "a capture in flight finishes on its own and needs no single-lane turn");
        lanes[1].capture_pending = false;

        lanes[2].narrow_path = true;
        scan = execution::prefill_merge_scan(lanes, out, 4096, 4096);
        check_equal(scan.count, 3, "a Vision/MTP narrow lane is skipped, not the whole set");
        check(scan.single_lane_turn_needed, "the narrow lane needs a single-lane turn");
        lanes[2].narrow_path = false;

        lanes[3].cursor = 7998;
        lanes[3].capture_frontier = 7999;
        scan = execution::prefill_merge_scan(lanes, out, 4096, 4096);
        check_equal(scan.count, 3, "the lane one token before a capture frontier is not a row");
        check(scan.single_lane_turn_needed, "the capture-frontier step needs a single-lane turn");
        lanes[3].cursor = 0;
        lanes[3].capture_frontier = 0;

        lanes[0].kv = false;
        scan = execution::prefill_merge_scan(lanes, out, 4096, 4096);
        check_equal(scan.count, 3, "a lane without a bound KV address is skipped");
        check(!scan.single_lane_turn_needed, "a missing KV address does not ask for a turn");

        // Two eligible lanes: the column budget gives each 2048 columns; a backend ceiling still
        // limits the width (max_width).
        lanes[2].prompt_tokens = 0;
        lanes[3].prompt_tokens = 0;
        lanes[0].kv = true;
        scan = execution::prefill_merge_scan(lanes, out, 4096, 4096);
        check_equal(scan.count, 2, "two eligible lanes are two candidates");
        check_equal(out[0].tokens, 2048, "two lanes get the 2048-column adaptive width");
        scan = execution::prefill_merge_scan(lanes, out, 4096, 4096, 1024);
        check_equal(out[0].tokens, 1024, "the backend ceiling caps the adaptive width");
    }

    // task46: adaptive merged rectangle per concurrency. With `lane_count` equally long lanes the
    // scan/priority/fit pipeline must pick the requested shape and carry every lane in it:
    // C2 2x2048, C3 3x1024, C4 4x1024, C5..8 kx512 (C8 8x512 = 4096 columns). Each pass serves
    // every lane, so no lane starves: three passes -> each lane is served three times.
    {
        const auto uniform = [&](std::size_t lane_count, std::uint32_t chunk, std::uint32_t width,
                                 std::uint32_t columns) {
            std::array<execution::PrefillMergeLane, 8> lanes{};
            for (std::uint32_t lane = 0; lane < lane_count; ++lane) {
                lanes[lane].lane = lane;
                lanes[lane].cursor = 0;
                lanes[lane].prompt_tokens = 189000;
            }
            std::array<std::uint32_t, 8> served{};
            for (int pass = 0; pass < 3; ++pass) {
                std::array<execution::PrefillMergeCandidate, 8> candidates{};
                const auto scan = execution::prefill_merge_scan(lanes, candidates, chunk, chunk);
                check_equal(scan.count, lane_count, "adaptive: every eligible lane is a candidate");
                execution::prefill_merge_priority_order(candidates);
                std::array<std::uint32_t, 8> priced{};
                for (std::size_t i = 0; i < scan.count; ++i) {
                    priced[i] = candidates[i].tokens;
                }
                const auto result = execution::prefill_batch_fit(
                    std::span<const std::uint32_t>(priced.data(), scan.count), {}, chunk);
                check_equal(static_cast<std::uint64_t>(result.width), width,
                            "adaptive: the requested width class");
                check_equal(result.lanes, lane_count,
                            "adaptive: the whole candidate set fits one rectangle");
                check_equal(static_cast<std::uint64_t>(result.columns), columns,
                            "adaptive: the rectangle fills the column budget");
                for (std::size_t i = 0; i < result.lanes; ++i) {
                    auto& lane = lanes[candidates[i].lane];
                    check_equal(candidates[i].tokens, width, "adaptive: row clipped to the width");
                    lane.cursor += candidates[i].tokens;
                    ++served[candidates[i].lane];
                }
            }
            for (std::uint32_t lane = 0; lane < lane_count; ++lane) {
                check_equal(served[lane], 3, "adaptive: every lane served every pass");
            }
        };
        uniform(2, 4096, 2048, 4096);
        uniform(3, 4096, 1024, 3072);
        uniform(4, 4096, 1024, 4096);
        uniform(5, 4096, 512, 2560);
        uniform(6, 4096, 512, 3072);
        uniform(7, 4096, 512, 3584);
        uniform(8, 4096, 512, 4096);
        uniform(8, 2048, 256, 2048);
        uniform(4, 2048, 512, 2048);
        uniform(2, 2048, 1024, 2048);
    }

    // task46: the capture-frontier clamp survives the adaptive width: the row stops one token
    // before a mid-prompt frontier whatever the width is, that last token flags a single-lane
    // turn, and a prompt-frontier capture stays mergeable.
    {
        std::array<execution::PrefillMergeLane, 4> lanes{};
        for (std::uint32_t lane = 0; lane < 4; ++lane) {
            lanes[lane].lane = lane;
            lanes[lane].cursor = 0;
            lanes[lane].prompt_tokens = 200000;
            lanes[lane].capture_frontier = 199993;  // prompt - 7 (KEEP_TAIL_CAPTURE)
        }
        std::array<execution::PrefillMergeCandidate, 8> out{};
        auto scan = execution::prefill_merge_scan(lanes, out, 4096, 4096);
        check_equal(scan.count, 4, "capture tail: four candidates");
        check_equal(out[0].tokens, 1024, "capture tail: clamp beyond the 4-lane adaptive width");
        for (auto& lane : lanes) { lane.cursor = 199990; }
        scan = execution::prefill_merge_scan(lanes, out, 4096, 4096);
        check_equal(scan.count, 4, "capture tail: still four candidates two tokens ahead");
        check_equal(out[0].tokens, 2, "capture tail: the row stops at frontier-cursor-1");
        for (auto& lane : lanes) { lane.cursor = 199992; }
        scan = execution::prefill_merge_scan(lanes, out, 4096, 4096);
        check_equal(scan.count, 0, "capture tail: frontier-1 is not a merged row");
        check(scan.single_lane_turn_needed, "capture tail: the last token needs a single-lane turn");
        for (auto& lane : lanes) {
            lane.cursor = 199993;
            lane.capture_frontier = 0;
        }
        scan = execution::prefill_merge_scan(lanes, out, 4096, 4096);
        check_equal(scan.count, 4, "capture tail: lanes merge again after the capture");
        for (auto& lane : lanes) { lane.capture_frontier = 200000; }
        scan = execution::prefill_merge_scan(lanes, out, 4096, 4096);
        check_equal(scan.count, 4, "prompt-frontier capture is a merged row");
        check(!scan.single_lane_turn_needed, "prompt-frontier capture needs no single-lane turn");
    }

    // task40/task46: partial merge with two lanes held by a capture transaction. The remaining six
    // still form the rectangle (at the 6-lane adaptive width 512, 6*512 = 3072 columns); the held
    // lanes are never selected, and once they are free they are candidates again (8x512).
    {
        std::array<execution::PrefillMergeLane, 8> lanes{};
        for (std::uint32_t lane = 0; lane < lanes.size(); ++lane) {
            lanes[lane].lane = lane;
            lanes[lane].cursor = 0;
            lanes[lane].prompt_tokens = 189000;
            lanes[lane].capture_pending = (lane == 1 || lane == 6);
        }
        std::array<std::uint32_t, 8> served{};
        for (int pass = 0; pass < 2; ++pass) {
            std::array<execution::PrefillMergeCandidate, 8> candidates{};
            const auto scan = execution::prefill_merge_scan(lanes, candidates, 4096, 4096);
            check_equal(scan.count, 6, "C8 partial: six lanes stay candidates");
            check(!scan.single_lane_turn_needed, "C8 partial: a pending capture asks for no turn");
            execution::prefill_merge_priority_order(candidates);
            std::array<std::uint32_t, 8> priced{};
            for (std::size_t i = 0; i < scan.count; ++i) { priced[i] = candidates[i].tokens; }
            const auto result = execution::prefill_batch_fit(
                std::span<const std::uint32_t>(priced.data(), scan.count), {}, 4096);
            check_equal(static_cast<std::uint64_t>(result.width), 512,
                        "C8 partial: six rows get 512 columns each");
            check_equal(result.lanes, 6, "C8 partial: all six candidates fit the rectangle");
            check_equal(static_cast<std::uint64_t>(result.columns), 3072,
                        "C8 partial: 6x512 rectangle");
            for (std::size_t i = 0; i < result.lanes; ++i) {
                auto& lane = lanes[candidates[i].lane];
                lane.cursor += candidates[i].tokens;
                ++served[candidates[i].lane];
            }
        }
        check_equal(served[1], 0, "C8 partial: a capture-held lane is never selected");
        check_equal(served[6], 0, "C8 partial: a capture-held lane is never selected");
        for (std::uint32_t lane = 0; lane < lanes.size(); ++lane) {
            if (lane == 1 || lane == 6) { continue; }
            check_equal(served[lane], 2, "C8 partial: every other lane is served every pass");
        }
        lanes[1].capture_pending = false;
        lanes[6].capture_pending = false;
        std::array<execution::PrefillMergeCandidate, 8> candidates{};
        check_equal(execution::prefill_merge_scan(lanes, candidates, 4096, 4096).count, 8,
                    "C8 partial: the held lanes return to the candidate set");
        check_equal(candidates[0].tokens, 512, "C8 partial: the full set is back to 8x512");
    }

    // task46 mixed lengths: the 512/1024 classes carry a short companion lane in the same
    // rectangle when the fit prices it cheaper; the wider 2x2048 rectangle that fails the fit
    // backs off to the old 1024-column shape, and a pair that is not cheaper at 1024 either is
    // left to the single-lane path (no merge, no starvation).
    {
        std::array<execution::PrefillMergeLane, 8> lanes{};
        const auto reset = [&] {
            for (auto& lane : lanes) {
                lane = execution::PrefillMergeLane{};
                lane.cursor = 0;
            }
            for (std::uint32_t lane = 0; lane < lanes.size(); ++lane) { lanes[lane].lane = lane; }
        };
        const auto price = [&](std::span<const execution::PrefillMergeCandidate> candidates,
                               std::size_t count) {
            std::array<std::uint32_t, 8> priced{};
            for (std::size_t i = 0; i < count; ++i) { priced[i] = candidates[i].tokens; }
            return execution::prefill_batch_fit(
                std::span<const std::uint32_t>(priced.data(), count), {}, 4096);
        };
        std::array<execution::PrefillMergeCandidate, 8> candidates{};
        // 3 lanes: two long prompts + a 27-token tail -> 3x1024 includes the short lane.
        reset();
        lanes[0].prompt_tokens = 189000;
        lanes[1].prompt_tokens = 189000;
        lanes[2].prompt_tokens = 27;
        auto scan = execution::prefill_merge_scan(lanes, candidates, 4096, 4096);
        check_equal(scan.count, 3, "mixed 3: all three lanes are candidates");
        execution::prefill_merge_priority_order(candidates);
        auto result = price(candidates, scan.count);
        check_equal(static_cast<std::uint64_t>(result.width), 1024, "mixed 3: 1024-wide rows");
        check_equal(result.lanes, 3, "mixed 3: the 27-token lane stays in the rectangle");
        // 2 lanes: a long prompt + a 500-token companion -> the widest 2x2048 is not cheaper;
        // the backoff picks the old 1024-column shape (2x1024, companion pads).
        reset();
        lanes[0].prompt_tokens = 189000;
        lanes[1].prompt_tokens = 500;
        scan = execution::prefill_merge_scan(lanes, candidates, 4096, 4096);
        check_equal(scan.count, 2, "mixed 2: both lanes are candidates");
        check_equal(candidates[0].tokens, 1024, "mixed 2: the 2048 class backs off to 1024");
        check_equal(candidates[1].tokens, 500, "mixed 2: the short row keeps its remaining");
        execution::prefill_merge_priority_order(candidates);
        result = price(candidates, scan.count);
        check_equal(static_cast<std::uint64_t>(result.width), 1024, "mixed 2: 1024-wide rows");
        check_equal(result.lanes, 2, "mixed 2: both lanes merge at the backed-off width");
        // 2 lanes: a long prompt + a 27-token tail -> no width down to the 1024 backoff is
        // cheaper, so no rectangle is priced and the single-lane path serves both.
        reset();
        lanes[0].prompt_tokens = 189000;
        lanes[1].prompt_tokens = 27;
        scan = execution::prefill_merge_scan(lanes, candidates, 4096, 4096);
        check_equal(scan.count, 2, "mixed short: both lanes are candidates");
        check_equal(candidates[0].tokens, 2048,
                    "mixed short: no accepted backoff keeps the widest clip");
        execution::prefill_merge_priority_order(candidates);
        result = price(candidates, scan.count);
        check_equal(result.lanes, 0, "mixed short: no merged fit; single-lane path takes it");
    }

    if (failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    std::printf("shape class: ladder and merge decision OK\n");
    return 0;
}
