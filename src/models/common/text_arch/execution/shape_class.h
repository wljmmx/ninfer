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

} // namespace ninfer::models::text_arch::execution
