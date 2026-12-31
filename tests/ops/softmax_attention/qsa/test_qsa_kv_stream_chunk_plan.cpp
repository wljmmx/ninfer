// Host-only gate for the streamed-KV slot-budget chunk planner (task-22, Strata f4206a902 A3).
//
// The 262K bench measured the direct host-tier branch overflowing its 32768-block slot pool from
// 131072 tokens on (first nonzero slot_misses at launch call=320 = 32 chunks x 10 QSA layers):
// the resolver leaves the map untouched on overflow, uploads nothing, and sparse GQA serves every
// unresolved block through the slot<0 host window read (~266 ms/layer against ~12 ms). The chunk
// planner is the pure arithmetic that decides how many query rows fit one resolve+attention pass;
// qsa_layer.cpp only engages the chunked loop when the whole-rectangle bound exceeds the pool.

#include "ops/softmax_attention/qsa/kv_stream_chunk_plan.h"
#include "ops/softmax_attention/qsa/kv_stream_demand_plan.h"

#include <cstdint>
#include <cstdio>
#include <string>

using namespace ninfer::ops::detail::qsa;

namespace {

int failures = 0;

void check(bool condition, const std::string& label) {
    if (!condition) {
        std::fprintf(stderr, "qsa kv stream chunk plan: %s failed\n", label.c_str());
        ++failures;
    }
}

void per_query_budget() {
    // Strata's max_pages_per_q = ceil(cap / page_size) + 2 maps to selected_blocks + 2 on ninfer's
    // 4-token-block residency unit (selected ids plus the partial tail block, plus one margin).
    check(kv_stream_query_block_budget(512) == 514, "512 selected blocks -> 514 budget");
    check(kv_stream_query_block_budget(2048) == 2050, "2048 selected blocks -> 2050 budget");
    check(kv_stream_query_block_budget(1) == 3, "one selected block -> 3 budget");
    check(kv_stream_query_block_budget(0) == 2, "no selection budget -> 2 (degenerate)");
    check(kv_stream_query_block_budget(-7) == 2, "negative selection budget -> 2 (degenerate)");
    // The demand sizer keeps its exact +1 read-set contract (not the slot-budget margin).
    check(kv_stream_demand_per_query_cap(512) == 513, "demand sizer stays at selected_blocks + 1");
    check(kv_stream_demand_per_query_cap(0) == 1, "demand sizer zero stays one");
}

void max_rows_per_chunk_values() {
    // The live bench geometry: n_slots=32768, selection_blocks=512 -> 63 rows per chunk
    // (63 * 514 = 32382 <= 32768; 64 * 514 = 32896 > 32768).
    check(kv_stream_max_rows_per_chunk(32768, 512) == 63, "32768 slots / 512 cap -> 63 rows");
    check(kv_stream_max_rows_per_chunk(8192, 512) == 15, "8192 slots / 512 cap -> 15 rows");
    check(kv_stream_max_rows_per_chunk(4096, 512) == 7, "4096 slots / 512 cap -> 7 rows");
    check(kv_stream_max_rows_per_chunk(32768, 2048) == 15, "32768 slots / 2048 cap -> 15 rows");
    check(kv_stream_max_rows_per_chunk(514, 512) == 1, "one row fits exactly at 514 slots");
    check(kv_stream_max_rows_per_chunk(513, 512) == 1, "below one budget still returns one row");
    check(kv_stream_max_rows_per_chunk(1028, 512) == 2, "two rows at two budgets");
    check(kv_stream_max_rows_per_chunk(0, 512) == 1, "empty pool -> one row");
    check(kv_stream_max_rows_per_chunk(-1, 512) == 1, "negative pool -> one row");
    check(kv_stream_max_rows_per_chunk(32768, 0) == 1, "zero selection budget -> one row");
    check(kv_stream_max_rows_per_chunk(32768, -1) == 1, "negative selection budget -> one row");
}

void chunk_bound_property() {
    // Every chunk of `kv_chunk` rows names at most kv_chunk * budget distinct blocks, which must
    // not exceed the pool; and the chunk size is maximal (one more row would exceed it).
    for (const std::int32_t selected : {1, 8, 64, 512, 2048}) {
        const std::int32_t budget = kv_stream_query_block_budget(selected);
        for (const std::int32_t slots : {1024, 2048, 4096, 8192, 16384, 32768, 65536}) {
            const std::int32_t chunk = kv_stream_max_rows_per_chunk(slots, selected);
            const auto where = "slots=" + std::to_string(slots) + " cap=" +
                               std::to_string(selected);
            check(chunk >= 1, where + " chunk >= 1");
            check(std::int64_t(chunk) * budget <= slots || chunk == 1,
                  where + " chunk union fits the pool");
            check(std::int64_t(chunk + 1) * budget > slots, where + " chunk is maximal");
        }
    }
}

void bench_262k_regression_shape() {
    // Bench: chunk 4096 tokens, n_slots=32768, selection_blocks=512.
    // The direct branch's conservative union bound is min(visible_blocks, 4096 * budget):
    //   * chunk 31 ends at token 131072 -> visible_blocks = 32768 <= n_slots: the old single
    //     resolve is provably overflow-free and is kept (default behaviour unchanged).
    //   * chunk 32 (first nonzero slot_misses, call=320) has visible_blocks = 135168/4 = 33792 >
    //     n_slots=32768: the chunked loop engages.
    const std::int32_t slots    = 32768;
    const std::int32_t selected = 512;
    const std::int32_t width    = 4096;
    const std::int32_t budget   = kv_stream_query_block_budget(selected);
    const std::int32_t chunk    = kv_stream_max_rows_per_chunk(slots, selected);
    check(budget == 514, "bench budget");
    check(chunk == 63, "bench chunk");
    // 4096 rows are covered by ceil(4096 / 63) = 66 chunks, each <= 63 * 514 = 32382 blocks.
    check((width + chunk - 1) / chunk == 66, "4096 rows -> 66 chunks");
    check(std::int64_t(chunk) * budget <= slots, "bench chunk fits 32768 slots");
    const auto bound = [&](std::int64_t visible_blocks) {
        return std::min<std::int64_t>(visible_blocks, std::int64_t(width) * budget);
    };
    check(bound(32768) <= slots, "token 131072 bound fits -> no chunking");
    check(bound(33792) > slots, "token 135168 bound exceeds -> chunking engages");
}

} // namespace

int main() {
    per_query_budget();
    max_rows_per_chunk_values();
    chunk_bound_property();
    bench_262k_regression_shape();
    if (failures != 0) {
        std::fprintf(stderr, "qsa kv stream chunk plan: FAIL (%d checks)\n", failures);
        return 1;
    }
    std::printf(
        "OK qsa_kv_stream_chunk_plan (budget=cap+2, 32768/512 -> 63 rows, 4096 rows -> 66 chunks, "
        "overflow threshold 131072 tokens)\n");
    return 0;
}
