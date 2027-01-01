// R4b host-only checks for the streamed QSA compact active-row index layout.
//
// Pure arithmetic: logical row -> compact physical row/block, checkpoint row base conversion,
// kernel-cache argument defaults, and the index bytes/headroom formulas used by the state-profile
// preflight. No CUDA device or kernel launch is required.
#include "ops/softmax_attention/qsa/qsa_index_layout.h"
#include "ninfer/ops/qsa.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

int failures = 0;

void check(bool condition, const char* what) {
    if (condition) return;
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++failures;
}

void set_env(const char* name, const char* value) {
#if defined(_WIN32)
    (void)_putenv_s(name, value != nullptr ? value : "");
#else
    if (value != nullptr)
        (void)::setenv(name, value, 1);
    else
        (void)::unsetenv(name);
#endif
}

} // namespace

int main() {
    using namespace ninfer::ops::detail::qsa;
    constexpr std::uint64_t kBlocksPerRow = 65536ULL;
    constexpr std::uint64_t kLayers = 10ULL;
    // q8 index: leaf 128+4 B/block, coarse one 128+4 B entry per 4 leaf blocks.
    constexpr std::uint64_t kLeafPerRow = kBlocksPerRow * 132ULL * kLayers;
    constexpr std::uint64_t kCoarsePerRow =
        (kBlocksPerRow / 4ULL) * 132ULL * kLayers;
    constexpr std::uint64_t kPerRow = kLeafPerRow + kCoarsePerRow;

    // Identity cases: full lanes, disabled/unknown geometry, active > max.
    check(qsa_compact_index_row(5, 8, 8) == 5, "active==max is identity");
    check(qsa_compact_index_row(5, 8, 0) == 5, "zero active is identity");
    check(qsa_compact_index_row(5, 0, 1) == 5, "zero max is identity");
    check(qsa_compact_index_row(9, 8, 9) == 9, "active>max falls back to identity");
    check(qsa_compact_index_rows(16, 8, 8) == 16, "full rows identity");
    check(qsa_compact_index_rows(16, 8, 0) == 16, "zero active rows identity");
    check(qsa_compact_index_rows(16, 8, 9) == 16, "active>max rows identity");

    // C8 T=2: table_rows=16 (8 lanes x 2 loop passes), active lanes 1..8. R4b bucket policy:
    // 1->1, 2->2, 3/4->4, 5..8->8 mapped lanes; every mapping/validity call uses the bucket.
    const std::uint32_t expected_bucket[9] = {0, 1, 2, 4, 4, 8, 8, 8, 8};
    for (std::uint32_t active = 1; active <= 8; ++active) {
        const std::uint32_t bucket = expected_bucket[active];
        check(qsa_index_bucket_lanes(active, 8) == bucket, "C8 bucket lane ladder");
        const std::uint64_t rows = qsa_compact_index_rows(16, 8, bucket);
        check(rows == 2ULL * bucket, "C8 rows = passes * bucket lanes");
        check(qsa_index_bucket_rows(16, 8, active) == rows, "bucket rows helper matches");
        bool seen[16]{};
        for (int row = 0; row < 16; ++row) {
            const bool valid = qsa_index_row_valid(row, 16, 8, static_cast<int>(bucket));
            check(valid == ((row % 8) < static_cast<int>(bucket)), "valid lane set");
            std::uint64_t base = 0;
            const bool base_ok = qsa_index_row_base(static_cast<std::uint64_t>(row), 16, 8, bucket,
                                                    static_cast<std::int64_t>(kBlocksPerRow), base);
            check(base_ok == valid, "checkpoint base validity matches lane validity");
            if (!valid) continue;
            const int compact = qsa_compact_index_row(row, 8, static_cast<int>(bucket));
            check(compact == (row / 8) * static_cast<int>(bucket) + (row % 8),
                  "C8 compact row formula");
            check(compact >= 0 && compact < static_cast<int>(rows), "compact row in range");
            check(!seen[compact], "compact mapping is injective");
            seen[compact] = true;
            check(base == static_cast<std::uint64_t>(compact) * kBlocksPerRow,
                  "checkpoint index base uses compact row");
            check(qsa_index_block_id(row, 5, static_cast<std::int64_t>(kBlocksPerRow), 8,
                                     static_cast<int>(bucket)) ==
                      static_cast<std::int64_t>(base + 5),
                  "kernel block id matches checkpoint base + g");
        }
        for (std::uint64_t r = 0; r < rows; ++r) check(seen[r], "compact map is a bijection");
        for (std::uint64_t r = rows; r < 16; ++r) check(!seen[r], "no rows beyond allocation");
    }

    // Concrete C8 logical-row addresses used by the GPU A/B gates.
    check(qsa_compact_index_row(0, 8, 1) == 0 && qsa_compact_index_row(8, 8, 1) == 1,
          "state1 pass mapping");
    check(!qsa_index_row_valid(9, 16, 8, 1), "state1 logical row 9 is inactive");
    // Capture/warm representative rows must never exceed the bucket: at bucket1 even logical
    // rows 2..7 would map past the 2 allocated index rows (the DFlash2 capture illegal-address).
    check(!qsa_index_row_valid(2, 16, 8, 1) && !qsa_index_row_valid(7, 16, 8, 1),
          "state1 capture rows 2..7 are outside the compact allocation");
    check(qsa_compact_index_row(8, 8, 2) == 2 && qsa_compact_index_row(9, 8, 2) == 3,
          "state2 pass mapping");
    check(qsa_index_bucket_lanes(3, 8) == 4 && qsa_index_bucket_lanes(5, 8) == 8,
          "state3/state5 bucket mapping");
    check(qsa_compact_index_row(8, 8, 4) == 4 && qsa_compact_index_row(9, 8, 4) == 5,
          "state3/state4 bucket pass mapping");
    check(qsa_index_row_valid(9, 16, 8, 4) && !qsa_index_row_valid(12, 16, 8, 4),
          "state3 bucket valid lanes");
    check(qsa_compact_index_row(8, 8, 8) == 8, "state8 identity");
    check(qsa_index_block_id(8, 5, 65536, 8, 1) == 65541, "state1 block id");
    check(qsa_index_block_id(8, 5, 65536, 8, 2) == 131077, "state2 block id");
    check(qsa_index_block_id(8, 5, 65536, 8, 8) == 524293, "state8 block id");
    std::uint64_t base = 0;
    check(qsa_index_row_base(8, 16, 8, 1, 65536, base) && base == 65536,
          "state1 checkpoint row 8 base");
    check(!qsa_index_row_base(9, 16, 8, 1, 65536, base), "state1 checkpoint row 9 rejected");
    check(qsa_index_row_base(9, 16, 8, 2, 65536, base) && base == 3ULL * 65536ULL,
          "state2 checkpoint row 9 base");
    check(qsa_index_row_base(9, 16, 8, 8, 65536, base) && base == 9ULL * 65536ULL,
          "state8 checkpoint row 9 base");
    check(qsa_index_row_base(9, 16, 8, 4, 65536, base) && base == 5ULL * 65536ULL,
          "state3/state4 bucket checkpoint row 9 base");

    // C1 (max=1, one pass) and loop1 (table_rows=max=8, one pass).
    check(qsa_compact_index_rows(1, 1, 1) == 1, "C1 rows");
    check(qsa_compact_index_row(0, 1, 1) == 0 && qsa_index_row_valid(0, 1, 1, 1),
          "C1 identity");
    check(qsa_compact_index_rows(8, 8, 1) == 1, "passes=1 rows");
    check(qsa_index_row_valid(0, 8, 8, 1) && !qsa_index_row_valid(1, 8, 8, 1),
          "passes=1 active lane set");

    // Kernel/cache argument structs default to identity; new fields are opt-in.
    ninfer::ops::QsaPrepareStreamCache prepare{};
    check(prepare.index_max_concurrency == 0 && prepare.index_active_lanes == 0,
          "prepare cache defaults to identity");
    prepare.index_max_concurrency = 8;
    prepare.index_active_lanes = 1;
    check(prepare.index_max_concurrency == 8 && prepare.index_active_lanes == 1,
          "prepare cache accepts compact geometry");
    ninfer::ops::QsaIndexerStreamCache indexer{};
    check(indexer.index_max_concurrency == 0 && indexer.index_active_lanes == 0,
          "indexer cache defaults to identity");

    // Telemetry/headroom arithmetic at the C8 T=2 q8 geometry.
    check(kLeafPerRow == 825ULL * 1048576ULL / 10ULL, "leaf per row = 82.5 MiB");
    check(kCoarsePerRow == 20625ULL * 1048576ULL / 1000ULL,
          "coarse per row = 20.625 MiB");
    check(kPerRow == 103125ULL * 1048576ULL / 1000ULL, "leaf+coarse per row = 103.125 MiB");
    check(qsa_index_scaled_bytes(2ULL * kPerRow, 2, 4) == 4ULL * kPerRow,
          "state1->2 index bytes = 412.5 MiB");
    check(qsa_index_scaled_bytes(2ULL * kPerRow, 2, 16) == 16ULL * kPerRow,
          "state1->8 index bytes = 1650 MiB");
    check(qsa_index_scaled_bytes(16ULL * kPerRow, 16, 2) == 2ULL * kPerRow,
          "state8->1 index bytes = 206.25 MiB");
    check(qsa_index_growth_need_device_bytes(2ULL * kPerRow, 2, 4, kLayers) ==
              2ULL * kPerRow + kPerRow / 5ULL,
          "state1->2 growth need = delta + old layer (226.875 MiB)");
    check(qsa_index_growth_need_device_bytes(2ULL * kPerRow, 2, 16, kLayers) ==
              14ULL * kPerRow + kPerRow / 5ULL,
          "state1->8 growth need = 1464.375 MiB");
    check(qsa_index_growth_need_device_bytes(4ULL * kPerRow, 4, 16, kLayers) ==
              12ULL * kPerRow + (4ULL * kPerRow) / kLayers,
          "state2->8 growth need = 1278.75 MiB");
    check(qsa_index_growth_need_device_bytes(16ULL * kPerRow, 16, 2, kLayers) == 0,
          "shrinks need no growth preflight");
    check(qsa_index_scaled_bytes(16ULL * kPerRow, 16, 8) / kLayers ==
              8ULL * kPerRow / kLayers,
          "shrink new-layer transient = 82.5 MiB");
    // Host-mapped planes follow the same row scaling (leaf host state1 = 165 MiB).
    check(qsa_index_scaled_bytes(2ULL * kLeafPerRow, 2, 4) == 4ULL * kLeafPerRow,
          "host leaf bytes scale with compact rows");
    check(qsa_index_scaled_bytes(0, 16, 2) == 0, "zero/unknown bytes stay zero");

    // R4b at max_context=1M: blocks_per_row=262144 (4x the 262k geometry). Bucket rows:
    // active1 -> 2 rows = 825 MiB (leaf 660 + coarse 165), active2 -> 1650, active3/4 -> 3300,
    // active5..8 -> 6600. state1->8 index delta = 5775 MiB and the grow peak adds one old layer
    // (82.5 MiB) = 5857.5 MiB; the state-grow preflight must reserve this, not just the 262k
    // 1464.375 MiB value.
    constexpr std::uint64_t k1MBlocksPerRow = 262144ULL;
    constexpr std::uint64_t k1MLeafPerRow = k1MBlocksPerRow * 132ULL * kLayers;
    constexpr std::uint64_t k1MCoarsePerRow =
        (k1MBlocksPerRow / 4ULL) * 132ULL * kLayers;
    constexpr std::uint64_t k1MPerRow = k1MLeafPerRow + k1MCoarsePerRow;
    check(k1MLeafPerRow == 330ULL * 1048576ULL, "1M leaf per row = 330 MiB");
    check(k1MCoarsePerRow == 825ULL * 1048576ULL / 10ULL,
          "1M coarse per row = 82.5 MiB");
    check(k1MPerRow == 4125ULL * 1048576ULL / 10ULL, "1M per row = 412.5 MiB");
    check(2ULL * k1MPerRow == 825ULL * 1048576ULL, "1M state1 = 825 MiB");
    check(4ULL * k1MPerRow == 1650ULL * 1048576ULL, "1M state2 = 1650 MiB");
    check(8ULL * k1MPerRow == 3300ULL * 1048576ULL, "1M state3/4 = 3300 MiB");
    check(16ULL * k1MPerRow == 6600ULL * 1048576ULL, "1M state8 full = 6600 MiB");
    check(qsa_index_bucket_rows(16, 8, 1) == 2 && qsa_index_bucket_rows(16, 8, 3) == 8 &&
              qsa_index_bucket_rows(16, 8, 5) == 16,
          "1M bucket rows state1/3/5");
    check(qsa_index_scaled_bytes(2ULL * k1MPerRow, 2, 16) == 6600ULL * 1048576ULL,
          "1M state1->8 index bytes");
    check(qsa_index_growth_need_device_bytes(2ULL * k1MPerRow, 2, 16, kLayers) ==
              14ULL * k1MPerRow + k1MPerRow / 5ULL,
          "1M state1->8 grow need = 5857.5 MiB (5775 delta + 82.5 old layer)");
    check(qsa_index_growth_need_device_bytes(8ULL * k1MPerRow, 8, 16, kLayers) ==
              8ULL * k1MPerRow + (8ULL * k1MPerRow) / kLayers,
          "1M state4->8 grow need = 3300 + 330 = 3630 MiB");
    check(qsa_index_scaled_bytes(16ULL * k1MPerRow, 16, 8) / kLayers ==
              8ULL * k1MPerRow / kLayers,
          "1M shrink new-layer transient = 330 MiB");
    check(qsa_index_scaled_bytes(2ULL * k1MLeafPerRow, 2, 4) == 4ULL * k1MLeafPerRow,
          "1M host leaf bytes scale with compact rows");

    // The opt-in env helper matches the runtime/startup parsing.
    set_env("NINFER_QSA_INDEX_COMPACT_ROWS", "0");
    check(!qsa_index_compact_rows_requested(), "compact env 0 is off");
    set_env("NINFER_QSA_INDEX_COMPACT_ROWS", "1");
    check(qsa_index_compact_rows_requested(), "compact env 1 is on");
    set_env("NINFER_QSA_INDEX_COMPACT_ROWS", nullptr);
    check(!qsa_index_compact_rows_requested(), "unset compact env is off");

    if (failures == 0) {
        std::printf("QSA compact index layout: PASS\n");
        return 0;
    }
    std::fprintf(stderr, "QSA compact index layout: %d failure(s)\n", failures);
    return 1;
}
