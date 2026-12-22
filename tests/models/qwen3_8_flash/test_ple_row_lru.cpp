// NINFER_PLE_ROW_LRU=1: the PLE RowReader's persistent row cache switches from the historical
// 4-way round-robin set to an 8-way set-associative true-LRU set. This test drives the reader
// synchronously through small row windows and checks the eviction order (hit promotion, victim
// selection), the default round-robin path, the small-budget fallback and that cached rows
// decode to the same words as a fresh read.
#include "artifact/reader.h"
#include "models/common/text_arch/ple/row_reader.h"
#include "models/common/text_arch/ple/table.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Json = nlohmann::json;
using namespace ninfer;
using namespace ninfer::models::text_arch;
namespace ple_detail = ninfer::models::text_arch::ple_detail;

int failures = 0;

void check(bool condition, const std::string& label) {
    if (condition) return;
    std::cerr << label << ": failed\n";
    ++failures;
}

void set_env(const char* name, const char* value) {
#if defined(_WIN32)
    (void)_putenv_s(name, value);
#else
    (void)setenv(name, value, 1);
#endif
}

std::vector<std::byte> encode_row(int row) {
    std::vector<std::byte> bytes(kPleRowBytes);
    for (int i = 0; i < 80; ++i)
        bytes[i] = std::byte(((row * 37 + i * 29) & 0x0f) | (((row * 11 + i * 7) & 0x0f) << 4));
    for (int i = 0; i < 10; ++i) bytes[80 + i] = std::byte(8 + (row * 5 + i * 3) % 100);
    return bytes;
}

struct ArtifactDir {
    std::filesystem::path directory;
    std::filesystem::path entry;

    explicit ArtifactDir() {
        const auto base = std::filesystem::temp_directory_path();
        for (int attempt = 0; attempt < 64; ++attempt) {
            const auto candidate =
                base / ("ninfer-ple-lru-" + std::to_string(std::chrono::steady_clock::now()
                                                               .time_since_epoch()
                                                               .count()) +
                        "-" + std::to_string(attempt));
            std::error_code error;
            if (std::filesystem::create_directory(candidate, error)) {
                directory = candidate;
                break;
            }
        }
        if (directory.empty()) throw std::runtime_error("cannot create PLE fixture directory");
        entry = directory / "model.ninfer";
    }
    ~ArtifactDir() {
        if (directory.empty()) return;
        std::error_code error;
        std::filesystem::remove_all(directory, error);
    }
    ArtifactDir(const ArtifactDir&)            = delete;
    ArtifactDir& operator=(const ArtifactDir&) = delete;
    ArtifactDir(ArtifactDir&& other) noexcept
        : directory(std::move(other.directory)), entry(std::move(other.entry)) {
        other.directory.clear();
    }
    ArtifactDir& operator=(ArtifactDir&&) = delete;
};

constexpr std::uint32_t kRows      = 32;
constexpr std::uint32_t kPageBytes = 4096;

void put_word(std::span<std::byte> bytes, std::size_t offset, std::uint64_t value, unsigned size) {
    for (unsigned i = 0; i < size; ++i) bytes[offset + i] = std::byte((value >> (8 * i)) & 255);
}

// One container file: 32-byte header, manifest, 4096-aligned payload. Rows are the nf4 paged
// layout the disk PLE reader serves; 32 rows fit one read page.
ArtifactDir write_fixture(std::vector<std::byte>& payload) {
    payload.assign(kPageBytes + 4 + 280, std::byte{0});
    for (std::uint32_t row = 0; row < kRows; ++row) {
        const auto encoded = encode_row(int(row));
        std::copy(encoded.begin(), encoded.end(), payload.begin() + row * kPleRowBytes);
    }
    put_word(payload, kPageBytes, std::bit_cast<std::uint32_t>(1.0f), 4);
    std::array<std::int64_t, 35> controls{};
    controls[0] = 3;
    controls[1] = 5;
    controls[2] = 7;
    for (std::size_t i = 0; i < kPleHeads; ++i) {
        controls[3 + i]             = kRows;
        controls[3 + kPleHeads + i] = 0;
    }
    for (std::size_t i = 0; i < controls.size(); ++i)
        put_word(payload, kPageBytes + 4 + 8 * i, std::bit_cast<std::uint64_t>(controls[i]), 8);

    Json root = {
        {"components",
         {{"text", {{"config", Json::object()}, {"resources", Json::object()}}}}},
        {"objects",
         Json::array({{{"id", "ngram"},
                       {"kind", "tensor"},
                       {"shape", {kRows, kPleRowElements}},
                       {"format", "nf4_g16_e4m3fn"},
                       {"layout", "row_paged_g16_4k_v1"},
                       {"offset", 0},
                       {"bytes", kPageBytes + 4}},
                      {{"id", "controls"},
                       {"kind", "resource"},
                       {"encoding", "raw_bytes_v1"},
                       {"offset", kPageBytes + 4},
                       {"bytes", 280}}})},
        {"bindings", Json::object()},
        {"uses", Json::array()},
        {"files", Json::array({{{"path", nullptr}, {"payload_bytes", payload.size()}}})},
        {"metadata", {{"name", "ple-row-lru-fixture"}}}};

    ArtifactDir result;
    const auto text = root.dump();
    std::array<std::byte, 32> header{};
    const std::array<unsigned char, 8> magic{'N', 'I', 'N', 'F', 'E', 'R', 0, 3};
    for (std::size_t i = 0; i < magic.size(); ++i) header[i] = std::byte(magic[i]);
    put_word(header, 8, text.size(), 8);
    header[16] = std::byte{0x71};
    std::ofstream file(result.entry, std::ios::binary | std::ios::trunc);
    file.exceptions(std::ios::badbit | std::ios::failbit);
    file.write(reinterpret_cast<const char*>(header.data()), header.size());
    file.write(text.data(), static_cast<std::streamsize>(text.size()));
    const auto position = 32 + text.size();
    const auto aligned  = (position + 4095) / 4096 * 4096;
    const std::string padding(aligned - position, '\0');
    file.write(padding.data(), static_cast<std::streamsize>(padding.size()));
    file.write(reinterpret_cast<const char*>(payload.data()),
               static_cast<std::streamsize>(payload.size()));
    return result;
}

// Run one synchronous window on owner 0 and return the number of new persistent-cache hits.
std::uint64_t window(ple_detail::RowReader& reader, std::vector<std::uint16_t>& output,
                     const std::vector<std::uint32_t>& rows) {
    const auto before = reader.stats().cache_hits;
    reader.begin(0, std::span<std::uint16_t>(output.data(), rows.size() * kPleRowElements), true);
    for (std::uint32_t i = 0; i < rows.size(); ++i) reader.request(0, i, rows[i]);
    for (int attempt = 0; attempt < 20000 && !reader.drained(0); ++attempt) {
        reader.pump();
        if (!reader.drained(0)) reader.wait();
    }
    check(reader.drained(0), "row window drains");
    check(!reader.error(0), "row window reports no error");
    reader.release(0);
    return reader.stats().cache_hits - before;
}

constexpr std::size_t kCacheBytes8 = 1152; // one 8-way set (asserted in row_reader.cpp)
constexpr std::size_t kCacheBytes4 = 640;  // one 4-way set

void check_lru() {
    std::vector<std::byte> payload;
    const auto fixture = write_fixture(payload);
    artifact::Reader reader(fixture.entry);
    const auto shard    = reader.find("ngram");
    const auto controls = reader.find("controls");
    PleTableSource table(reader, std::span(&shard, 1), controls);
    check(table.rows() == kRows, "fixture table row count");

    // Controller auto default (no env): the 8-way LRU cache, and the decision names it for state.
    set_env("NINFER_PLE_ROW_LRU", "");
    const auto auto_decision = ple_detail::ple_row_cache_decision(kCacheBytes8);
    check(auto_decision.layout == ple_detail::RowCacheLayout::Lru8 &&
              auto_decision.selection == ple_detail::RowCacheSelection::AutoLru8 &&
              auto_decision.ways == 8 && auto_decision.sets == 1 &&
              auto_decision.rows_capacity == 8,
          "auto decision selects the 8-way LRU set");
    check(std::strcmp(ple_detail::ple_row_cache_layout_name(auto_decision.layout), "lru8") == 0 &&
              std::strcmp(ple_detail::ple_row_cache_selection_name(auto_decision.selection),
                          "auto") == 0,
          "auto decision names");
    std::vector<std::uint16_t> output(kRows * kPleRowElements, 0x7fa1);
    ple_detail::RowReader cache(table, 1, kRows, 8, kCacheBytes8, true);
    {
        const auto last = ple_detail::ple_row_cache_last_decision();
        check(last.constructed && last.layout == ple_detail::RowCacheLayout::Lru8 &&
                  last.selection == ple_detail::RowCacheSelection::AutoLru8,
              "a constructed reader records the auto LRU decision");
    }

    // Fill the single 8-way set with rows 0..7, one row per window so the insertion order does not
    // depend on page completion order. Row 0 is the oldest, row 7 the most recently used.
    std::vector<std::uint16_t> cold0;
    for (std::uint32_t row = 0; row < 8; ++row) {
        check(window(cache, output, {row}) == 0, "cold fill: no hits");
        if (row == 0) cold0.assign(output.begin(), output.begin() + kPleRowElements);
    }
    // Row 0 was the first of the eight inserts, so it is the LRU entry until the next hit.
    check(window(cache, output, {0}) == 1, "row 0 is a cache hit");
    check(std::equal(cold0.begin(), cold0.end(), output.begin()),
          "cached row 0 decodes to the same words as the cold miss");
    // Touch row 0: the hit is promoted to MRU, so row 1 becomes the eviction victim.
    check(window(cache, output, {8}) == 0, "row 8 is a miss");
    check(window(cache, output, {1}) == 0, "LRU evicted row 1 (the pre-touch oldest)");
    check(window(cache, output, {0}) == 1, "touched row 0 is still cached");
    check(window(cache, output, {8}) == 1, "newly inserted row 8 is cached");

    // Explicit opt-out: NINFER_PLE_ROW_LRU=0 -> the historical 4-way round-robin cache (no touch
    // on hit; no recency, the next slot in the rotation is the victim).
    set_env("NINFER_PLE_ROW_LRU", "0");
    check(ple_detail::ple_row_cache_decision(kCacheBytes8).selection ==
                  ple_detail::RowCacheSelection::EnvOptOut4 &&
              ple_detail::ple_row_cache_decision(kCacheBytes8).layout ==
                  ple_detail::RowCacheLayout::RoundRobin4,
          "env 0 opts out to the 4-way round-robin");
    std::vector<std::uint16_t> output4(kRows * kPleRowElements, 0x7fa1);
    ple_detail::RowReader rr(table, 1, kRows, 8, kCacheBytes4, true);
    for (std::uint32_t row = 0; row < 4; ++row)
        check(window(rr, output4, {row}) == 0, "opt-out cold fill");
    check(window(rr, output4, {0, 1, 2, 3}) == 4, "opt-out: four cached hits");
    check(window(rr, output4, {4}) == 0, "opt-out: row 4 is a miss");
    check(window(rr, output4, {0}) == 0, "opt-out: round-robin evicted row 0");
    check(window(rr, output4, {4}) == 1, "opt-out: row 4 is cached");

    // Explicit force: NINFER_PLE_ROW_LRU=1 -> 8-way LRU (same layout as the auto default).
    set_env("NINFER_PLE_ROW_LRU", "1");
    check(ple_detail::ple_row_cache_decision(kCacheBytes8).selection ==
                  ple_detail::RowCacheSelection::EnvLru8 &&
              ple_detail::ple_row_cache_decision(kCacheBytes8).layout ==
                  ple_detail::RowCacheLayout::Lru8,
          "env 1 forces the 8-way LRU");
    std::vector<std::uint16_t> output_forced(kRows * kPleRowElements, 0x7fa1);
    ple_detail::RowReader forced(table, 1, kRows, 8, kCacheBytes8, true);
    for (std::uint32_t row = 0; row < 8; ++row)
        check(window(forced, output_forced, {row}) == 0, "forced LRU cold fill");
    check(window(forced, output_forced, {0}) == 1, "forced LRU row 0 is a cache hit");
    check(window(forced, output_forced, {8}) == 0, "forced LRU row 8 is a miss");
    check(window(forced, output_forced, {1}) == 0, "forced LRU evicted promoted-oldest row 1");

    // Small-budget auto fallback: unset env, budget smaller than one 8-way set -> the old 4-way
    // cache, not a startup failure. The same holds for an explicit LRU request.
    set_env("NINFER_PLE_ROW_LRU", "");
    check(ple_detail::ple_row_cache_decision(kCacheBytes4).selection ==
                  ple_detail::RowCacheSelection::AutoFallback4 &&
              ple_detail::ple_row_cache_decision(kCacheBytes4).layout ==
                  ple_detail::RowCacheLayout::RoundRobin4,
          "auto small-budget decision falls back to the 4-way cache");
    std::vector<std::uint16_t> output_small(kRows * kPleRowElements, 0x7fa1);
    ple_detail::RowReader small(table, 1, kRows, 8, kCacheBytes4, true);
    check(window(small, output_small, {0, 1, 2, 3}) == 0, "small budget cold fill");
    check(window(small, output_small, {0}) == 1, "small budget falls back to the 4-way cache");
    set_env("NINFER_PLE_ROW_LRU", "1");
    check(ple_detail::ple_row_cache_decision(kCacheBytes4).selection ==
                  ple_detail::RowCacheSelection::EnvFallback4 &&
              ple_detail::ple_row_cache_decision(kCacheBytes4).layout ==
                  ple_detail::RowCacheLayout::RoundRobin4,
          "forced small-budget LRU falls back to the 4-way cache");
    std::vector<std::uint16_t> output_small2(kRows * kPleRowElements, 0x7fa1);
    ple_detail::RowReader small2(table, 1, kRows, 8, kCacheBytes4, true);
    check(window(small2, output_small2, {0, 1, 2, 3}) == 0, "forced small budget cold fill");
    check(window(small2, output_small2, {0}) == 1, "forced small budget uses the 4-way cache");
    set_env("NINFER_PLE_ROW_LRU", "");
    check(ple_detail::ple_row_cache_decision(0).selection ==
                  ple_detail::RowCacheSelection::Disabled &&
              ple_detail::ple_row_cache_decision(0).rows_capacity == 0,
          "zero cache budget disables the cache in the decision");
    std::vector<std::uint16_t> output_none(kRows * kPleRowElements, 0x7fa1);
    ple_detail::RowReader none(table, 1, kRows, 8, 0, true);
    check(window(none, output_none, {0}) == 0, "zero cache budget disables the cache");
}

} // namespace

int main() {
    try {
        check_lru();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    if (failures) return 1;
    std::cout << "OK PLE RowReader auto 8-way LRU default, env override/opt-out and 4-way fallback\n";
    return 0;
}
