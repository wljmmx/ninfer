// task-60: host test for the mapped-page bound used by reclaim/checkpoint accounting and
// inspect_source. Pure header, no Device, no CUDA.
//
// Scenario pinned here: an LMCache-imported record covers 1256 tokens with 20 pages (9 chunks +
// a 104-token tail). Its stored backend_frontier is 0, so under MTP the implied backend coverage
// is frontier - 1 = 1255 tokens -> 20 pages. The first binding attaches a freshly created backend
// address to the shared history, but commit_activation() only reserves that address: its pages
// are materialized at the first prefill step. Between the two, mapped_pages(backend) == 0 while
// every page-bounded walk (reclaim quotes, checkpoint footprint/summary) claims 20 pages. Walking
// with the raw claim calls logical_page(address, 0) on a zero-page address and throws
// std::out_of_range("KV logical page is outside the address space"), escaping the worker pass.
// The bound helper makes such a walk empty until the address is materialized; a normal address
// whose mapping already covers the claim is unchanged.

#include "models/common/text_arch/program/storage/checkpoint_mapping_bounds.h"

#include <cstdint>
#include <cstdio>
#include <utility>

using namespace ninfer::models::text_arch::detail;

namespace {

int failures = 0;

void expect(bool condition, const char* what) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

void expect_eq(std::uint32_t actual, std::uint32_t expected, const char* what) {
    if (actual != expected) {
        std::fprintf(stderr, "FAIL: %s (got %u, expected %u)\n", what, actual, expected);
        ++failures;
    }
}

constexpr std::uint32_t pages_for_tokens(std::uint32_t tokens) noexcept {
    return tokens == 0 ? 0U : 1U + (tokens - 1U) / 64U;
}

} // namespace

int main() {
    // --- the failing scenario: imported record frontier 1256, implied backend 1255 ---
    const std::uint32_t imported_frontier = 1256;
    const std::uint32_t claimed_text      = pages_for_tokens(imported_frontier);
    const std::uint32_t claimed_backend   = pages_for_tokens(imported_frontier - 1U);
    expect_eq(claimed_text, 20, "imported text claim is 20 pages");
    expect_eq(claimed_backend, 20, "imported implied backend claim is 20 pages");
    // Imported main address: 20 mapped pages -> full walk.
    expect_eq(bounded_page_count(claimed_text, 20), 20, "imported text bound keeps 20 pages");
    // Backend attached by binding, not yet materialized.
    expect_eq(bounded_page_count(claimed_backend, 0), 0,
              "unmaterialized backend address contributes 0 pages");
    // After the first prefill step materializes the backend address.
    expect_eq(bounded_page_count(claimed_backend, 20), 20,
              "materialized backend address keeps 20 pages");
    // Partial materialization (e.g. only the first chunk grown): never past mapped.
    expect_eq(bounded_page_count(claimed_backend, 7), 7, "partial mapping clamps to mapped");
    expect_eq(bounded_page_count(claimed_text, 64), 20, "mapping larger than claim keeps claim");
    expect_eq(bounded_page_count(0, 20), 0, "empty claim stays empty");

    // A walk with index < bounded_page_count() cannot leave the address's mapped range.
    auto walk = [](std::uint32_t claimed, std::uint32_t mapped) {
        std::uint32_t visited = 0;
        for (std::uint32_t index = 0; index < bounded_page_count(claimed, mapped); ++index) {
            expect(index < mapped, "walk index stays inside mapped pages");
            ++visited;
        }
        return visited;
    };
    expect_eq(walk(20, 0), 0, "unmapped backend walk visits nothing");
    expect_eq(walk(20, 20), 20, "mapped backend walk visits all 20 pages");
    expect_eq(walk(20, 3), 3, "partial mapping walk visits 3 pages");

    // --- bounded_page_span: reclaim quote intervals [begin, end) ---
    {
        const auto s = bounded_page_span(0, 20, 0);
        expect_eq(s.first, 0, "span mapped=0 starts at 0");
        expect_eq(s.second, 0, "span mapped=0 is empty");
    }
    {
        const auto s = bounded_page_span(0, 20, 20);
        expect_eq(s.first, 0, "span full first");
        expect_eq(s.second, 20, "span full end");
    }
    {
        const auto s = bounded_page_span(0, 20, 7);
        expect_eq(s.first, 0, "span partial first");
        expect_eq(s.second, 7, "span partial end clamped to mapped");
    }
    {
        const auto s = bounded_page_span(5, 20, 7);
        expect_eq(s.first, 5, "span mid first");
        expect_eq(s.second, 7, "span mid end clamped to mapped");
    }
    {
        const auto s = bounded_page_span(7, 20, 7);
        expect_eq(s.first, 7, "span begin==mapped empty first");
        expect_eq(s.second, 7, "span begin==mapped empty second");
    }
    {
        const auto s = bounded_page_span(9, 20, 7);
        expect_eq(s.first, s.second, "span begin>mapped is empty");
    }
    {
        const auto s = bounded_page_span(0, 0, 20);
        expect_eq(s.first, s.second, "zero-length interval stays empty");
    }
    // Adjacent intervals reconstructed from 1256/1255 coverage boundaries over a 20-page
    // address: [0,20) and [20,20) (the second is empty). Before materialization both are empty.
    {
        const std::uint32_t boundaries[3] = {0, 20, 20};
        std::uint32_t visited = 0;
        for (int i = 1; i < 3; ++i) {
            const auto s = bounded_page_span(boundaries[i - 1], boundaries[i], 0);
            visited += s.second - s.first;
        }
        expect_eq(visited, 0, "unmapped address scans no page for any interval");
        visited = 0;
        for (int i = 1; i < 3; ++i) {
            const auto s = bounded_page_span(boundaries[i - 1], boundaries[i], 20);
            visited += s.second - s.first;
        }
        expect_eq(visited, 20, "mapped address scans each page once");
    }

    if (failures != 0) {
        std::fprintf(stderr, "checkpoint_mapping_bounds: %d FAILURE(S)\n", failures);
        return 1;
    }
    std::printf("checkpoint_mapping_bounds: ALL PASS\n");
    return 0;
}
