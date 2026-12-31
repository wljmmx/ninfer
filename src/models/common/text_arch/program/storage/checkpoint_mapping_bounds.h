#pragma once

#include <algorithm>
#include <cstdint>
#include <utility>

namespace ninfer::models::text_arch::detail {

// task-60: a checkpoint record's frontier claims a number of pages, but the address those pages
// live in may not have mapped all of them yet. The case that exposed this: an LMCache-imported
// record carries main KV only (backend_frontier == 0). The first binding attaches a freshly
// created backend address to the shared history (`reserved_kv->backend`), and that address is
// only *reserved* by commit_activation(); its pages are materialized lazily by
// ensure_mapped_to_tokens() during the first prefill step, so between binding completion and that
// step `mapped_pages(backend) == 0` while the record's implied MTP coverage is `frontier - 1`.
// Every page walk that derives its index bound from the record (reclaim quotes, checkpoint
// footprint/summary) must therefore bound the walk by the address's mapped pages: a page that is
// not mapped has no physical replica to attribute, release or count, and indexing it with
// logical_page() throws std::out_of_range("KV logical page is outside the address space"), which
// escapes through the worker's scheduling pass and fails every request.
//
// For a normal record the mapping already covers the claimed frontier, so bounded_page_count()
// and bounded_page_span() are no-ops on the default path.
[[nodiscard]] inline std::uint32_t bounded_page_count(std::uint32_t claimed_pages,
                                                      std::uint32_t mapped_pages) noexcept {
    return std::min(claimed_pages, mapped_pages);
}

// Clamp a [begin, end) page interval (from frontier boundaries) to the mapped pages of the
// address. Returns an empty span with first == second when nothing in the interval is mapped.
[[nodiscard]] inline std::pair<std::uint32_t, std::uint32_t>
bounded_page_span(std::uint32_t begin, std::uint32_t end,
                  std::uint32_t mapped_pages) noexcept {
    const std::uint32_t limit = std::min(end, mapped_pages);
    if (begin >= limit) { return {limit, limit}; }
    return {begin, limit};
}

} // namespace ninfer::models::text_arch::detail
