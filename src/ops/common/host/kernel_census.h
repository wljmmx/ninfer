#pragma once

// port (sm_89): one census of the linear/mix kernel families, so "which family is expensive at this
// width" is answered once instead of family by family.
//
// Every family that has ever looked slow was fixed by the same question - how many columns does it
// get, and how many blocks does it launch - so the counters record both, plus the call count. The
// dump is printed from an atexit hook (the process owns the counters, the families only increment
// them) and only when NINFER_KERNEL_CENSUS is set: nothing here allocates, and an unset run pays one
// branch per launch.
//
// The point of a shared header rather than a counter per family: the numbers have to be comparable.
// A family that reports its own format cannot be ranked against another.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>

namespace ninfer::ops::detail {

struct KernelCensusEntry {
    std::uint64_t calls = 0;
    std::uint64_t columns_sum = 0;
    std::uint64_t blocks_sum = 0;
    std::uint32_t columns_max = 0;
    std::uint32_t blocks_min = 0xffffffffu;
};

inline std::mutex& kernel_census_mutex() {
    static std::mutex mutex;
    return mutex;
}

inline std::unordered_map<std::string, KernelCensusEntry>& kernel_census_table() {
    // Intentionally never destroyed: the dump runs from atexit, which can outlive static storage.
    static auto* table = new std::unordered_map<std::string, KernelCensusEntry>();
    return *table;
}

inline bool kernel_census_enabled() {
    static const bool enabled = std::getenv("NINFER_KERNEL_CENSUS") != nullptr;
    return enabled;
}

inline void kernel_census_dump() {    std::lock_guard<std::mutex> guard(kernel_census_mutex());
    const auto& table = kernel_census_table();
    if (table.empty()) { return; }
    std::fprintf(stderr, "[census] family calls cols_sum blocks_sum cols_max blocks_min\n");
    for (const auto& [name, e] : table) {
        std::fprintf(stderr, "[census] %-28s %8llu %10llu %10llu %6u %6u\n", name.c_str(),
                     static_cast<unsigned long long>(e.calls),
                     static_cast<unsigned long long>(e.columns_sum),
                     static_cast<unsigned long long>(e.blocks_sum), e.columns_max, e.blocks_min);
    }
    std::fflush(stderr);
}

inline void kernel_census_reset() {
    std::lock_guard<std::mutex> guard(kernel_census_mutex());
    kernel_census_table().clear();
}

inline void kernel_census_note(const char* family, int columns, unsigned blocks) {
    if (!kernel_census_enabled()) { return; }
    static const bool hooked = [] {
        std::atexit(&kernel_census_dump);
        return true;
    }();
    (void)hooked;
    std::lock_guard<std::mutex> guard(kernel_census_mutex());
    auto& e = kernel_census_table()[family];
    ++e.calls;
    e.columns_sum += static_cast<std::uint64_t>(columns > 0 ? columns : 0);
    e.blocks_sum += blocks;
    if (static_cast<std::uint32_t>(columns) > e.columns_max) {
        e.columns_max = static_cast<std::uint32_t>(columns);
    }
    if (blocks < e.blocks_min) { e.blocks_min = blocks; }
}

} // namespace ninfer::ops::detail
