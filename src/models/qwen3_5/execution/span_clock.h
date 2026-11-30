#pragma once

// Ledger 133: observation only. A scope-exit clock, so a host span can be named without moving any
// call, any ordering or any brace. One definition for both translation units that carry a guard
// (ffn.cpp for the split path's three legs, text.cpp for the mixer segment, which lives there).
#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace ninfer::detail {

struct SpanClock {
    const char* name;
    std::chrono::steady_clock::time_point t0{std::chrono::steady_clock::now()};
    explicit SpanClock(const char* n) : name(n) {}
    ~SpanClock() {
        static const bool on = std::getenv("NINFER_FFN_SPLIT") != nullptr;
        if (!on) { return; }
        const double ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - t0)
                              .count();
        std::fprintf(stderr, "[ffn-split] %s %.3f ms\n", name, ms);
        std::fflush(stderr);
    }
};

} // namespace ninfer::detail
