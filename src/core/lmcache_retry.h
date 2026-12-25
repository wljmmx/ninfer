#pragma once

// Retry policy for LMCache restore races.
//
// A concurrent restore can pass has() and then fail prepare_retrieve: the server's prefetch
// reservation is per request id and consumed once. That specific miss is retryable; a real lookup
// miss is not. Kept in a small transport-free header so the policy is host-testable.

#include <algorithm>
#include <string_view>

namespace ninfer::core::lmcache {

inline constexpr int kLmcacheFetchRetryAttempts = 5;
inline constexpr int kLmcacheFetchRetryBaseMs  = 40;

[[nodiscard]] inline bool lmcache_fetch_miss_retryable(std::string_view error) noexcept {
    return error.find("prepare_retrieve missed") != std::string_view::npos;
}

// Failed attempt 0 waits 40 ms, then 80, 160, 320 (the shift is capped at 4 so a long attempt
// count cannot overflow the delay).
[[nodiscard]] inline int lmcache_fetch_retry_delay_ms(int failed_attempt) noexcept {
    return kLmcacheFetchRetryBaseMs << std::min(failed_attempt < 0 ? 0 : failed_attempt, 4);
}

[[nodiscard]] inline bool lmcache_fetch_retry_allowed(int failed_attempt,
                                                      std::string_view error) noexcept {
    return failed_attempt + 1 < kLmcacheFetchRetryAttempts &&
           lmcache_fetch_miss_retryable(error);
}

} // namespace ninfer::core::lmcache
