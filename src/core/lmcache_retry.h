#pragma once

// Retry policy for LMCache restore races.
//
// A concurrent restore can pass has() and then fail prepare_retrieve: the server's prefetch
// reservation is per request id and consumed once. That specific miss is retryable; a real lookup
// miss is not. Kept in a small transport-free header so the policy is host-testable.

#include <algorithm>
#include <cstdint>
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

// wait_prefetch_status returns the hit token count, which may be a SHORTER prefix than the range
// that was looked up. A retrieve of the full requested range can never succeed for such a hit, so
// it must read as a miss instead of feeding prepare_retrieve a range the record does not cover.
[[nodiscard]] inline bool lmcache_prefetch_hit_covers(std::int64_t hit_tokens,
                                                      std::int64_t requested_end) noexcept {
    return hit_tokens > 0 && (requested_end <= 0 || hit_tokens >= requested_end);
}

} // namespace ninfer::core::lmcache
