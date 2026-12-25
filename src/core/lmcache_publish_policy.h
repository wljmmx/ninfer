#pragma once

// Whether an LMCache byte record is usable by the restore path.
//
// A byte record carries the state image and KV tail, not the final hidden activation, so it must
// leave a suffix for the request to prefill. A record whose committed length is the whole prompt
// is deliberately declined by restore_from_cache ("a byte record has no tail hidden"). Publishing
// such a record under the prompt key would also overwrite a shorter, usable capture at the same
// key (chunk keys truncate to complete chunks), making the next identical request miss. Publish
// only records with a real suffix.

#include <cstddef>
#include <cstdint>

namespace ninfer::core::lmcache {

[[nodiscard]] inline bool
lmcache_publishable_prefix(std::uint32_t valid_tokens, std::size_t prompt_tokens) noexcept {
    return valid_tokens != 0 && valid_tokens < prompt_tokens;
}

} // namespace ninfer::core::lmcache
