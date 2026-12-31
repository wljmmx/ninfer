// task-70: host test pinning the LMCache byte-record publishability rule behind the live
// "cache 0%" scene. `lmcache_publishable_prefix(valid_tokens, prompt_tokens)` returns true only
// for 0 < valid_tokens < prompt_tokens:
//   * a near-tail / mid-prompt capture (frontier = prompt - k) IS publishable;
//   * a prompt-frontier capture (frontier == prompt) is NOT (covers the whole prompt, no suffix);
//   * a finish/continuation record (frontier = prompt + generated > prompt) is NOT.
// The live C8 auto/performance recipe sets NINFER_PREFILL_KEEP_TAIL_CAPTURE=0; with prefill merge
// the near-tail capture group is folded away, so only finish records reach publish_to_cache()
// and every one is skipped ("publish skipped: record covers X of Y token(s); a byte record needs
// a suffix"). The fix is to keep a mid-prompt capture (NINFER_PREFILL_KEEP_TAIL_CAPTURE=1 or a
// fold guard); this test pins the policy half on host.
#include "core/lmcache_publish_policy.h"

#include <cstdint>
#include <cstdio>

namespace {

int failures = 0;

void expect(bool condition, const char* message) {
    if (condition) { return; }
    ++failures;
    std::fprintf(stderr, "FAIL: %s\n", message);
}

using ninfer::core::lmcache::lmcache_publishable_prefix;

} // namespace

int main() {
    // Live-shaped agent prompts (numbers from the 2027-01-01 reproduction log and the field log).
    const std::size_t prompt = 64555;
    expect(lmcache_publishable_prefix(64548, prompt),
           "near-tail capture (prompt-7) is publishable");
    expect(!lmcache_publishable_prefix(static_cast<std::uint32_t>(prompt), prompt),
           "prompt-frontier capture (== prompt) is not publishable");
    expect(!lmcache_publishable_prefix(64602, prompt),
           "finish Continuation (prompt+generated 47) is not publishable");
    expect(!lmcache_publishable_prefix(64583, 64568),
           "field log: covers 64583 of 64568 is not publishable");
    expect(!lmcache_publishable_prefix(64602, 64555),
           "field log: covers 64602 of 64555 is not publishable");
    expect(!lmcache_publishable_prefix(7176, 7129),
           "reproduction log: covers 7176 of 7129 is not publishable");
    expect(!lmcache_publishable_prefix(50669, 48906),
           "field log: covers 50669 of 48906 is not publishable");
    expect(!lmcache_publishable_prefix(2343, 2328),
           "field log: covers 2343 of 2328 is not publishable");

    // Boundary rule.
    expect(!lmcache_publishable_prefix(0, 100), "zero coverage is not publishable");
    expect(!lmcache_publishable_prefix(0, 1), "zero coverage of a 1-token prompt is not publishable");
    expect(lmcache_publishable_prefix(1, 2), "one-token suffix is publishable");
    expect(!lmcache_publishable_prefix(2, 2), "equal to prompt is not publishable");
    expect(!lmcache_publishable_prefix(3, 2), "larger than prompt is not publishable");
    expect(lmcache_publishable_prefix(99, 100), "prompt-1 is publishable");
    expect(!lmcache_publishable_prefix(100, 100), "prompt == prompt is not publishable");
    expect(!lmcache_publishable_prefix(101, 100), "prompt+1 is not publishable");
    expect(!lmcache_publishable_prefix(1, 0), "empty prompt is not publishable");

    // Every shorter prefix is publishable; whole-prompt-or-longer never is.
    for (std::uint32_t valid = 1; valid < 64; ++valid) {
        expect(lmcache_publishable_prefix(valid, 64), "shorter prefix is publishable");
    }
    expect(!lmcache_publishable_prefix(64, 64), "whole prompt is not publishable");
    expect(!lmcache_publishable_prefix(65, 64), "longer than prompt is not publishable");

    // Chunk-aligned prompt: a near-tail capture still needs a non-empty suffix.
    expect(lmcache_publishable_prefix(128, 256), "chunk-aligned shorter prefix is publishable");
    expect(!lmcache_publishable_prefix(256, 256), "chunk-aligned whole prompt is not publishable");

    if (failures != 0) {
        std::fprintf(stderr, "cache_prefix_publish: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("cache_prefix_publish: ALL PASS\n");
    return 0;
}
