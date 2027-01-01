// Host gate for the Tree-16 T16 task-73 per-round metadata cache (tree16_state.h).
//
// Pure host code, no CUDA and no model. It pins the reuse contract shared by the QSA tree verify
// metadata cache (qsa_layer.cpp) and the streamed tree accept metadata cache
// (qsa_stream_runtime.cpp). Both run once per indexed layer inside one round with identical
// per-row metadata, and now read it back from the device once instead of once per layer:
//   * later layers of the same round (strictly increasing compact ordinal) hit the cache and see
//     the host copy that was read on the first layer;
//   * the first layer of every new round (ordinal 0) always misses, because 0 is never greater
//     than the ordinal cached by the previous round;
//   * a single-layer round misses every round (0 is not greater than 0);
//   * calling the same ordinal twice (a retried pass) misses rather than reusing possibly stale
//     values, and a store at ordinal k requires the next layer to be > k;
//   * touch() advances the ordinal on a hit, so an out-of-order / repeated layer reloads.
//
// Build and run from the repository root:
//   g++ -std=c++17 -O2 -Wall -Wextra -I src tests/ops/dflash2/test_tree16_round_cache.cpp -o t
//   ./tree16_round_cache_test
#include "models/common/text_arch/execution/tree16_state.h"

#include <cstdio>

using ninfer::models::text_arch::execution::Tree16RoundMetaCache;

namespace {

int g_checks = 0;
int g_fail = 0;

void check(bool ok, const char* what) {
    ++g_checks;
    if (!ok) {
        ++g_fail;
        std::printf("FAIL: %s\n", what);
    }
}

struct Payload {
    int base = 0;
    int live = 0;
    int table_row = 0;
};

// Mirrors qsa_layer.cpp / qsa_stream_runtime.cpp: a cache hit is `hits(ordinal)` plus the
// caller's key comparison; the first layer of a round reads the device metadata and stores it.
void test_round_layers() {
    Tree16RoundMetaCache<Payload> cache;
    check(!cache.hits(0), "fresh cache: layer 0 must reload");
    check(!cache.hits(5), "fresh cache: any ordinal must reload");

    // Round 1: 10 indexed layers, metadata read once on layer 0.
    int loads = 0;
    for (int layer = 0; layer < 10; ++layer) {
        if (!cache.hits(layer)) {
            ++loads;
            cache.store(layer, Payload{100 + layer, 13, 0});
        }
        check(cache.payload.base == 100, "round 1: every layer sees the first layer's values");
    }
    check(loads == 1, "round 1: exactly one metadata read for ten layers");

    // Round 2 starts at ordinal 0 again -> must reload even though metadata may differ.
    loads = 0;
    for (int layer = 0; layer < 10; ++layer) {
        if (!cache.hits(layer)) {
            ++loads;
            cache.store(layer, Payload{200 + layer, 11, 1});
        }
        check(cache.payload.base == 200, "round 2: every layer sees the new round's values");
    }
    check(loads == 1, "round 2: exactly one metadata read for ten layers");

    // Round 3: a shorter tree (fewer layers called) still reloads at ordinal 0.
    loads = 0;
    for (int layer = 0; layer < 3; ++layer) {
        if (!cache.hits(layer)) {
            ++loads;
            cache.store(layer, Payload{300 + layer, 5, 2});
        }
    }
    check(loads == 1, "round 3: exactly one metadata read for three layers");
}

void test_single_layer_rounds() {
    Tree16RoundMetaCache<Payload> cache;
    for (int round = 0; round < 4; ++round) {
        check(!cache.hits(0), "single-layer round: layer 0 reloads every round");
        cache.store(0, Payload{round, 1, 0});
        check(cache.payload.base == round, "single-layer round: payload replaced");
        check(!cache.hits(0), "single-layer round: same ordinal does not reuse");
    }
}

void test_repeated_and_out_of_order() {
    Tree16RoundMetaCache<Payload> cache;
    cache.store(0, Payload{7, 13, 0});
    check(cache.hits(1), "store(0): layer 1 hits");
    // Same ordinal twice is treated as a new round boundary and reloads (store is idempotent).
    check(!cache.hits(0), "store(0): layer 0 does not hit");
    cache.store(0, Payload{8, 13, 0});
    check(cache.payload.base == 8, "store(0): reload replaces the payload");
    // A non-contiguous next layer (layer 1 skipped, layer 2 called) still hits log store(0).
    check(cache.hits(2), "store(0): layer 2 hits");
    cache.touch(2);
    check(!cache.hits(2), "touch(2): same ordinal reloads");
    check(cache.hits(3), "touch(2): next layer hits");
    check(!cache.hits(1), "touch(2): an earlier ordinal reloads");

    // A different key is the caller's job: the cache only answers the ordinal rule, so a caller
    // that compares its key and stores on mismatch refreshes last_ordinal through store().
    cache.store(4, Payload{9, 6, 3});
    check(!cache.hits(3), "store(4): lower ordinal reloads");
    check(cache.hits(5), "store(4): higher ordinal hits");
}

void test_payload_values() {
    Tree16RoundMetaCache<Payload> cache;
    cache.store(0, Payload{1000, 13, 5});
    for (int layer = 1; layer < 10; ++layer) {
        check(cache.hits(layer), "payload: later layer hits");
        check(cache.payload.base == 1000 && cache.payload.live == 13 &&
                  cache.payload.table_row == 5,
              "payload: cached host values are visible to every later layer");
    }
    // Invalidating by a new store at layer 0 resets the cached values.
    cache.store(0, Payload{1, 2, 3});
    check(cache.payload.base == 1 && cache.payload.live == 2 && cache.payload.table_row == 3,
          "payload: new round replaces cached values");
}

} // namespace

int main() {
    test_round_layers();
    test_single_layer_rounds();
    test_repeated_and_out_of_order();
    test_payload_values();
    if (g_fail == 0) {
        std::printf("tree16_round_cache_test: OK (%d checks: per-round metadata reuse, new-round "
                    "reload, single-layer/repeated/out-of-order ordinals, cached payload)\n",
                    g_checks);
    } else {
        std::printf("tree16_round_cache_test: %d failure(s) of %d checks\n", g_fail, g_checks);
    }
    return g_fail == 0 ? 0 : 1;
}
