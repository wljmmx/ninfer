#include "ops/softmax_attention/qsa/kv_stream_plan.h"
#include <cassert>
#include <cstdio>
#include <vector>

using ninfer::ops::detail::qsa::KvStreamPlanner;
using ninfer::ops::detail::qsa::KvStreamPlanConfig;

int main() {
    KvStreamPlanner p({8, 3});
    auto a = p.plan({{0, 1, 2}});
    assert(!a.overflow && a.misses() == 3 && a.hits == 0);
    assert(p.slot_of(0) >= 0 && p.slot_of(1) >= 0 && p.slot_of(2) >= 0);
    auto b = p.plan({{0, 1, 2}});
    assert(!b.overflow && b.misses() == 0 && b.hits == 3);
    auto c = p.plan({{0, 3}});
    assert(!c.overflow && c.misses() == 1 && c.hits == 1);
    assert(p.slot_of(3) >= 0 && p.slot_of(0) >= 0);
    // requested block 0 must not be stolen by 3 in the same step; a non-requested resident may be.
    auto d = p.plan({{4, 5, 6}});
    assert(!d.overflow && d.misses() == 3);
    for (int i = 4; i <= 6; ++i) assert(p.slot_of(i) >= 0);
    // every resident slot maps back consistently
    for (int s = 0; s < p.n_slots(); ++s) {
        const auto blk = p.block_at(s);
        if (blk >= 0) assert(p.slot_of(blk) == s);
    }
    // overflow: distinct 4 > n_slots; no map change on refusal
    const auto before = p.slot_of(6);
    auto ov = p.plan({{0, 1, 2, 7}});
    assert(ov.overflow && ov.misses() == 0);
    assert(p.slot_of(6) == before);
    // per-query duplicate ids count once; cross-query union counts once
    KvStreamPlanner q({16, 4});
    auto r = q.plan({{1, 1, 2}, {2, 3}});
    assert(!r.overflow && r.misses() == 3 && r.misses() == 3);
    auto r2 = q.plan({{1}, {2}, {3}});
    assert(!r2.overflow && r2.misses() == 0 && r2.hits == 3);
    std::puts("qsa_kv_stream_plan_test: ok");
    return 0;
}
