#include "ops/attn_input_proj/q8/q8_attn_input_plan.h"

#include <cstdio>

using namespace ninfer::ops::detail;

// The test links ninfer_ops/ninfer_core without the text-architecture owner of this diagnostic.
extern "C" void ninfer_layer_gpu_report() {}

namespace {

int failures = 0;

void expect(bool condition, const char* message) {
    if (condition) return;
    std::fprintf(stderr, "FAIL: %s\n", message);
    ++failures;
}

Q8AttnInputProblem target(std::int32_t cols) {
    return Q8AttnInputProblem{2048, 4096, 512, 9216, 2048, cols};
}

Q8AttnInputProblem companion(std::int32_t cols) {
    return Q8AttnInputProblem{2048, 4096, 1024, 6144, 2048, cols};
}

} // namespace

int main() {
    // P0: every target-shape width in the decode/verify band T=1..64 must select the canonical
    // split-K MMA. T=1 may not keep a private GEMV route: its K reduction is different, so one
    // fixed activation column would not project to the same BF16 bits at T=1 and T=2.
    for (std::int32_t t = 1; t <= 64; ++t) {
        const Q8AttnInputPlan plan = q8_attn_input_resolve_plan(target(t));
        expect(plan.schedule == Q8AttnInputScheduleId::SplitKMmaDirect,
               "Q8 target T=1..64 must resolve to SplitKMmaDirect");
    }
    expect(q8_attn_input_resolve_plan(target(1)).schedule != Q8AttnInputScheduleId::DecodeR8Direct,
           "Q8 target T=1 must not keep the decode GEMV route");
    // T=65..128 keeps the original MmaR32C128 route (reverted for performance); its cross-T
    // numeric difference is the accepted numeric contract, not a hash target.
    expect(q8_attn_input_resolve_plan(target(65)).schedule == Q8AttnInputScheduleId::MmaR32C128,
           "Q8 target T=65 must keep the R32C128 route");
    expect(q8_attn_input_resolve_plan(target(128)).schedule == Q8AttnInputScheduleId::MmaR32C128,
           "Q8 target T=128 must keep the R32C128 route");
    expect(q8_attn_input_resolve_plan(target(129)).schedule == Q8AttnInputScheduleId::MmaR64C128,
           "Q8 target T=129 must keep the R64C128 route");

    // The companion shape is still owned by its own route catalog.
    expect(q8_attn_input_resolve_plan(companion(1)).schedule ==
               Q8AttnInputScheduleId::DecodeR8Direct,
           "Q8 companion T=1 route is unchanged");
    expect(q8_attn_input_resolve_plan(companion(2)).schedule ==
               Q8AttnInputScheduleId::SplitKMmaDirect,
           "Q8 companion T=2 route is unchanged");

    // Admission stays exact and closed around the edited catalog.
    expect(!q8_attn_input_admits(target(0)), "Q8 target T=0 is rejected");
    expect(!q8_attn_input_admits({2048, 4096, 512, 9216, 1024, 1}),
           "Q8 target padded-K mismatch is rejected");
    expect(!q8_attn_input_admits({2048, 4096, 512, 6144, 2048, 1}),
           "Q8 non-target/companion shape is rejected");
    expect(q8_attn_input_admits(target(1)) && q8_attn_input_admits(target(64)) &&
               q8_attn_input_admits(target(129)),
           "Q8 target decode/verify/prefill bands are admitted");

    if (failures == 0) { std::puts("attn_input_plan_test: ok"); }
    return failures == 0 ? 0 : 1;
}
