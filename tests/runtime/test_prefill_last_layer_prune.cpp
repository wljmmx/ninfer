// task-29 host contract for the opt-in prefill last-layer prune
// (models/common/text_arch/execution/prefill_last_layer_prune.h) and the DFlash2 tap-layer
// membership shared with the `hc_tap_publish` guard.
//
// Pure host policy: no Device, no CUDA, no process-environment write. What is pinned:
//   * default OFF: absent / empty / "0" never arm the prune; non-zero text does (documented =1);
//   * the baseline safe case is allowed only with every consumer excluded;
//   * each single exclusion independently disables the prune: opt-in, last-layer kind, HC,
//     MTP, final chunk, head_sample, split/checkpoint frontier, last-layer tap, loop, merged/batch,
//     diagnostics;
//   * tap membership matches the Qwen4 DFlash2 target list (19/23/27/31/35) and rejects the last
//     layer 39, the negative index and an empty list.
#include "models/common/text_arch/execution/prefill_last_layer_prune.h"

#include <array>
#include <cstdint>
#include <cstdio>

namespace {

using ninfer::models::text_arch::execution::PrefillLastLayerPruneInputs;
using ninfer::models::text_arch::execution::prefill_last_layer_prune_allowed;
using ninfer::models::text_arch::execution::prefill_last_layer_prune_env_enabled;
using ninfer::models::text_arch::execution::prefill_tap_reads_layer;

int failures = 0;

void check(bool condition, const char* what) {
    if (condition) { return; }
    std::fprintf(stderr, "FAILED: %s\n", what);
    ++failures;
}

PrefillLastLayerPruneInputs safe_inputs() {
    PrefillLastLayerPruneInputs in;
    in.opt_in = true;
    in.last_layer_indexed = true;
    in.hc_enabled = true;
    return in;
}

void test_env_parsing() {
    check(!prefill_last_layer_prune_env_enabled(nullptr), "env: unset is off");
    check(!prefill_last_layer_prune_env_enabled(""), "env: empty is off");
    check(!prefill_last_layer_prune_env_enabled("0"), "env: 0 is off");
    check(prefill_last_layer_prune_env_enabled("1"), "env: 1 is on");
    check(prefill_last_layer_prune_env_enabled("2"), "env: non-zero is on");

    PrefillLastLayerPruneInputs in = safe_inputs();
    in.opt_in = false;
    check(!prefill_last_layer_prune_allowed(in), "default/off predicate is off");
}

void test_each_exclusion_disables() {
    check(prefill_last_layer_prune_allowed(safe_inputs()), "safe intermediate chunk is allowed");

    {
        auto in = safe_inputs();
        in.last_layer_indexed = false;
        check(!prefill_last_layer_prune_allowed(in), "non-indexed last layer disables");
    }
    {
        auto in = safe_inputs();
        in.hc_enabled = false;
        check(!prefill_last_layer_prune_allowed(in), "non-HC model disables");
    }
    {
        auto in = safe_inputs();
        in.request_mtp = true;
        check(!prefill_last_layer_prune_allowed(in), "MTP request disables");
    }
    {
        auto in = safe_inputs();
        in.final_chunk = true;
        check(!prefill_last_layer_prune_allowed(in), "final chunk disables");
    }
    {
        auto in = safe_inputs();
        in.head_sample = true;
        check(!prefill_last_layer_prune_allowed(in), "head sample / scoring disables");
    }
    {
        auto in = safe_inputs();
        in.split_checkpoint = true;
        check(!prefill_last_layer_prune_allowed(in), "split / checkpoint frontier disables");
    }
    {
        auto in = safe_inputs();
        in.tap_reads_last_layer = true;
        check(!prefill_last_layer_prune_allowed(in), "last-layer tap disables");
    }
    {
        auto in = safe_inputs();
        in.loop_active = true;
        check(!prefill_last_layer_prune_allowed(in), "loop adapter disables");
    }
    {
        auto in = safe_inputs();
        in.merged_or_batch = true;
        check(!prefill_last_layer_prune_allowed(in), "merged/batch prefill disables");
    }
    {
        auto in = safe_inputs();
        in.diagnostics = true;
        check(!prefill_last_layer_prune_allowed(in), "diagnostic hidden readers disable");
    }
}

void test_tap_membership() {
    const std::array<std::uint32_t, 5> qwen4_taps{19, 23, 27, 31, 35};
    check(prefill_tap_reads_layer(qwen4_taps, 19), "tap 19 is read");
    check(prefill_tap_reads_layer(qwen4_taps, 23), "tap 23 is read");
    check(prefill_tap_reads_layer(qwen4_taps, 27), "tap 27 is read");
    check(prefill_tap_reads_layer(qwen4_taps, 31), "tap 31 is read");
    check(prefill_tap_reads_layer(qwen4_taps, 35), "tap 35 is read");
    check(!prefill_tap_reads_layer(qwen4_taps, 0), "layer 0 is not a tap");
    check(!prefill_tap_reads_layer(qwen4_taps, 18), "layer 18 is not a tap");
    check(!prefill_tap_reads_layer(qwen4_taps, 36), "layer 36 is not a tap");
    check(!prefill_tap_reads_layer(qwen4_taps, 39), "last layer 39 is not a tap");
    check(!prefill_tap_reads_layer(qwen4_taps, -1), "negative layer is not a tap");
    const std::span<const std::uint32_t> empty;
    check(!prefill_tap_reads_layer(empty, 19), "empty tap list reads nothing");
}

} // namespace

int main() {
    test_env_parsing();
    test_each_exclusion_disables();
    test_tap_membership();
    if (failures != 0) {
        std::fprintf(stderr, "test_prefill_last_layer_prune: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("test_prefill_last_layer_prune: all checks passed\n");
    return 0;
}
