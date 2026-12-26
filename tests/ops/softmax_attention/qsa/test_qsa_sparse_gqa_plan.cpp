// Host-only table for the QSA sparse GQA plan: the canonical decode split window and the partial
// workspace peak it prices. The split count is the online-softmax merge arity - each split carries
// its own maximum/sum/numerator and the merge folds the partials in split order - so a query that
// runs alone (C1), in a two-row pass (C2) or in a four-row pass (C4) must choose the same arity.
// The Op's numeric equivalence is covered by the GPU tests; these cases pin the dispatch contract
// itself so a future occupancy tweak cannot quietly make a decode/verify width batch-dependent.

#include "ops/softmax_attention/qsa/sparse_gqa_plan.h"

#include <cstdint>
#include <cstdio>
#include <string>

using namespace ninfer;
using namespace ninfer::ops;
using namespace ninfer::ops::detail::qsa;

namespace {

int failures = 0;

void check(bool condition, const std::string& label) {
    if (!condition) {
        std::fprintf(stderr, "qsa sparse GQA plan: %s failed\n", label.c_str());
        ++failures;
    }
}

// The tuned q4native scene's multiprocessor count: every table here is the RTX 4090's.
constexpr int kSms = 128;

// A decode pass carries the capacity envelope (visible_tokens == 0), so the plan's effective bound
// is the whole 2049..262144 sparse range.
QsaSparseGqaExecutionEnvelope decode_envelope() { return {}; }
// A host-bounded pass (prefill or a merged tail) names its own deepest visible token.
QsaSparseGqaExecutionEnvelope pass_envelope(std::uint32_t visible) { return {262144, visible}; }

SparseGqaPlan plan(int tokens, int batch, int kv_heads,
                   QsaSparseGqaExecutionEnvelope envelope = decode_envelope()) {
    return sparse_gqa_plan(tokens, batch, kv_heads, envelope, kSms);
}

void canonical_window_is_query_independent() {
    for (const int kv_heads : {2, 1}) {
        for (int tokens = 1; tokens <= 64; ++tokens) {
            for (int batch = 1; batch <= 8; ++batch) {
                if (std::int64_t(tokens) * batch > 64) continue;
                const auto p = plan(tokens, batch, kv_heads);
                const auto where = "canonical T=" + std::to_string(tokens) +
                                   " B=" + std::to_string(batch) +
                                   " kv=" + std::to_string(kv_heads);
                check(p.instance == SparseGqaInstance::Mma, where + " instance");
                check(p.partial, where + " partial");
                check(p.key_rows == 32, where + " key rows");
                check(p.splits == 32, where + " canonical splits");
            }
        }
    }
    // The same query width reached through different rectangles: T=13 x B=4 is the live DFlash
    // k12 C4 verify rectangle (Q=52), and it must share the lone decode row's merge arity.
    check(plan(13, 4, 2).splits == 32 && plan(13, 4, 2).partial, "k12 C4 verify is canonical");
    check(plan(1, 1, 2).splits == plan(13, 4, 2).splits, "C1 and k12 C4 share the arity");
    check(plan(8, 8, 2).splits == 32, "Q=64 upper edge is canonical");
    // Host-bounded passes keep the same arity while their tile bound still admits 32 splits.
    check(plan(13, 4, 2, pass_envelope(8192)).splits == 32, "bounded visible keeps 32");
    check(plan(13, 4, 2, pass_envelope(2048)).splits == 32, "2048-token bound keeps 32");
    // Below 32 tiles the bound clamps the canonical arity, identically for every query count.
    for (const int tokens : {1, 13, 32, 52, 64}) {
        const auto p = plan(tokens, 1, 2, pass_envelope(64));
        check(p.instance == SparseGqaInstance::Simt, "tiny visible is SIMT");
        check(p.splits == 2, "SIMT canonical arity");
    }
}

void wider_partial_widths_keep_the_occupancy_heuristic() {
    // Above the canonical window the old power-of-two target stays: the workspace bounds it.
    check(plan(13, 5, 2).splits == 2, "kv2 Q=65 splits");
    check(plan(1, 96, 2).splits == 1, "kv2 Q=96 old target");
    check(plan(1, 255, 2).splits == 1 && plan(1, 255, 2).partial, "kv2 last partial width");
    // Widths that used to drop below 32 inside the window now keep the canonical arity.
    check(plan(1, 12, 2).splits == 32, "kv2 Q=12 canonical");
    check(plan(1, 24, 2).splits == 32, "kv2 Q=24 canonical");
    check(plan(1, 48, 2).splits == 32, "kv2 Q=48 canonical");
    // kv_heads=1 has its own formula; its canonical window still ends at Q=64.
    check(plan(13, 5, 1).splits == 4, "kv1 Q=65 splits");
    check(plan(1, 65, 1).splits == 4, "kv1 Q=65 splits (B)");
    check(plan(1, 96, 1).splits == 2, "kv1 Q=96 splits");
    check(plan(1, 192, 1).splits == 1, "kv1 Q=192 splits");
    check(plan(1, 64, 1).splits == 32, "kv1 Q=64 canonical");
    check(plan(1, 511, 1).splits == 1 && plan(1, 511, 1).partial, "kv1 last partial width");
    // The prefill branch is untouched: non-partial Mma, or FullPrefix when the visible budget
    // covers the prefix.
    const auto prefill = plan(256, 1, 2);
    check(prefill.instance == SparseGqaInstance::Mma && !prefill.partial &&
              prefill.splits == 1,
          "kv2 Q=256 non-partial prefill");
    const auto full = plan(256, 1, 2, pass_envelope(2048));
    check(full.instance == SparseGqaInstance::FullPrefix && full.splits == 1 && !full.partial,
          "kv2 Q=256 full prefix");
    const auto kv1_prefill = plan(512, 1, 1);
    check(kv1_prefill.instance == SparseGqaInstance::Mma && !kv1_prefill.partial &&
              kv1_prefill.splits == 1,
          "kv1 Q=512 non-partial prefill");
    // A wide partial pass still follows the old formula; the canonical window did not leak above 64.
    const auto kv1_wide = plan(1, 256, 1, pass_envelope(8192));
    check(kv1_wide.partial && kv1_wide.splits == 1, "kv1 Q=256 partial old formula");
}

void workspace_capacity_prices_the_canonical_window() {
    // Real q4native geometry: 16 query heads / 2 KV heads, capacity envelope, prefill planner's
    // widest interval [1,4096] x batch 4. The peak is the canonical Q=64 rectangle (T=16,B=4),
    // because every wider partial width uses fewer splits.
    const DeviceExecutionView execution{nullptr, kSms, Device{}};
    const auto capacity = ops::qsa_sparse_gqa_workspace_capacity_bytes(
        KvCacheStorage::BFloat16, 16, 2, 1, 4096, 4, decode_envelope(), execution);
    WorkspaceLayoutBuilder layout;
    allocate_sparse_gqa_workspace(layout, 16, 4, 16, plan(16, 4, 2));
    check(capacity == layout.peak_bytes(1), "capacity equals the canonical Q=64 peak");
    check(plan(16, 4, 2).splits == 32, "peak rectangle is canonical");
    // The canonical peak is the split arity times the fp32 partial row: 256 numerator floats per
    // query head plus maximum and sum. This is the budget the plan now reserves for the window.
    const std::size_t partial_bytes = (std::size_t{256} + 2) * 16 * 64 * 32 * sizeof(float);
    check(capacity == partial_bytes, "capacity formula");
    // Decode and verify intervals pin the canonical peak too (T=1..4096 at batch 1: max at T=64).
    const auto decode_capacity = ops::qsa_sparse_gqa_workspace_capacity_bytes(
        KvCacheStorage::BFloat16, 16, 2, 1, 4096, 1, decode_envelope(), execution);
    check(decode_capacity == partial_bytes, "batch-1 capacity is the same peak");
}

} // namespace

int main() {
    canonical_window_is_query_independent();
    wider_partial_widths_keep_the_occupancy_heuristic();
    workspace_capacity_prices_the_canonical_window();
    if (failures != 0) {
        std::fprintf(stderr, "qsa sparse GQA plan: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("OK qsa_sparse_gqa_plan (canonical decode Q<=64, splits=32, peak=%zu B)\n",
                (std::size_t{256} + 2) * 16 * 64 * 32 * sizeof(float));
    return 0;
}
