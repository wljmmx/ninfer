// Host gate for the T16 task-79 linear_topk `log_z_tail` contract.
//
// Pure host code (no CUDA calls): it pins the reference helpers the GPU head kernels and the
// finalize kernel share (src/ops/linear_topk/linear_topk_lse.h):
//   * direct online accumulation over a small vocabulary matches a brute-force softmax;
//   * chunked per-producer accumulation + merge (the GPU kernel structure: [column, group]
//     partial max/sumexp combined with the merged top-16 scores) matches the brute force for
//     arbitrary producer group sizes and valid-row counts;
//   * rows outside the valid set are excluded (they may carry huge logits);
//   * vocab == 16 / vocab < 16 / all-equal scores exercise the `tail == 0` floor
//     (max(s_all - s_top, 1e-7 * s_all)); a padded top-16 with -INFINITY ranks is handled;
//   * fewer than 16 columns (U < 16) stay independent per column;
//   * the workspace capacity flag reserves extra bytes only when requested (nullptr/default
//     callers keep their old capacity); nullptr log_z_tail is the default of both public
//     overloads, so existing call sites compile unchanged.
#include "ninfer/ops/linear_topk.h"

#include "ops/linear_topk/linear_topk_lse.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

using ninfer::ops::detail::linear_topk_log_z_tail_finish;
using ninfer::ops::detail::linear_topk_lse_accumulate;
using ninfer::ops::detail::linear_topk_lse_merge;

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

bool close(double a, double b, double rel = 1e-5) {
    if (a == b) { return true; }
    const double scale = std::max(1.0, std::max(std::fabs(a), std::fabs(b)));
    return std::fabs(a - b) <= rel * scale;
}

// Brute-force reference: sort the valid logits descending, take the top 16 as the returned
// scores (padded with -INFINITY when fewer rows exist), and apply the documented formula.
double brute_log_z_tail(const std::vector<float>& logits, int valid_rows,
                        std::vector<float>& top_scores) {
    double m = -std::numeric_limits<double>::infinity();
    for (int v = 0; v < valid_rows; ++v) {
        m = std::max(m, static_cast<double>(logits[static_cast<std::size_t>(v)]));
    }
    double s_all = 0.0;
    for (int v = 0; v < valid_rows; ++v) {
        s_all += std::exp(static_cast<double>(logits[static_cast<std::size_t>(v)]) - m);
    }
    std::vector<float> sorted(logits.begin(), logits.begin() + valid_rows);
    std::sort(sorted.begin(), sorted.end(), std::greater<float>());
    const int n_top = std::min<int>(16, valid_rows);
    double s_top = 0.0;
    top_scores.assign(16, -std::numeric_limits<float>::infinity());
    for (int j = 0; j < n_top; ++j) {
        top_scores[static_cast<std::size_t>(j)] = sorted[static_cast<std::size_t>(j)];
        s_top += std::exp(static_cast<double>(sorted[static_cast<std::size_t>(j)]) - m);
    }
    const double floor = 1e-7 * std::max(s_all, 1e-30);
    double tail = s_all - s_top;
    if (!(tail > floor)) { tail = floor; }
    return m + std::log(tail);
}

// Reference structure the finalize kernel implements: per-producer partials (max, sumexp) from
// the head kernels, reduced across producer groups, then finished with the merged top-16 scores.
float reference_from_partials(const std::vector<float>& logits, int valid_rows, int group_rows,
                             std::vector<float>& top_scores) {
    const int groups = (valid_rows + group_rows - 1) / group_rows;
    std::vector<double> p_max(static_cast<std::size_t>(groups), -INFINITY);
    std::vector<double> p_sum(static_cast<std::size_t>(groups), 0.0);
    for (int g = 0; g < groups; ++g) {
        const int begin = g * group_rows;
        const int end = std::min(valid_rows, begin + group_rows);
        double m = -INFINITY;
        double s = 0.0;
        for (int v = begin; v < end; ++v) {
            linear_topk_lse_accumulate(m, s, static_cast<double>(logits[static_cast<std::size_t>(v)]));
        }
        p_max[static_cast<std::size_t>(g)] = m;
        p_sum[static_cast<std::size_t>(g)] = s;
    }
    // Brute-force top-16 for the scores (the GPU merge kernel produces the same values within its
    // sort; the formula test only needs the exact score set).
    std::vector<float> sorted(logits.begin(), logits.begin() + valid_rows);
    std::sort(sorted.begin(), sorted.end(), std::greater<float>());
    top_scores.assign(16, -std::numeric_limits<float>::infinity());
    for (int j = 0; j < std::min<int>(16, valid_rows); ++j) {
        top_scores[static_cast<std::size_t>(j)] = sorted[static_cast<std::size_t>(j)];
    }
    double m_all = -INFINITY;
    double s_all = 0.0;
    for (int g = 0; g < groups; ++g) {
        linear_topk_lse_merge(m_all, s_all, p_max[static_cast<std::size_t>(g)],
                              p_sum[static_cast<std::size_t>(g)]);
    }
    return linear_topk_log_z_tail_finish(m_all, s_all, top_scores.data(), 16);
}

std::vector<float> make_logits(int n, unsigned seed) {
    std::vector<float> v(static_cast<std::size_t>(n));
    unsigned state = seed;
    for (int i = 0; i < n; ++i) {
        state = state * 1664525u + 1013904223u;
        v[static_cast<std::size_t>(i)] =
            (static_cast<float>(state >> 8) / 16777216.0f) * 12.0f - 6.0f;
    }
    return v;
}

void test_direct_and_bruteforce() {
    for (int n : {1, 5, 16, 17, 64, 4096}) {
        for (unsigned seed = 1; seed <= 4; ++seed) {
            const std::vector<float> logits = make_logits(n, seed * 7919u + static_cast<unsigned>(n));
            std::vector<float> top_scores;
            const double expected = brute_log_z_tail(logits, n, top_scores);
            double m = -INFINITY;
            double s = 0.0;
            for (float v : logits) linear_topk_lse_accumulate(m, s, static_cast<double>(v));
            const float got = linear_topk_log_z_tail_finish(m, s, top_scores.data(), 16);
            check(close(static_cast<double>(got), expected),
                  "direct online accumulation matches brute-force log_z_tail");
        }
    }
}

void test_valid_rows_excluded() {
    // Rows past valid_rows carry huge logits and must not influence m/s_all/top16.
    std::vector<float> logits = make_logits(40, 12345u);
    const int valid = 29;
    for (int v = valid; v < 40; ++v) logits[static_cast<std::size_t>(v)] = 1000.0f + static_cast<float>(v);
    std::vector<float> top_scores;
    const double expected = brute_log_z_tail(logits, valid, top_scores);
    double m = -INFINITY;
    double s = 0.0;
    for (int v = 0; v < valid; ++v)
        linear_topk_lse_accumulate(m, s, static_cast<double>(logits[static_cast<std::size_t>(v)]));
    const float got = linear_topk_log_z_tail_finish(m, s, top_scores.data(), 16);
    check(close(static_cast<double>(got), expected), "rows >= valid_rows are ignored");
    check(expected < 100.0, "invalid huge logits did not leak into the result");
}

void test_tail_floor() {
    // Exactly 16 valid rows: s_all == s_top -> tail == 0 -> 1e-7 * s_all floor.
    {
        const std::vector<float> logits = make_logits(16, 999u);
        std::vector<float> top_scores;
        const double expected = brute_log_z_tail(logits, 16, top_scores);
        double m = -INFINITY;
        double s = 0.0;
        for (float v : logits) linear_topk_lse_accumulate(m, s, static_cast<double>(v));
        const float got = linear_topk_log_z_tail_finish(m, s, top_scores.data(), 16);
        check(close(static_cast<double>(got), expected), "16 rows: floor path matches brute force");
        // Explicit floor check: m + log(1e-7 * s_all).
        const double floor_expected =
            m + std::log(1e-7 * std::max(s, 1e-30));
        check(close(static_cast<double>(got), floor_expected),
              "16 rows: tail floor is 1e-7 * s_all");
    }
    // Fewer than 16 valid rows: padded -INFINITY ranks contribute nothing to s_top.
    {
        const std::vector<float> logits = make_logits(5, 4321u);
        std::vector<float> top_scores;
        const double expected = brute_log_z_tail(logits, 5, top_scores);
        double m = -INFINITY;
        double s = 0.0;
        for (float v : logits) linear_topk_lse_accumulate(m, s, static_cast<double>(v));
        const float got = linear_topk_log_z_tail_finish(m, s, top_scores.data(), 16);
        check(close(static_cast<double>(got), expected), "5 rows + -INF padded tops match brute force");
    }
    // All-equal logits: s_top == s_all for vocab > 16 too (all scores equal), so floor applies.
    {
        std::vector<float> logits(100, 0.25f);
        std::vector<float> top_scores;
        const double expected = brute_log_z_tail(logits, 100, top_scores);
        double m = -INFINITY;
        double s = 0.0;
        for (float v : logits) linear_topk_lse_accumulate(m, s, static_cast<double>(v));
        const float got = linear_topk_log_z_tail_finish(m, s, top_scores.data(), 16);
        check(close(static_cast<double>(got), expected), "all-equal logits match brute force");
    }
    // No valid row at all: -inf, not NaN.
    {
        const float got = linear_topk_log_z_tail_finish(-INFINITY, 0.0, nullptr, 0);
        check(std::isinf(got) && got < 0.0f, "no valid rows returns -inf");
    }
}

void test_chunked_partials_and_columns() {
    for (int group_rows : {16, 64, 128}) {
        for (int n : {17, 100, 777}) {
            const std::vector<float> logits = make_logits(n, static_cast<unsigned>(n + group_rows));
            std::vector<float> top_scores;
            const double expected = brute_log_z_tail(logits, n, top_scores);
            const float got = reference_from_partials(logits, n, group_rows, top_scores);
            check(close(static_cast<double>(got), expected),
                  "per-producer partials + merge match brute force");
        }
    }
    // U < 16 columns stay independent: same structure as the finalize kernel's partial layout
    // [column, group] for a small producer group count.
    {
        constexpr int kColumns = 13;
        constexpr int kRows = 50;
        constexpr int kGroupRows = 16;
        const int groups = (kRows + kGroupRows - 1) / kGroupRows;
        std::vector<std::vector<float>> logits(static_cast<std::size_t>(kColumns));
        std::vector<std::vector<double>> p_max(static_cast<std::size_t>(kColumns),
                                               std::vector<double>(static_cast<std::size_t>(groups), -INFINITY));
        std::vector<std::vector<double>> p_sum(static_cast<std::size_t>(kColumns),
                                               std::vector<double>(static_cast<std::size_t>(groups), 0.0));
        for (int c = 0; c < kColumns; ++c) {
            logits[static_cast<std::size_t>(c)] = make_logits(kRows, static_cast<unsigned>(c * 131 + 7));
            for (int g = 0; g < groups; ++g) {
                const int begin = g * kGroupRows;
                const int end = std::min(kRows, begin + kGroupRows);
                double m = -INFINITY;
                double s = 0.0;
                for (int v = begin; v < end; ++v)
                    linear_topk_lse_accumulate(
                        m, s, static_cast<double>(logits[static_cast<std::size_t>(c)]
                                                        [static_cast<std::size_t>(v)]));
                p_max[static_cast<std::size_t>(c)][static_cast<std::size_t>(g)] = m;
                p_sum[static_cast<std::size_t>(c)][static_cast<std::size_t>(g)] = s;
            }
        }
        for (int c = 0; c < kColumns; ++c) {
            std::vector<float> top_scores;
            const double expected =
                brute_log_z_tail(logits[static_cast<std::size_t>(c)], kRows, top_scores);
            double m = -INFINITY;
            double s = 0.0;
            for (int g = 0; g < groups; ++g)
                linear_topk_lse_merge(m, s, p_max[static_cast<std::size_t>(c)]
                                                [static_cast<std::size_t>(g)],
                                      p_sum[static_cast<std::size_t>(c)]
                                           [static_cast<std::size_t>(g)]);
            const float got = linear_topk_log_z_tail_finish(m, s, top_scores.data(), 16);
            check(close(static_cast<double>(got), expected),
                  "U < 16 columns: independent per-column log_z_tail");
        }
    }
}

void test_api_and_workspace_flag() {
    using ninfer::QType;
    using ninfer::ops::linear_topk_workspace_capacity_bytes;
    // Default (false) keeps the pre-task-79 capacity; requesting log_z_tail only adds partials.
    for (QType qtype : {QType::Q5_G64_FP16, QType::Q8_G32_FP16, QType::FP8_E4M3FN_ROW_BF16,
                        QType::Q4_G64_FP16}) {
        const std::int32_t head_rows =
            qtype == QType::Q4_G64_FP16 ? 131072 : 248320;
        const std::int32_t input_rows =
            qtype == QType::Q5_G64_FP16 ? 2560 : 5120;
        const std::size_t plain =
            linear_topk_workspace_capacity_bytes(qtype, head_rows, input_rows, 12, 12);
        const std::size_t explicit_off =
            linear_topk_workspace_capacity_bytes(qtype, head_rows, input_rows, 12, 12, false);
        const std::size_t with_tail =
            linear_topk_workspace_capacity_bytes(qtype, head_rows, input_rows, 12, 12, true);
        check(plain == explicit_off, "default capacity equals explicit with_log_z_tail=false");
        check(with_tail > plain, "with_log_z_tail=true reserves the per-producer partials");
    }
    // The public overloads default `log_z_tail` to nullptr: taking the 8-argument function type
    // and calling through it with 7 arguments is not possible for a default argument, so this
    // is a compile-time check that the declared parameter exists with the documented type.
    using FullHeadFn = void (*)(const ninfer::Tensor&, const ninfer::Weight&, std::int32_t,
                                ninfer::Tensor&, ninfer::Tensor&, ninfer::WorkspaceArena&,
                                cudaStream_t, ninfer::Tensor*);
    using OptimizedFn = void (*)(const ninfer::Tensor&, const ninfer::Weight&,
                                 const ninfer::Tensor&, ninfer::Tensor&, ninfer::Tensor&,
                                 ninfer::WorkspaceArena&, cudaStream_t, ninfer::Tensor*);
    FullHeadFn full = &ninfer::ops::linear_topk;
    OptimizedFn optimized = &ninfer::ops::linear_topk;
    check(full != nullptr && optimized != nullptr, "linear_topk overloads expose Tensor* log_z_tail");
}

} // namespace

int main() {
    test_direct_and_bruteforce();
    test_valid_rows_excluded();
    test_tail_floor();
    test_chunked_partials_and_columns();
    test_api_and_workspace_flag();
    if (g_fail == 0) {
        std::printf("linear_topk_logz_test: OK (%d checks: reference formula vs brute force, "
                    "valid rows, tail floor, chunked producer partials, U<16 columns, workspace "
                    "flag)\n",
                    g_checks);
    } else {
        std::printf("linear_topk_logz_test: %d failure(s) of %d checks\n", g_fail, g_checks);
    }
    return g_fail == 0 ? 0 : 1;
}
