#pragma once

// T16 task-79: reference half of the optional linear_topk `log_z_tail` output used by the
// DFlash2 Tree-16 selector tail sink (NINFER_DF2_TREE16_SINK). For one column the contract is:
//
//   m       = max over valid vocabulary rows v of logit[v]
//   s_all   = sum over valid vocabulary rows v of exp(logit[v] - m)
//   s_top   = sum over the 16 returned top scores j of exp(score[j] - m)
//   tail    = max(s_all - s_top, 1e-7 * max(s_all, 1e-30))
//   log_z_tail = m + log(tail)
//
// The head kernels already scan every vocabulary row to build their top-16 partial keys; they
// accumulate (m, s_all) online in the same pass (no dense logits tensor is materialized) and the
// finalize kernel combines the per-producer partials with the merged top-16 scores using exactly
// the helpers below. Keeping the finish arithmetic here means the host reference test covers the
// production formula (the device warp reductions only feed it the same (m, s_all) quantities).

#include <cmath>
#include <cstdint>

#if defined(__CUDACC__)
#define NINFER_LINEAR_TOPK_LSE_HD __host__ __device__
#else
#define NINFER_LINEAR_TOPK_LSE_HD
#endif

namespace ninfer::ops::detail {

// Adds one value `v` to an online (max, sumexp) accumulation (`m` starts at -INFINITY, `s` at 0;
// a non-finite value is ignored, matching the top-k's exclusion of invalid physical rows).
NINFER_LINEAR_TOPK_LSE_HD inline void linear_topk_lse_accumulate(double& m, double& s,
                                                                  double v) {
    if (!(v > -INFINITY)) { return; }
    if (!(m > -INFINITY)) {
        m = v;
        s = 1.0;
        return;
    }
    if (v > m) {
        s = s * ::exp(m - v) + 1.0;
        m = v;
    } else {
        s += ::exp(v - m);
    }
}

// Merges a partial (om, os) into the running (m, s): m = max(m, om), s rescaled to the new max.
NINFER_LINEAR_TOPK_LSE_HD inline void linear_topk_lse_merge(double& m, double& s, double om,
                                                             double os) {
    if (!(om > -INFINITY)) { return; }
    if (!(m > -INFINITY)) {
        m = om;
        s = os;
        return;
    }
    if (om > m) {
        s = s * ::exp(m - om) + os;
        m = om;
    } else {
        s += os * ::exp(om - m);
    }
}

// Final per-column value from the full-vocabulary (m, s_all) and the merged top-16 scores
// (`top_scores[j]` is the score of rank j for this column). Returns -inf when there is no valid
// row (cannot happen for the supported profiles, but keeps the fallback well-defined). The
// 1e-7 * s_all floor covers the exact-top-16 case (s_all == s_top, tail == 0) so that
// log_z_tail is always finite and far below the top scores.
NINFER_LINEAR_TOPK_LSE_HD inline float linear_topk_log_z_tail_finish(double m, double s_all,
                                                                     const float* top_scores,
                                                                     int n_top) {
    if (!(m > -INFINITY)) { return -INFINITY; }
    double s_top = 0.0;
    for (int j = 0; j < n_top; ++j) {
        const double v = static_cast<double>(top_scores[j]);
        if (v > -INFINITY) { s_top += ::exp(v - m); }
    }
    const double floor = 1e-7 * (s_all > 1e-30 ? s_all : 1e-30);
    double tail          = s_all - s_top;
    if (!(tail > floor)) { tail = floor; }
    return static_cast<float>(m + ::log(tail));
}

} // namespace ninfer::ops::detail

#undef NINFER_LINEAR_TOPK_LSE_HD
