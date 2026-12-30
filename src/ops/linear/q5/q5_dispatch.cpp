#include "ops/linear/q5/q5_dispatch.h"
#include "ops/linear/q5/q5_shapes.h"
#include <array>
#include <cstdlib>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {
struct ShapeEntry {
    std::int32_t n, k;
    Q5Launch (*select)(std::int32_t);
};

constexpr std::array kShapes{
    ShapeEntry{1024, 5120, select_q5_n1024_k5120},   ShapeEntry{6144, 5120, select_q5_n6144_k5120},
    ShapeEntry{7168, 5120, select_q5_n7168_k5120},   ShapeEntry{5120, 6144, select_q5_n5120_k6144},
    ShapeEntry{5120, 17408, select_q5_n5120_k17408}, ShapeEntry{1152, 1152, select_q5_n1152_k1152},
    ShapeEntry{1152, 4304, select_q5_n1152_k4304},
};

// Opt-in (NINFER_Q5_C8): the small-T SIMT route's 8-column tile for the vocabulary head only.
// With T=5..8 the historical C4 selection launches two CTAs per row (blockIdx.y = 0,1) and
// streams each row's Q5 payload twice; C8 covers all eight columns in one CTA so every row is
// loaded once. Per-column dot and K order are unchanged, so the output stays bit-exact.
// nsys (4k C8) measured the head at 0.747 -> 0.496 ms/round (-34%). The other Qwen4 Q5 decode
// projection, [2048,4096], has only 512 C4 CTAs vs 256 C8 CTAs; there C8 drops occupancy from
// 32 to 24 warps/SM and measured slower (0.402 -> 0.599 ms/round), so it stays on C4. Default off.
bool q5_simt_c8_enabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("NINFER_Q5_C8");
        return value != nullptr && *value != '\0' && value[0] != '0';
    }();
    return enabled;
}

Q5Launch q5_simt_small_t(std::int32_t t) {
    if (t > 4 && t <= 8 && q5_simt_c8_enabled()) return launch_q5_simt_r8_c8;
    return launch_q5_simt_r8_c4;
}

// v2 RTX 4090 (sm_89) tuned dispatch for large-T prefill. The v3 shape
// table was tuned on RTX 5090 and its q5_a16_mma ran 13% slower per
// launch. For T > 128 (prefill chunk), route to the v2 rowsplit GEMM
// kernels which use the same column-tile-major CTA order and balanced
// warp tiles that made the FFN and attn_input ports faster.
Q5Launch select_q5_v2_prefill(std::int32_t n, std::int32_t k, std::int32_t t) {
    switch (k) {
    case 5120:
        switch (n) {
        case 1024: case 6144: case 7168:
            if (t <= 16) return launch_q5_small_t_mma;
            if (t <= 64) return launch_q5_mma_r64_c32;
            if (t <= 128) return launch_q5_mma_r64_c64;
            return launch_q5_mma_r64_c128;
        default: break;
        }
        break;
    case 6144:
        if (n == 5120) {
            if (t <= 16) return launch_q5_small_t_mma;
            if (t <= 64) return launch_q5_mma_r64_c32;
            if (t <= 128) return launch_q5_mma_r64_c64;
            return launch_q5_mma_r64_c128;
        }
        // Qwen4Exp GDN output [2560,6144] (the attention output shares this shape). K = 6144 is a
        // whole number of 64-wide K tiles and 2560 % 64 == 0, so the two shape-generic routes
        // admit it: SIMT for the small token counts, the row-tiled MMA for the rest.
        if (n == 2560) {
            if (t <= 8) {
                // The 36 per-token calls over 12 layers x {q,k,v} are latency-bound at 20 warps/SM
                // (320 CTAs); NINFER_Q5_R4 halves the rows per CTA so the same dots run from 640
                // CTAs. Bit-identical: only the CTA shape changes, not the per-row K order.
                static const bool r4 = [] {
                    const char* value = std::getenv("NINFER_Q5_R4");
                    return value != nullptr && *value != '\0' && value[0] != '0';
                }();
                return r4 ? launch_q5_simt_r4_c4 : launch_q5_simt_r8_c4;
            }
            return launch_q5_mma_r64_c128;
        }
        break;
    case 17408:
        if (n == 5120) {
            if (t <= 16) return launch_q5_small_t_mma;
            if (t <= 64) return launch_q5_mma_r64_c32;
            if (t <= 128) return launch_q5_mma_r64_c64;
            return launch_q5_mma_r64_c128;
        }
        break;
    case 1152:
        if (n == 1152 && t >= 4 && t <= 131072 && (t % 4) == 0) {
            if (t <= 76) return launch_q5_simt_r8_c4;
            return launch_q5_mma_r64_c128;
        }
        break;
    case 4304:
        if (n == 1152 && t >= 4 && t <= 131072 && (t % 4) == 0) {
            if (t <= 120) return launch_q5_simt_r8_c4;
            return launch_q5_mma_r64_c128;
        }
        break;
    // Qwen4-35B-A3B (H = 2048) output projections on the normalized prefill path, where the
    // mixer's output is a plain linear instead of a residual add: the 30 GDN ssm_out weights are
    // Q5_G64 [2048,4096] and layer 40's attention output is GGML_Q5_K [2048,4096]. K = 4096 is
    // 64 whole 64-wide K groups and N = 2048 = 32 x 64 = 16 x 128, so the row-tiled MMA route
    // (64-row tiles) and the T <= 8 SIMT route (8-row CTAs) both tile exactly; this is the same
    // shape-generic pair the Qwen4Exp 2560x6144 GDN output takes, no new kernel instance.
    case 4096:
        if (n == 2048) {
            if (t <= 8) return launch_q5_simt_r8_c4;
            return launch_q5_mma_r64_c128;
        }
        break;
    // Qwen4-35B-A3B vocabulary head [248320,2048]. K = 2048 is 32 whole 64-wide K groups, and
    // N = 248320 = 64 * 3880 = 8 * 31040, so both shape-generic routes tile the head exactly:
    // SIMT takes the T <= 8 end, the row-tiled MMA the rest, the same split the K = 2560 head
    // uses. No new kernel instance is involved.
    case 2048:
        if (n == 248320) {
            if (t <= 8) return q5_simt_small_t(t);
            return launch_q5_mma_r64_c128;
        }
        break;
    // port (sm_89): Qwen4Exp's shared expert, which the split MoE form runs on its own. The two
    // gene matrices are shape-generic routes (rows from the output, K from the activation), so no
    // new kernel instance is needed: SIMT serves the small token counts Decode and short prompts
    // pay, the row-tiled MMA the rest. Both require N % 64 == 0 (640, 2560) and K % 64 == 0.
    case 2560:
        if (n == 640) {
            if (t <= 8) return launch_q5_simt_r8_c4;
            return launch_q5_mma_r64_c128;
        }
        // Qwen4Exp GDN value [6144,2560]: the same shape-generic pair of routes.
        if (n == 6144) {
            if (t <= 8) return launch_q5_simt_r8_c4;
            return launch_q5_mma_r64_c128;
        }
        // Qwen4Exp QSA value [512,2560] (the artifact stores this one in Q5, not Q4): N = 512
        // is a whole number of 64-row tiles, so the same two shape-generic routes admit it. The
        // projection is small (800 KiB of codes and high bits), so the 64-row MMA tile is the
        // decode-latency route and SIMT the small-T one, exactly as for the sibling 640/6144 rows.
        if (n == 512) {
            if (t <= 8) return launch_q5_simt_r8_c4;
            return launch_q5_mma_r64_c128;
        }
        // Qwen4Exp vocabulary head [248320,2560]: the artifact's largest Q5 matrix (398 MiB of
        // codes/high bits over 40 whole 64-wide K groups). N = 248320 = 64 * 3880 = 8 * 31040, so
        // both shape-generic routes tile it exactly and no partial row tile is left over; the
        // 1940/970 splits only matter to kernels that quantize by 128/256, which these two do not.
        // The head runs at T = 1 for every decoded token and once per prefill column, so SIMT takes
        // the small-T end and the row-tiled MMA the rest, exactly as for the sibling K = 2560
        // projections above.
        if (n == 248320) {
            if (t <= 8) return q5_simt_small_t(t);
            return launch_q5_mma_r64_c128;
        }
        // Qwen4Exp PLE: the n-gram projection is one [12800,2560] parent whose first 10240 rows
        // are the four key streams and whose last 2560 are the shared value. 12800 = 64 * 200 and
        // K = 2560 is 40 whole 64-wide groups, so the same two shape-generic routes serve it with
        // no partial row tile: SIMT at the small-T end (one column per decoded token) and the
        // row-tiled MMA for prefill columns. No new kernel instance is involved.
        if (n == 12800) {
            if (t <= 8) return launch_q5_simt_r8_c4;
            return launch_q5_mma_r64_c128;
        }
        // MTP tier-0 draft-vocabulary prefix heads are strict row slices of the Qwen4Exp
        // [248320,2560] proposal head. The two Q5 routes above are shape-generic over whole
        // 64-row tiles (K=2560 is 40 whole groups), so any 64-row prefix needs no new kernel
        // instance. Unknown shapes still have no route and keep their diagnostic.
        if (n > 0 && (n % 64) == 0) {
            if (t <= 8) return launch_q5_simt_r8_c4;
            return launch_q5_mma_r64_c128;
        }
        break;
    case 640:
        if (n == 2560) {
            if (t <= 8) return launch_q5_simt_r8_c4;
            return launch_q5_mma_r64_c128;
        }
        break;
    default: break;
    }
    return nullptr;  // Fall back to v3 shape table.
}
} // namespace

Q5Launch select_q5_a16_launch(std::int32_t n, std::int32_t k, std::int32_t t) {
    if (t <= 0) throw std::invalid_argument("q5 linear: T must be positive");
    // sm_89: consult the v2-tuned dispatch at EVERY T first. nsys on the MTP
    // decode rounds showed the v3 RTX 5090 shape-table kernels (a16 sliced-k/
    // simt) run ~10% slower per round than the v2 small_t/mma family; the v3
    // shape table only serves shapes the v2 dispatch rejects.
    if (auto v2 = select_q5_v2_prefill(n, k, t)) return v2;
    for (const auto& entry : kShapes) {
        if (entry.n == n && entry.k == k) return entry.select(t);
    }
    throw std::invalid_argument("q5 linear: unsupported shape");
}

Q5Launch select_q5_launch(std::int32_t n, std::int32_t k, std::int32_t t, LinearPolicy policy) {
    if (!valid_linear_policy(policy)) throw std::invalid_argument("q5 linear: unsupported policy");
    return select_q5_a16_launch(n, k, t);
}

void q5_dispatch(const Tensor& x, const Weight& weight, Tensor& out, LinearPolicy policy,
                 cudaStream_t stream) {
    // port (sm_89): which column widths the model actually asks for. The 16-row tile experiment
    // moved the PREFILL number by 2.3x while only changing the cols<=8 arm, which can only happen if
    // a prompt's forwards are one column wide - a claim worth one counter before anyone acts on it.
    // Three buckets: T=1, T in 2..8, T>8; and the widest T seen. Nothing allocates, nothing branches
    // on it; NINFER_Q5_T_TRACE gates the print only.
    if (std::getenv("NINFER_Q5_T_TRACE") != nullptr) {
        static std::uint64_t one = 0, few = 0, many = 0;
        static std::int32_t widest = 0;
        static std::uint64_t calls = 0;
        const std::int32_t t = x.ne[1];
        ++calls;
        if (t == 1) {
            ++one;
        } else if (t <= 8) {
            ++few;
        } else {
            ++many;
        }
        widest = std::max(widest, t);
        if (calls % 256 == 0) {
            std::fprintf(stderr, "[q5t] calls=%llu t1=%llu t2_8=%llu t_gt8=%llu widest=%d\n",
                         static_cast<unsigned long long>(calls),
                         static_cast<unsigned long long>(one), static_cast<unsigned long long>(few),
                         static_cast<unsigned long long>(many), widest);
            std::fflush(stderr);
        }
    }
    select_q5_launch(weight.n, weight.k, x.ne[1], policy)(x, weight, out, stream);
}
} // namespace ninfer::ops::detail
