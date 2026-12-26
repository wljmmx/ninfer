#include "ops/linear/q5/q5_launch.h"

#include "core/device.h"
#include "ops/linear/q5/q5_small_t_mma.cuh"

#include <array>
#include <cstddef>
#include <stdexcept>
#include <utility>

namespace ninfer::ops::detail {
namespace {

using Geom1024x5120  = Q5SmallTGeometry<1024, 5120>;
using Geom6144x5120  = Q5SmallTGeometry<6144, 5120>;
using Geom7168x5120  = Q5SmallTGeometry<7168, 5120>;
using Geom5120x6144  = Q5SmallTGeometry<5120, 6144>;
using Geom5120x17408 = Q5SmallTGeometry<5120, 17408>;
using Geom2560x6144  = Q5SmallTGeometry<2560, 6144>;
using Geom2048x4096  = Q5SmallTGeometry<2048, 4096>;

template <class Geometry, int TileTokens, int ActiveTokens>
void launch_exact(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    using Schedule = Q5SmallTSchedule;
    constexpr int kBlocks =
        (Geometry::kOutputRows + Schedule::kRowsPerCta - 1) / Schedule::kRowsPerCta;
    const auto in_ld  = static_cast<std::int32_t>(x.nb[1] / sizeof(__nv_bfloat16));
    const auto out_ld = static_cast<std::int32_t>(out.nb[1] / sizeof(__nv_bfloat16));

    q5_small_t_mma_kernel<Geometry, TileTokens, ActiveTokens>
        <<<kBlocks, Schedule::kThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const std::uint8_t*>(weight.qdata),
            static_cast<const std::uint8_t*>(weight.qhigh),
            static_cast<const std::uint8_t*>(weight.scales),
            static_cast<__nv_bfloat16*>(out.data), in_ld, out_ld);
    CUDA_CHECK(cudaGetLastError());
}

template <class Geometry, std::size_t... Offsets>
constexpr auto make_launchers(std::index_sequence<Offsets...>) {
    return std::array<Q5Launch, sizeof...(Offsets)>{
        &launch_exact<Geometry,
                      ((1 + static_cast<int>(Offsets)) <= 8 ? 8 : 16),
                      1 + static_cast<int>(Offsets)>...};
}

constexpr auto kLaunchers1024x5120 =
    make_launchers<Geom1024x5120>(std::make_index_sequence<16>{});
constexpr auto kLaunchers6144x5120 =
    make_launchers<Geom6144x5120>(std::make_index_sequence<16>{});
constexpr auto kLaunchers7168x5120 =
    make_launchers<Geom7168x5120>(std::make_index_sequence<16>{});
constexpr auto kLaunchers5120x6144 =
    make_launchers<Geom5120x6144>(std::make_index_sequence<16>{});
constexpr auto kLaunchers5120x17408 =
    make_launchers<Geom5120x17408>(std::make_index_sequence<16>{});

template <class Geometry, int TileTokens, int ActiveTokens>
void launch_residual_exact(const Tensor& x, const Weight& weight, Tensor& out,
                           cudaStream_t stream) {
    using Schedule = Q5SmallTSchedule;
    constexpr int kBlocks =
        (Geometry::kOutputRows + Schedule::kRowsPerCta - 1) / Schedule::kRowsPerCta;
    const auto in_ld  = static_cast<std::int32_t>(x.nb[1] / sizeof(__nv_bfloat16));
    const auto out_ld = static_cast<std::int32_t>(out.nb[1] / sizeof(__nv_bfloat16));
    constexpr int kSplits = 2;
    const dim3 grid(static_cast<unsigned>(kBlocks), static_cast<unsigned>(kSplits), 1u);
    const Q5SmallTMmaResidualAtomicEpilogue epilogue{};

    q5_small_t_mma_kernel<Geometry, TileTokens, ActiveTokens, Q5SmallTMmaResidualAtomicEpilogue,
                          Q5SmallTMmaIdentityRows, kSplits>
        <<<grid, Schedule::kThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const std::uint8_t*>(weight.qdata),
            static_cast<const std::uint8_t*>(weight.qhigh),
            static_cast<const std::uint8_t*>(weight.scales),
            static_cast<__nv_bfloat16*>(out.data), in_ld, out_ld, epilogue);
    CUDA_CHECK(cudaGetLastError());
}

// Deterministic residual: KSplits=1 (one block per output location) with the
// non-atomic Q5SmallTMmaResidualEpilogue (single-writer, FP32 add then one BF16
// round, matching the T=1 GEMV and all other Q5 linear_add routes). The atomic
// version (KSplits=2) is faster but its bf16x2 atomicAdd ordering varies run to
// run, making spec acc non-deterministic. KSplits=1 trades K-dimension
// parallelism for determinism — each block processes all groups.
template <class Geometry, int TileTokens, int ActiveTokens>
void launch_residual_deterministic(const Tensor& x, const Weight& weight, Tensor& out,
                                    cudaStream_t stream) {
    using Schedule = Q5SmallTSchedule;
    constexpr int kBlocks =
        (Geometry::kOutputRows + Schedule::kRowsPerCta - 1) / Schedule::kRowsPerCta;
    const auto in_ld  = static_cast<std::int32_t>(x.nb[1] / sizeof(__nv_bfloat16));
    const auto out_ld = static_cast<std::int32_t>(out.nb[1] / sizeof(__nv_bfloat16));
    constexpr int kSplits = 1;
    const dim3 grid(static_cast<unsigned>(kBlocks), 1u, 1u);
    const Q5SmallTMmaResidualEpilogue epilogue{};

    q5_small_t_mma_kernel<Geometry, TileTokens, ActiveTokens, Q5SmallTMmaResidualEpilogue,
                          Q5SmallTMmaIdentityRows, kSplits>
        <<<grid, Schedule::kThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const std::uint8_t*>(weight.qdata),
            static_cast<const std::uint8_t*>(weight.qhigh),
            static_cast<const std::uint8_t*>(weight.scales),
            static_cast<__nv_bfloat16*>(out.data), in_ld, out_ld, epilogue);
    CUDA_CHECK(cudaGetLastError());
}

template <class Geometry, std::size_t... Offsets>
constexpr auto make_residual_launchers(std::index_sequence<Offsets...>) {
    return std::array<Q5Launch, sizeof...(Offsets)>{
        &launch_residual_exact<Geometry,
                               ((1 + static_cast<int>(Offsets)) <= 8 ? 8 : 16),
                               1 + static_cast<int>(Offsets)>...};
}

constexpr auto kResidualLaunchers5120x6144 =
    make_residual_launchers<Geom5120x6144>(std::make_index_sequence<16>{});
constexpr auto kResidualLaunchers5120x17408 =
    make_residual_launchers<Geom5120x17408>(std::make_index_sequence<16>{});

// Deterministic residual launchers (KSplits=1, non-atomic __hadd epilogue).
template <class Geometry, std::size_t... Offsets>
constexpr auto make_residual_deterministic_launchers(std::index_sequence<Offsets...>) {
    return std::array<Q5Launch, sizeof...(Offsets)>{
        &launch_residual_deterministic<Geometry,
                               ((1 + static_cast<int>(Offsets)) <= 8 ? 8 : 16),
                               1 + static_cast<int>(Offsets)>...};
}

constexpr auto kResidualDeterministic5120x6144 =
    make_residual_deterministic_launchers<Geom5120x6144>(std::make_index_sequence<16>{});
constexpr auto kResidualDeterministic5120x17408 =
    make_residual_deterministic_launchers<Geom5120x17408>(std::make_index_sequence<16>{});
// Qwen4Exp GDN output (H = 2560): same 16-row CTAs (2560 = 160 x 16) over 12 whole
// 512-wide K groups, so the KSplits = 1 deterministic residual partition is exact.
constexpr auto kResidualDeterministic2560x6144 =
    make_residual_deterministic_launchers<Geom2560x6144>(std::make_index_sequence<16>{});
// Qwen4-35B-A3B output projections (H = 2048): 4096 = 8 whole 512-wide K groups, so the
// KSplits = 1 deterministic residual partition is exact (8 % 1 == 0) and the 16-row CTAs
// cover 2048 = 128 x 16. Same kernel schedule and epilogue as the 2560 row; only the
// geometry constants change.
constexpr auto kResidualDeterministic2048x4096 =
    make_residual_deterministic_launchers<Geom2048x4096>(std::make_index_sequence<16>{});

} // namespace

void launch_q5_small_t_mma(const Tensor& x, const Weight& weight, Tensor& out,
                           cudaStream_t stream) {
    const int t = x.ne[1];
    if (t < 1 || t > 16) {
        throw std::invalid_argument("q5 small-t mma: unsupported token count");
    }

    const std::size_t idx = static_cast<std::size_t>(t - 1);

    if (weight.n == 1024 && weight.k == 5120) {
        kLaunchers1024x5120[idx](x, weight, out, stream);
        return;
    }
    if (weight.n == 6144 && weight.k == 5120) {
        kLaunchers6144x5120[idx](x, weight, out, stream);
        return;
    }
    if (weight.n == 7168 && weight.k == 5120) {
        kLaunchers7168x5120[idx](x, weight, out, stream);
        return;
    }
    if (weight.n == 5120 && weight.k == 6144) {
        kLaunchers5120x6144[idx](x, weight, out, stream);
        return;
    }
    if (weight.n == 5120 && weight.k == 17408) {
        kLaunchers5120x17408[idx](x, weight, out, stream);
        return;
    }

    throw std::invalid_argument("q5 small-t mma: unsupported shape");
}

void launch_q5_linear_add_small_t_mma(const Tensor& x, const Weight& weight, Tensor& residual_out,
                                      cudaStream_t stream) {
    const int t = x.ne[1];
    if (t < 1 || t > 16) {
        throw std::invalid_argument("q5 small-t mma linear_add: unsupported token count");
    }

    const std::size_t idx = static_cast<std::size_t>(t - 1);

    if (weight.n == 5120 && weight.k == 6144) {
        kResidualLaunchers5120x6144[idx](x, weight, residual_out, stream);
        return;
    }
    if (weight.n == 5120 && weight.k == 17408) {
        kResidualLaunchers5120x17408[idx](x, weight, residual_out, stream);
        return;
    }

    throw std::invalid_argument("q5 small-t mma linear_add: unsupported shape");
}

void launch_q5_linear_add_small_t_mma_deterministic(const Tensor& x, const Weight& weight,
                                                     Tensor& residual_out, cudaStream_t stream) {
    const int t = x.ne[1];
    if (t < 1 || t > 16) {
        throw std::invalid_argument("q5 small-t mma linear_add deterministic: unsupported token count");
    }

    const std::size_t idx = static_cast<std::size_t>(t - 1);

    if (weight.n == 5120 && weight.k == 6144) {
        kResidualDeterministic5120x6144[idx](x, weight, residual_out, stream);
        return;
    }
    if (weight.n == 2560 && weight.k == 6144) {
        kResidualDeterministic2560x6144[idx](x, weight, residual_out, stream);
        return;
    }
    if (weight.n == 2048 && weight.k == 4096) {
        kResidualDeterministic2048x4096[idx](x, weight, residual_out, stream);
        return;
    }
    if (weight.n == 5120 && weight.k == 17408) {
        kResidualDeterministic5120x17408[idx](x, weight, residual_out, stream);
        return;
    }

    throw std::invalid_argument("q5 small-t mma linear_add deterministic: unsupported shape");
}

} // namespace ninfer::ops::detail
