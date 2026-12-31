#include "ops/gated_residual/kernel/fused_gr.cuh"

#include "core/device.h"

#include <stdexcept>

namespace ninfer::ops::detail::hc::fused {
namespace {

template <int Width>
void down_launch(const Args& args, cudaStream_t stream) {
    if (args.rank > hc::kMaxRank) {
        throw std::invalid_argument("fused_gr: the ranked pair exceeds the compiled 320 rows");
    }
    gr_down_kernel<Width><<<1, 256, 0, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

template <int Width>
void up_launch(const UpArgs& args, cudaStream_t stream) {
    if (args.rank > hc::kMaxRank) {
        throw std::invalid_argument("fused_gr: the ranked up matrix exceeds 320 rows");
    }
    gr_up_kernel<Width><<<1, 256, 0, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void launch_fused_gr_down(const Args& args, cudaStream_t stream) {
    if (args.width == 2048) return down_launch<2048>(args, stream);
    if (args.width == 2560) return down_launch<2560>(args, stream);
    throw std::invalid_argument("fused_gr: width is not instantiated (2048 or 2560)");
}

void launch_fused_gr_up(const UpArgs& args, cudaStream_t stream) {
    if (args.width == 2048) return up_launch<2048>(args, stream);
    if (args.width == 2560) return up_launch<2560>(args, stream);
    throw std::invalid_argument("fused_gr: width is not instantiated (2048 or 2560)");
}

} // namespace ninfer::ops::detail::hc::fused
