#include "ops/gated_residual/kernel/fused_gr.cuh"

#include "core/device.h"

#include <stdexcept>

namespace ninfer::ops::detail::hc::fused {
namespace {

template <int Width>
void down_launch(const Args& args, cudaStream_t stream) {
    if (args.rank > 256) {
        throw std::invalid_argument("fused_gr: the ranked pair exceeds the compiled 256 rows");
    }
    gr_down_kernel<Width><<<1, 256, 0, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

template <int Width>
void up_launch(const UpArgs& args, cudaStream_t stream) {
    if (args.rank > 256) {
        throw std::invalid_argument("fused_gr: the ranked up matrix exceeds 256 rows");
    }
    gr_up_kernel<Width><<<1, 256, 0, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void launch_fused_gr_down(const Args& args, cudaStream_t stream) {
    if (args.width == 2048) return down_launch<2048>(args, stream);
    throw std::invalid_argument("fused_gr: only the 2048-wide geometry is instantiated");
}

void launch_fused_gr_up(const UpArgs& args, cudaStream_t stream) {
    if (args.width == 2048) return up_launch<2048>(args, stream);
    throw std::invalid_argument("fused_gr: only the 2048-wide geometry is instantiated");
}

} // namespace ninfer::ops::detail::hc::fused
