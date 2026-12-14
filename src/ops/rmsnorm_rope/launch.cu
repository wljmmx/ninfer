#include "ops/rmsnorm_rope/launch.h"

#include "core/device.h"
#include "ops/rmsnorm_rope/kernel.cuh"

#include <cstdint>

namespace ninfer::ops::detail {
namespace {

template <bool Pair>
void launch_fixed(const Tensor& positions, const Tensor* q_norm_weight, const Tensor& k_norm_weight,
                  Tensor* q, Tensor& k, float rope_theta, std::int32_t tokens,
                  std::int32_t q_heads, std::int32_t kv_heads, cudaStream_t stream) {
    // ceil(q_heads / 8) query CTAs plus one key CTA; every CTA runs eight warps (one head each) and
    // stands the unused warps down after staging.
    const std::int32_t query_groups = (q_heads + 7) / 8;
    const dim3 grid(tokens, Pair ? query_groups + 1 : 1);
    rmsnorm_rope_d128_kernel<Pair><<<grid, 256, 0, stream>>>(
        static_cast<const std::int32_t*>(positions.data),
        q_norm_weight == nullptr ? nullptr : static_cast<const __nv_bfloat16*>(q_norm_weight->data),
        static_cast<const __nv_bfloat16*>(k_norm_weight.data),
        q == nullptr ? nullptr : static_cast<__nv_bfloat16*>(q->data),
        static_cast<__nv_bfloat16*>(k.data), rope_theta, q_heads, kv_heads, query_groups);
}

} // namespace

void rmsnorm_rope_pair_launch(const Tensor& positions, const Tensor& q_norm_weight,
                              const Tensor& k_norm_weight, Tensor& q, Tensor& k, float rope_theta,
                              std::int32_t tokens, std::int32_t q_heads, std::int32_t kv_heads,
                              cudaStream_t stream) {
    // The query head groups expose parallelism even at short block widths.
    launch_fixed<true>(positions, &q_norm_weight, k_norm_weight, &q, k, rope_theta, tokens, q_heads,
                       kv_heads, stream);
    CUDA_CHECK(cudaGetLastError());
}

void rmsnorm_rope_single_launch(const Tensor& positions, const Tensor& norm_weight, Tensor& x,
                                float rope_theta, std::int32_t tokens, std::int32_t kv_heads,
                                cudaStream_t stream) {
    // One warp owns each K head while the CTA shares one coefficient table.
    launch_fixed<false>(positions, nullptr, norm_weight, nullptr, x, rope_theta, tokens, 0,
                        kv_heads, stream);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
