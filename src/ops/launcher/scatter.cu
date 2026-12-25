#include "ops/launcher/scatter.h"

#include "ops/kernel/scatter.cuh"
#include "core/device.h"

#include <cstdint>
#include <algorithm>
#include <stdexcept>

namespace ninfer::ops::detail {

void scatter_launch(const Tensor& src, const Tensor& indices, Tensor& dst, cudaStream_t stream,
                    std::int64_t destination_slot_stride_bytes) {
    constexpr int block        = 256;
    constexpr int vector_block = 128;
    const int d                = src.ne[0];
    const int vision           = src.ne[1];
    const auto src_addr        = reinterpret_cast<std::uintptr_t>(src.data);
    const auto dst_addr        = reinterpret_cast<std::uintptr_t>(dst.data);
    if (destination_slot_stride_bytes < 0 ||
        (destination_slot_stride_bytes != 0 &&
         (destination_slot_stride_bytes % static_cast<std::int64_t>(sizeof(__nv_bfloat16)) != 0 ||
          destination_slot_stride_bytes <
              static_cast<std::int64_t>(d) * static_cast<std::int64_t>(sizeof(__nv_bfloat16))))) {
        throw std::invalid_argument("scatter: invalid destination slot stride");
    }
    const std::int64_t dst_col_bytes =
        destination_slot_stride_bytes != 0
            ? destination_slot_stride_bytes
            : static_cast<std::int64_t>(d) * static_cast<std::int64_t>(sizeof(__nv_bfloat16));
    if ((d % 8) == 0 && ((src_addr | dst_addr) & 0xfu) == 0) {
        if (dst_col_bytes % 16 != 0) {
            throw std::invalid_argument("scatter: vector destination slot stride must be 16-byte aligned");
        }
        scatter_bf16x8_kernel<<<vision, vector_block, 0, stream>>>(
            static_cast<const uint4*>(src.data), static_cast<const std::int32_t*>(indices.data),
            static_cast<uint4*>(dst.data), d / 8,
            static_cast<std::int64_t>(dst_col_bytes / 16));
    } else if ((d & 1) == 0 && ((src_addr | dst_addr) & 0x3u) == 0) {
        if (dst_col_bytes % 4 != 0) {
            throw std::invalid_argument("scatter: x2 destination slot stride must be 4-byte aligned");
        }
        scatter_bf16x2_kernel<<<vision, block, 0, stream>>>(
            static_cast<const __nv_bfloat162*>(src.data),
            static_cast<const std::int32_t*>(indices.data), static_cast<__nv_bfloat162*>(dst.data),
            d / 2, dst_col_bytes / 4);
    } else {
        scatter_scalar_kernel<<<vision, block, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(src.data),
            static_cast<const std::int32_t*>(indices.data), static_cast<__nv_bfloat16*>(dst.data),
            d, dst_col_bytes / static_cast<std::int64_t>(sizeof(__nv_bfloat16)));
    }
    CUDA_CHECK(cudaGetLastError());
}

void scatter_bf16_batch_launch(const Tensor& source, const Tensor& lanes,
                               const Tensor& valid_columns, Tensor& destination,
                               cudaStream_t stream) {
    constexpr int block = kScatterBatchThreads;
    // Keep a grid-stride feature loop beyond CUDA's z-dimension limit.
    const int feature_tiles = std::min((source.ne[0] / 8 + block - 1) / block, 65535);
    const dim3 grid(source.ne[1], source.ne[2], feature_tiles);
    scatter_bf16_batch_kernel<<<grid, block, 0, stream>>>(
        static_cast<const uint4*>(source.data), static_cast<const std::int32_t*>(lanes.data),
        static_cast<const std::int32_t*>(valid_columns.data), static_cast<uint4*>(destination.data),
        source.ne[0] / 8, source.ne[1],
        destination.nb[1] / static_cast<std::int64_t>(sizeof(uint4)),
        destination.nb[2] / static_cast<std::int64_t>(sizeof(uint4)));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
