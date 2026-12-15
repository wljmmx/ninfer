#include "ops/softmax_attention/qsa/kv_stream.h"
#include "ops/softmax_attention/qsa/kv_stream_host_tier.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace ninfer::ops::detail::qsa;

namespace {
std::vector<std::uint8_t> pattern(std::uint64_t block, std::uint64_t bytes) {
    std::vector<std::uint8_t> out(static_cast<std::size_t>(bytes));
    for (std::uint64_t i = 0; i < bytes; ++i)
        out[static_cast<std::size_t>(i)] = static_cast<std::uint8_t>((block * 53 + i * 9 + 7) & 0xff);
    return out;
}
int fail(const char* what) {
    std::cerr << "kv stream host upload: FAIL: " << what << '\n';
    return 1;
}
} // namespace

int main() {
    try {
        constexpr std::uint64_t n = 8, bytes = 16, slots = 8, window = 4;
        KvStreamDeviceState state(static_cast<std::int32_t>(n), static_cast<std::int32_t>(slots), bytes);
        KvStreamHostTier host(n, bytes, window);
        for (std::uint64_t b = 0; b < n; ++b) {
            const auto p = pattern(b, bytes);
            host.write_backing_block(b, p.data());
        }
        if (cudaMemset(state.slots(), 0xa5, slots * bytes) != cudaSuccess)
            return fail("slot init");
        if (cudaDeviceSynchronize() != cudaSuccess) return fail("sync init");
        const auto map = state.map();

        auto set_misses = [&](const std::vector<std::int32_t>& blocks,
                              const std::vector<std::int32_t>& dest,
                              std::int32_t overflow) -> bool {
            std::int32_t ctl[8]{};
            ctl[0] = 1;
            ctl[2] = static_cast<std::int32_t>(blocks.size());
            ctl[3] = overflow;
            if (cudaMemcpy(map.ctl, ctl, sizeof(ctl), cudaMemcpyHostToDevice) != cudaSuccess)
                return false;
            if (!blocks.empty() &&
                (cudaMemcpy(map.miss_block, blocks.data(), blocks.size() * sizeof(std::int32_t),
                            cudaMemcpyHostToDevice) != cudaSuccess ||
                 cudaMemcpy(map.miss_slot, dest.data(), dest.size() * sizeof(std::int32_t),
                            cudaMemcpyHostToDevice) != cudaSuccess))
                return false;
            return cudaDeviceSynchronize() == cudaSuccess;
        };

        if (!set_misses({5, 7}, {2, 5}, 0)) return fail("setup misses");
        kv_stream_upload_missed_host(state, host, 0);
        std::vector<std::uint8_t> got(slots * bytes);
        if (cudaMemcpy(got.data(), state.slots(), got.size(), cudaMemcpyDeviceToHost) != cudaSuccess)
            return fail("download slots");
        for (int i = 0; i < 2; ++i) {
            const std::uint64_t block = i == 0 ? 5 : 7;
            const std::uint64_t slot = i == 0 ? 2 : 5;
            const auto p = pattern(block, bytes);
            if (std::memcmp(got.data() + slot * bytes, p.data(), bytes) != 0)
                return fail("uploaded slot contents");
        }

        // Overflow must throw and leave slots untouched.
        const auto before = got;
        if (!set_misses({6}, {1}, 1)) return fail("setup overflow");
        bool threw = false;
        try { kv_stream_upload_missed_host(state, host, 0); } catch (const std::runtime_error&) { threw = true; }
        if (!threw) return fail("overflow must throw");
        if (cudaMemcpy(got.data(), state.slots(), got.size(), cudaMemcpyDeviceToHost) != cudaSuccess)
            return fail("download after overflow");
        if (got != before) return fail("overflow modified slots");

        // A miss batch larger than the pinned window must be rejected before copying.
        if (!set_misses({0, 1, 2, 3, 4}, {0, 1, 2, 3, 4}, 0)) return fail("setup oversized");
        threw = false;
        try { kv_stream_upload_missed_host(state, host, 0); } catch (const std::runtime_error&) { threw = true; }
        if (!threw) return fail("over-window batch must throw");

        // Zero misses is a no-op.
        if (!set_misses({}, {}, 0)) return fail("setup zero");
        kv_stream_upload_missed_host(state, host, 0);

        // End-to-end resolver -> host-driven upload with the device metadata inputs.
        state.reset(nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) return fail("reset synchronize");
        std::int32_t* d_pos = nullptr; std::int32_t* d_valid = nullptr;
        std::int32_t* d_rows = nullptr; std::int32_t* d_ids = nullptr; std::int32_t* d_counts = nullptr;
        if (cudaMalloc(&d_pos, 4) != cudaSuccess || cudaMalloc(&d_valid, 4) != cudaSuccess ||
            cudaMalloc(&d_rows, 4) != cudaSuccess || cudaMalloc(&d_ids, 8) != cudaSuccess ||
            cudaMalloc(&d_counts, 4) != cudaSuccess)
            return fail("resolver metadata alloc");
        const std::int32_t pos[1] = {5}, valid[1] = {1}, rows_data[1] = {0};
        const std::int32_t id[2] = {0, -1}, count[1] = {1};
        if (cudaMemcpy(d_pos, pos, 4, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_valid, valid, 4, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_rows, rows_data, 4, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_ids, id, 8, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_counts, count, 4, cudaMemcpyHostToDevice) != cudaSuccess)
            return fail("resolver metadata copy");
        kv_stream_resolve_qsa_host_step(state, host, d_ids, d_counts, d_pos, d_valid, d_rows,
                                        1, 1, 8, 1, 0);
        std::vector<std::int32_t> pt(n);
        if (cudaMemcpy(pt.data(), state.map().page_table, n * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
            return fail("resolver page table download");
        if (cudaMemcpy(got.data(), state.slots(), got.size(), cudaMemcpyDeviceToHost) != cudaSuccess)
            return fail("resolver slots download");
        for (std::int32_t b : {0, 1}) {
            if (pt[b] < 0) return fail("resolver block not resident");
            const auto p = pattern(b, bytes);
            if (std::memcmp(got.data() + std::size_t(pt[b]) * bytes, p.data(), bytes) != 0)
                return fail("resolver slot contents");
        }
        cudaFree(d_pos); cudaFree(d_valid); cudaFree(d_rows); cudaFree(d_ids); cudaFree(d_counts);

        std::cout << "QSA kv stream host upload: PASS\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "QSA kv stream host upload: exception: " << e.what() << '\n';
        return 1;
    }
}
