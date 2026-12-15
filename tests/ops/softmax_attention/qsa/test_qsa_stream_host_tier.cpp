#include "ops/softmax_attention/qsa/kv_stream_host_tier.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

using ninfer::ops::detail::qsa::KvStreamHostTier;

namespace {
std::vector<std::uint8_t> pattern(std::uint64_t block, std::uint64_t bytes) {
    std::vector<std::uint8_t> out(static_cast<std::size_t>(bytes));
    for (std::uint64_t i = 0; i < bytes; ++i)
        out[static_cast<std::size_t>(i)] = static_cast<std::uint8_t>((block * 37 + i * 11 + 5) & 0xff);
    return out;
}

int fail(const char* what) {
    std::cerr << "host tier: FAIL: " << what << '\n';
    return 1;
}
} // namespace

int main() {
    try {
        constexpr std::uint64_t n = 10, bytes = 16, window = 3;
        KvStreamHostTier tier(n, bytes, window);
        if (tier.window_blocks() != window || tier.backing_bytes() != n * bytes) return fail("geometry");
        for (std::uint64_t b = 0; b < n; ++b) {
            const auto p = pattern(b, bytes);
            tier.write_backing_block(b, p.data());
        }
        if (tier.pin_block(0) != 0 || tier.pin_block(1) != 1 || tier.pin_block(2) != 2)
            return fail("initial slots");
        auto p0 = pattern(0, bytes);
        if (std::memcmp(tier.window_block(0), p0.data(), bytes) != 0) return fail("window contents");
        if (tier.pin_block(3) != 0) return fail("eviction slot");
        if (tier.slot_of(0) != -1 || tier.slot_of(3) != 0) return fail("slot table after eviction");
        if (std::memcmp(tier.backing_block(0), p0.data(), bytes) != 0) return fail("flush on eviction");
        tier.publish_mapping();
        std::vector<std::int32_t> table(n);
        if (cudaMemcpy(table.data(), tier.device_slot_table(), n * sizeof(std::int32_t),
                       cudaMemcpyDeviceToHost) != cudaSuccess)
            return fail("device slot table copy");
        if (table[0] != -1 || table[3] != 0) return fail("device table values");
        auto p3 = pattern(3, bytes);
        std::vector<std::uint8_t> device_window(bytes);
        if (cudaMemcpy(device_window.data(), tier.window_device_base(), bytes,
                       cudaMemcpyDeviceToHost) != cudaSuccess)
            return fail("device window copy");
        if (device_window != p3) return fail("device view contents");

        std::vector<std::uint8_t> edited = p3;
        edited[0] ^= 0xa5;
        // Simulate a GPU/kernel write through the mapped window's device address.
        if (cudaMemcpy(const_cast<std::uint8_t*>(tier.window_device_base()), edited.data(), bytes,
                       cudaMemcpyHostToDevice) != cudaSuccess)
            return fail("device window write");
        tier.flush_block(3);
        if (std::memcmp(tier.backing_block(3), edited.data(), bytes) != 0)
            return fail("flush edited block");

        if (tier.pin_block(0) < 0) return fail("repin block0");
        if (tier.slot_of(1) != -1) return fail("block1 should be evicted by clock order");
        if (std::memcmp(tier.backing_block(3), edited.data(), bytes) != 0)
            return fail("edited block3 persists after eviction");
        if (std::memcmp(tier.window_block(static_cast<std::uint64_t>(tier.slot_of(0))), p0.data(),
                        bytes) != 0)
            return fail("block0 restored from backing");
        tier.flush_all();
        for (std::uint64_t b : {std::uint64_t(4), std::uint64_t(5), std::uint64_t(6)}) {
            auto p = pattern(b, bytes);
            if (std::memcmp(tier.backing_block(b), p.data(), bytes) != 0)
                return fail("unmapped backing intact");
        }
        std::cout << "QSA stream host tier: PASS\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "QSA stream host tier: exception: " << e.what() << '\n';
        return 1;
    }
}
