#include "ops/softmax_attention/qsa/kv_stream_host_tier.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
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

        // Phase B helper: pin selected blocks and queue pinned-host -> device slot copies.
        std::uint8_t* device_slots = nullptr;
        if (cudaMalloc(reinterpret_cast<void**>(&device_slots), 4 * bytes) != cudaSuccess)
            return fail("device slots allocation");
        const std::uint64_t globals[3] = {4, 5, 6};
        const std::int32_t slots[3] = {3, 0, 2};
        tier.upload_blocks_to_device(globals, slots, 3, device_slots, 0);
        if (cudaStreamSynchronize(0) != cudaSuccess) return fail("upload synchronize");
        std::vector<std::uint8_t> downloaded(4 * bytes);
        if (cudaMemcpy(downloaded.data(), device_slots, downloaded.size(),
                       cudaMemcpyDeviceToHost) != cudaSuccess)
            return fail("upload download");
        for (std::size_t i = 0; i < 3; ++i) {
            const auto p = pattern(globals[i], bytes);
            if (std::memcmp(downloaded.data() + static_cast<std::size_t>(slots[i]) * bytes,
                            p.data(), bytes) != 0)
                return fail("uploaded slot contents");
        }
        bool threw = false;
        try {
            const std::uint64_t too_many[4] = {0, 1, 2, 4};
            tier.upload_blocks_to_device(too_many, slots, 4, device_slots, 0);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        if (!threw) return fail("upload batch exceeding window must be rejected");
        cudaFree(device_slots);

        // A full-window pin batch that contains an already-mapped block must never evict that
        // block to make room for another member of the same batch (its mapping would vanish
        // before the prepare/upload kernel reads it).
        {
            constexpr std::uint64_t n2 = 8, bytes2 = 16, window2 = 4;
            KvStreamHostTier t2(n2, bytes2, window2);
            for (std::uint64_t b = 0; b < n2; ++b) {
                const auto p = pattern(b, bytes2);
                t2.write_backing_block(b, p.data());
            }
            for (std::uint64_t b = 0; b < window2; ++b) (void)t2.pin_block(b);
            const std::uint64_t batch[3] = {0, 4, 5};
            t2.pin_blocks(batch, 3);
            if (t2.slot_of(0) < 0) return fail("batch pin evicted an already mapped member");
            const auto p0 = pattern(0, bytes2);
            if (std::memcmp(t2.window_block(static_cast<std::uint64_t>(t2.slot_of(0))),
                            p0.data(), bytes2) != 0)
                return fail("batch pin lost mapped member contents");
            if (t2.slot_of(4) < 0 || t2.slot_of(5) < 0) return fail("batch pin missing new members");
        }

        std::cout << "QSA stream host tier: PASS\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "QSA stream host tier: exception: " << e.what() << '\n';
        return 1;
    }
}
