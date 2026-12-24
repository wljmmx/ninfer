#include "core/arena.h"
#include "core/device.h"
#include "core/layout.h"
#include "models/common/text_arch/state/decoder_state.h"

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {

namespace q36 = ninfer::models::text_arch;

int failures = 0;

void expect(bool condition, std::string_view message) {
    if (condition) { return; }
    ++failures;
    std::cerr << "FAIL: " << message << '\n';
}

bool cuda_unavailable() {
    int count = 0;
    const cudaError_t error = cudaGetDeviceCount(&count);
    return error == cudaErrorNoDevice || error == cudaErrorInsufficientDriver || count == 0;
}

} // namespace

int main() {
    if (cuda_unavailable()) return 77;
    try {
        ninfer::DeviceContext device;
        ninfer::LayoutBuilder builder;
        const q36::DecoderStateSpec spec{
            .full_attention_layers     = 2,
            .mtp_layers                = 1,
            .capacity                  = 129,
            .kv_heads                  = 2,
            .attention_head_dim        = 256,
            .kv_storage                = ninfer::KvCacheStorage::BFloat16,
            .enable_mtp                = true,
            .text_physical_page_groups = 5,
            .mtp_physical_page_groups  = 4,
            .mtp_qsa =
                q36::QsaCacheSpec{
                    .indexed_layers        = 1,
                    .index_head_dim        = 128,
                    .index_blocks_per_page = 16,
                    .tail_columns          = 3,
                    .state_slots           = 4,
                },
        };
        const q36::DecoderStateLayout layout = q36::plan_decoder_state(builder, spec);
        const std::size_t bytes = builder.finish(256);
        ninfer::DeviceArena arena(bytes);
        const ninfer::DeviceSpan backing{arena.base(), arena.capacity()};
        q36::DecoderState state(backing, layout);
        auto* cache = state.mtp_cache();
        expect(cache != nullptr && cache->has_qsa(), "MTP cache has its own QSA state");
        if (cache == nullptr || !cache->has_qsa()) {
            std::cerr << "MTP QSA GPU: setup failed\n";
            return 1;
        }
        expect(cache->qsa_state_slots() == 4, "MTP QSA has four lane tail slots");
        const std::size_t per_slot = cache->qsa_tail_slot_bytes();
        expect(per_slot != 0, "MTP QSA tail snapshot is non-empty");
        if (per_slot == 0) {
            std::cerr << "MTP QSA GPU: " << failures << " failure(s)\n";
            return 1;
        }

        const q36::QsaStateSlot tail = cache->qsa_tail_layer(0);
        const std::size_t used =
            tail.raw_keys.bytes() / 4 + tail.first_rope.bytes() / 4;
        std::vector<std::byte> slot0(per_slot, std::byte{0}), slot1(per_slot, std::byte{0}),
            echo(per_slot, std::byte{0});
        for (std::size_t i = 0; i < used; ++i) {
            slot0[i] = static_cast<std::byte>((i * 37 + 11) & 0xFF);
            slot1[i] = static_cast<std::byte>((i * 53 + 19) & 0xFF);
        }
        cache->copy_qsa_tail_slot_from(0, slot0.data(), device.stream);
        cache->copy_qsa_tail_slot_from(1, slot1.data(), device.stream);
        device.synchronize();
        cache->copy_qsa_tail_slot_to(0, echo.data(), device.stream);
        device.synchronize();
        expect(echo == slot0, "slot 0 tail snapshot round-trips");
        cache->copy_qsa_tail_slot_to(1, echo.data(), device.stream);
        device.synchronize();
        expect(echo == slot1, "slot 1 tail snapshot round-trips independently");

        // A device-tail snapshot taken from slot 0 must survive writes to another lane and restore
        // the exact raw keys/first-RoPE bytes (the rollback half of the lane cursor contract).
        std::vector<std::byte> saved = slot0;
        cache->copy_qsa_tail_slot_from(0, slot1.data(), device.stream);
        device.synchronize();
        cache->copy_qsa_tail_slot_to(0, echo.data(), device.stream);
        device.synchronize();
        expect(echo == slot1, "slot 0 was overwritten by the test pattern");
        cache->copy_qsa_tail_slot_from(0, saved.data(), device.stream);
        device.synchronize();
        cache->copy_qsa_tail_slot_to(0, echo.data(), device.stream);
        device.synchronize();
        expect(echo == slot0, "saved per-lane tail restores after rollback");

        bool out_of_range = false;
        try {
            cache->copy_qsa_tail_slot_to(4, echo.data(), device.stream);
        } catch (const std::out_of_range&) {
            out_of_range = true;
        }
        expect(out_of_range, "out-of-range MTP QSA lane slot is rejected");
    } catch (const std::exception& error) {
        std::cerr << "MTP QSA GPU: " << error.what() << '\n';
        return 1;
    }
    if (failures != 0) {
        std::cerr << "MTP QSA GPU: " << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "MTP QSA GPU: PASS\n";
    return 0;
}
