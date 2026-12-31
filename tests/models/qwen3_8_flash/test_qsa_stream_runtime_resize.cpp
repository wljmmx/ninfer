// task-18: runtime resize of the streamed QSA host tier on a tiny geometry (no model weights).
// Exercises the pinned-window rebuild + device slot pool reallocation through QsaStreamRuntime,
// including the preservation of kernel-written window bytes, the cold rebuilt residency map and
// the restore of the construction capacity.
#include "core/controller_mode.h"
#include "models/common/text_arch/state/qsa_stream_runtime.h"
#include "ops/softmax_attention/qsa/kv_stream.h"
#include "ops/softmax_attention/qsa/kv_stream_host_tier.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <vector>

using ninfer::KvCacheStorage;
using ninfer::models::text_arch::QsaStreamRuntime;
using ninfer::ops::detail::qsa::KvStreamHostTier;

namespace {

int failures = 0;

void check(bool condition, const char* what) {
    if (condition) return;
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++failures;
}

std::vector<std::uint8_t> pattern(std::uint64_t block, std::size_t bytes) {
    std::vector<std::uint8_t> out(bytes);
    for (std::size_t i = 0; i < bytes; ++i)
        out[i] = static_cast<std::uint8_t>((block * 41 + i * 7 + 11) & 0xff);
    return out;
}

} // namespace

int main() {
    int devices = 0;
    const cudaError_t probe = cudaGetDeviceCount(&devices);
    if (probe != cudaSuccess || devices == 0) {
        std::printf("QSA stream runtime resize: no CUDA device\n");
        return 77;
    }
#if defined(_WIN32)
    _putenv_s("NINFER_QSA_STREAMED", "1");
    _putenv_s("NINFER_QSA_HOST_TIER", "1");
    _putenv_s("NINFER_QSA_STREAM_SLOTS", "");
    _putenv_s("NINFER_QSA_HOST_TIER_WINDOW", "");
#else
    ::setenv("NINFER_QSA_STREAMED", "1", 1);
    ::setenv("NINFER_QSA_HOST_TIER", "1", 1);
    ::unsetenv("NINFER_QSA_STREAM_SLOTS");
    ::unsetenv("NINFER_QSA_HOST_TIER_WINDOW");
#endif
    try {
        constexpr std::uint32_t layers = 1;
        constexpr std::uint32_t max_context = 1024;
        constexpr std::int32_t kv_heads = 2;
        constexpr std::int32_t table_rows = 2;
        constexpr std::uint64_t pinned_probe = 8; // blocks explicitly pinned below
        QsaStreamRuntime runtime(layers, max_context, kv_heads, KvCacheStorage::BFloat16,
                                 table_rows);
        check(runtime.enabled(), "streamed runtime enabled");
        check(runtime.layers() == layers, "layer count");
        const auto baseline = runtime.qsa_stream_capacity();
        check(baseline.slots > 16, "baseline slot pool is usable");
        check(baseline.window_blocks_min == baseline.window_blocks_max &&
                  baseline.window_blocks_min >= pinned_probe,
              "baseline window is uniform and large enough for the probe");
        check(baseline.window_blocks_min <= baseline.n_blocks, "window within geometry");
        check(baseline.table_rows == table_rows && baseline.n_blocks > 16, "geometry snapshot");
        if (baseline.window_blocks_min < pinned_probe || baseline.slots <= 16) {
            std::fprintf(stderr, "QSA stream runtime resize: degenerate baseline\n");
            return 1;
        }

        auto& layer = runtime.layer(0);
        auto* tier = layer.host_tier.get();
        check(tier != nullptr && layer.state != nullptr, "tiered layer has a tier and device state");
        if (tier == nullptr || layer.state == nullptr) return 1;
        const std::uint64_t block_bytes = layer.state->block_bytes();
        const std::uint64_t n_blocks = static_cast<std::uint64_t>(baseline.n_blocks);

        // Host authority: distinct bytes for every block, then pin a small prefix.
        for (std::uint64_t b = 0; b < n_blocks; ++b) {
            const auto p = pattern(b, static_cast<std::size_t>(block_bytes));
            tier->write_backing_block(b, p.data());
        }
        for (std::uint64_t b = 0; b < pinned_probe; ++b) {
            if (tier->pin_block(b) != static_cast<std::int32_t>(b)) {
                std::fprintf(stderr, "QSA stream runtime resize: initial pin failed\n");
                return 1;
            }
        }
        // Simulate a prepare kernel: write through the mapped device view of a window slot that
        // the shrink will evict, without setting the host dirty flag.
        auto edited = pattern(5, static_cast<std::size_t>(block_bytes));
        edited[0] ^= 0x5a;
        if (cudaMemcpy(const_cast<std::uint8_t*>(tier->window_device_base()) +
                           5 * block_bytes,
                       edited.data(), static_cast<std::size_t>(block_bytes),
                       cudaMemcpyHostToDevice) != cudaSuccess) {
            std::fprintf(stderr, "QSA stream runtime resize: mapped window write failed\n");
            return 1;
        }

        const std::int32_t target_slots = baseline.slots / 4;
        const std::uint64_t target_window = 4;
        const void* slot_table_pointer = tier->device_slot_table();
        const auto after = runtime.resize_capacity(target_slots, target_window);
        check(after.slots == target_slots, "after slot count");
        check(after.window_blocks_min == target_window && after.window_blocks_max == target_window,
              "after window count");
        check(runtime.n_slots() == target_slots, "runtime n_slots updated");
        check(layer.state->n_slots() == target_slots, "device state n_slots updated");
        check(layer.state->map().n_slots == target_slots, "device map n_slots updated");
        check(tier->window_blocks() == target_window, "tier window blocks updated");
        check(tier->device_slot_table() == slot_table_pointer,
              "slot table pointer is stable across a window resize");
        check(tier->slot_of(0) == 0 && tier->slot_of(3) == 3, "retained mappings keep slots");
        check(tier->slot_of(5) == -1 && tier->slot_of(7) == -1, "evicted mappings cleared");
        check(std::memcmp(tier->backing_block(5), edited.data(),
                          static_cast<std::size_t>(block_bytes)) == 0,
              "kernel-written evicted block flushed to backing");

        // The rebuilt device state is cold: all page-table and slot-block entries are -1.
        std::vector<std::int32_t> page_table(static_cast<std::size_t>(n_blocks));
        std::vector<std::int32_t> slot_block(static_cast<std::size_t>(target_slots));
        if (cudaMemcpy(page_table.data(), layer.state->map().page_table,
                       page_table.size() * sizeof(std::int32_t), cudaMemcpyDeviceToHost) !=
                cudaSuccess ||
            cudaMemcpy(slot_block.data(), layer.state->map().slot_block,
                       slot_block.size() * sizeof(std::int32_t), cudaMemcpyDeviceToHost) !=
                cudaSuccess) {
            std::fprintf(stderr, "QSA stream runtime resize: rebuilt state readback failed\n");
            return 1;
        }
        for (std::int32_t entry : page_table) check(entry == -1, "rebuilt page table is cold");
        for (std::int32_t entry : slot_block) check(entry == -1, "rebuilt slot block is cold");

        // A zero target on one axis keeps that axis.
        const auto keep = runtime.resize_capacity(target_slots, 0);
        check(keep.slots == target_slots && keep.window_blocks_min == target_window,
              "zero window keeps the current window");
        const auto keep2 = runtime.resize_capacity(0, target_window * 2);
        check(keep2.slots == target_slots && keep2.window_blocks_min == target_window * 2,
              "zero slots keeps the current slots");
        // task-92/R1: a window-only resize (slots unchanged) must also put the device residency
        // map back to cold, so no block can be served from device slots uploaded against the old
        // window layout; the preserved/flushed host window stays authoritative.
        if (cudaMemcpy(page_table.data(), layer.state->map().page_table,
                       page_table.size() * sizeof(std::int32_t), cudaMemcpyDeviceToHost) !=
                cudaSuccess ||
            cudaMemcpy(slot_block.data(), layer.state->map().slot_block,
                       slot_block.size() * sizeof(std::int32_t), cudaMemcpyDeviceToHost) !=
                cudaSuccess) {
            std::fprintf(stderr, "QSA stream runtime resize: window-only state readback failed\n");
            return 1;
        }
        for (std::int32_t entry : page_table)
            check(entry == -1, "window-only resize page table is cold");
        for (std::int32_t entry : slot_block)
            check(entry == -1, "window-only resize slot block is cold");

        // Invalid slot targets are refused and leave the capacity unchanged.
        for (const std::int32_t bad : {-1, static_cast<std::int32_t>(n_blocks) + 1}) {
            bool threw = false;
            try {
                (void)runtime.resize_capacity(bad, 0);
            } catch (const std::invalid_argument&) {
                threw = true;
            }
            check(threw, "invalid slot target must throw");
        }
        const auto still = runtime.qsa_stream_capacity();
        check(still.slots == target_slots && still.window_blocks_min == target_window * 2,
              "invalid targets leave capacity unchanged");

        // Restore the construction capacity (the pressure-release direction).
        const auto restored = runtime.resize_capacity(baseline.slots, baseline.window_blocks_min);
        check(restored.slots == baseline.slots, "restored slots");
        check(restored.window_blocks_min == baseline.window_blocks_min &&
                  restored.window_blocks_max == baseline.window_blocks_max,
              "restored window");

        // task-22 (A7 part 3): forced device-resident KV (the all-VRAM retry target, also the
        // NINFER_QSA_DEVICE_RESIDENT=1 override). Every block owns its slot (identity map), there
        // is no host authority or pinned control block, replay reset keeps the identity map,
        // resize is refused, and checkpoint row KV round-trips through the device slots.
#if defined(_WIN32)
        _putenv_s("NINFER_QSA_DEVICE_RESIDENT", "1");
#else
        ::setenv("NINFER_QSA_DEVICE_RESIDENT", "1", 1);
#endif
        {
            QsaStreamRuntime dr(layers, max_context, kv_heads, KvCacheStorage::BFloat16,
                                table_rows);
            const std::int32_t dr_slots = static_cast<std::int32_t>(dr.n_blocks());
            check(dr.enabled() && dr.device_resident(), "device-resident runtime enabled/forced");
            check(dr.n_slots() == dr_slots, "device-resident n_slots == n_blocks");
            const auto dr_cap = dr.qsa_stream_capacity();
            check(dr_cap.slots == dr_slots &&
                      dr_cap.n_blocks == static_cast<std::uint64_t>(dr_slots),
                  "device-resident capacity snapshot");
            check(dr_cap.window_blocks_max == 0 && dr_cap.window_blocks_min == 0,
                  "device-resident has no host window");
            auto& dl = dr.layer(0);
            check(dl.device_resident && dl.host == nullptr && dl.host_tier == nullptr &&
                      dl.state != nullptr && !dl.tiered(),
                  "device-resident layer has no host authority");
            if (!dl.device_resident || dl.state == nullptr) return 1;
            check(!dl.state->control_host_visible(),
                  "device-resident control block is device-only");
            check(dl.state->n_slots() == dr_slots && dl.state->map().n_slots == dr_slots,
                  "device-resident state has one slot per block");
            const std::uint64_t dr_block_bytes = dl.state->block_bytes();
            const std::uint64_t dr_n_blocks = static_cast<std::uint64_t>(dr.n_blocks());
            std::vector<std::int32_t> el_page(static_cast<std::size_t>(dr_n_blocks));
            std::vector<std::int32_t> el_slot(static_cast<std::size_t>(dr_n_blocks));
            const auto read_identity = [&]() {
                check(cudaMemcpy(el_page.data(), dl.state->map().page_table,
                                 el_page.size() * sizeof(std::int32_t),
                                 cudaMemcpyDeviceToHost) == cudaSuccess,
                      "device-resident page table readback");
                check(cudaMemcpy(el_slot.data(), dl.state->map().slot_block,
                                 el_slot.size() * sizeof(std::int32_t),
                                 cudaMemcpyDeviceToHost) == cudaSuccess,
                      "device-resident slot block readback");
            };
            const auto is_identity = [&]() {
                for (std::uint64_t i = 0; i < dr_n_blocks; ++i)
                    if (el_page[std::size_t(i)] != static_cast<std::int32_t>(i) ||
                        el_slot[std::size_t(i)] != static_cast<std::int32_t>(i))
                        return false;
                return true;
            };
            read_identity();
            check(is_identity(), "device-resident map is the identity map");
            // Replay reset keeps the identity residency contract instead of a cold map.
            dr.reset_replay_state(nullptr);
            check(cudaDeviceSynchronize() == cudaSuccess, "device-resident reset sync");
            read_identity();
            check(is_identity(), "device-resident reset_replay_state keeps the identity map");
            // Resize is refused in this mode.
            bool resize_threw = false;
            try {
                (void)dr.resize_capacity(16, 0);
            } catch (const std::logic_error&) {
                resize_threw = true;
            }
            check(resize_threw, "device-resident resize is refused");
            check(dr.n_slots() == dr_slots, "device-resident refused resize leaves slots");
            // Checkpoint row KV reads/writes the device slots directly (row 0, 4 blocks).
            constexpr std::uint32_t ck_blocks = 4;
            std::vector<std::uint8_t> ck_in(std::size_t(ck_blocks) * dr_block_bytes);
            std::vector<std::uint8_t> ck_out(std::size_t(ck_blocks) * dr_block_bytes, 0);
            for (std::uint32_t g = 0; g < ck_blocks; ++g) {
                const auto p = pattern(100 + g, static_cast<std::size_t>(dr_block_bytes));
                std::memcpy(ck_in.data() + std::size_t(g) * dr_block_bytes, p.data(),
                            static_cast<std::size_t>(dr_block_bytes));
                if (cudaMemcpy(dl.state->slots() + std::size_t(g) * dr_block_bytes, p.data(),
                               static_cast<std::size_t>(dr_block_bytes),
                               cudaMemcpyHostToDevice) != cudaSuccess) {
                    std::fprintf(stderr, "device-resident slot seed failed\n");
                    return 1;
                }
            }
            dr.copy_checkpoint_row_kv_to(0, ck_blocks, ck_out.data());
            check(ck_in == ck_out, "device-resident checkpoint row KV readback");
            for (auto& byte : ck_out) byte ^= 0x3c;
            dr.copy_checkpoint_row_kv_from(0, ck_blocks, ck_out.data());
            std::vector<std::uint8_t> ck_verify(ck_out.size(), 0);
            dr.copy_checkpoint_row_kv_to(0, ck_blocks, ck_verify.data());
            check(ck_verify == ck_out, "device-resident checkpoint row KV restore");
        }
#if defined(_WIN32)
        _putenv_s("NINFER_QSA_DEVICE_RESIDENT", "");
#else
        ::unsetenv("NINFER_QSA_DEVICE_RESIDENT");
#endif

        if (failures == 0) {
            std::printf("QSA stream runtime resize: PASS\n");
            return 0;
        }
        std::fprintf(stderr, "QSA stream runtime resize: %d failure(s)\n", failures);
        return 1;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "QSA stream runtime resize: exception: %s\n", error.what());
        return 1;
    }
}
