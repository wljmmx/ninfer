// Streamed QSA indexer parity: the paged index cache and the direct 4-token-block BF16 key pool
// contain the same key rows; scores, selected ids and counts must be bit-identical.
#include "indexer_fixture.h"

#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

extern "C" void ninfer_layer_gpu_report() {}

using namespace ninfer;
using namespace ninfer::test;
using namespace ninfer::test::qsa::indexer;

namespace {

int run(DeviceContext& device, int tokens, int batch, int history, int layout, Pattern pattern,
        int phase) {
    Fixture f(tokens, batch, history, layout, pattern);
    f.envelope.max_visible_tokens = history;
    f.reset(phase);
    const auto workspace = ops::qsa_indexer_workspace_capacity_bytes(
        tokens, tokens, batch, f.envelope, device.execution_view());

    // Reference arm: unchanged page-major lookup.
    WorkspaceArena reference_arena(std::max<std::size_t>(256, workspace));
    f.launch(reference_arena, device.execution_view());
    device.synchronize();
    const auto reference_ids =
        from_device<std::int32_t>(f.selected.block_ids.data, f.ids.bytes() / 4);
    const auto reference_counts =
        from_device<std::int32_t>(f.selected.block_counts.data, f.counts.bytes() / 4);

    // Relocate every index-key block into the collision-free direct pool.
    const int blocks_per_row = (history + 3) / 4;
    const std::uint64_t n_blocks = std::uint64_t(batch + 1) * blocks_per_row;
    std::vector<std::uint16_t> direct_host(n_blocks * 128, 0);
    for (int row = 1; row <= batch; ++row) {
        for (int g = 0; g < blocks_per_row; ++g) {
            const int logical_page = g / 16;
            if (logical_page >= f.pages_per_row) continue;
            const int page = f.tables[row * f.table_stride + logical_page];
            if (page < 0) continue;
            const auto* src = f.k_host.data() + std::int64_t(page) * f.key_page_stride +
                              (g % 16) * f.key_row_stride;
            std::memcpy(direct_host.data() + (std::uint64_t(row) * blocks_per_row + g) * 128,
                        src, 128 * sizeof(std::uint16_t));
        }
    }
    GuardedDeviceBuffer direct(direct_host.size() * 2);
    direct.copy_from_host(direct_host.data(), direct.bytes());

    // Streamed arm.
    f.ids.fill(0xa5);
    f.counts.fill(0xa5);
    WorkspaceArena stream_arena(std::max<std::size_t>(256, workspace));
    const ops::QsaIndexerStreamCache cache{static_cast<const std::uint8_t*>(direct.data()),
                                            blocks_per_row};
    ops::qsa_indexer_streamed(f.query, cache, f.batch, f.envelope, stream_arena, f.selected,
                              device.execution_view());
    device.synchronize();
    const auto streamed_ids =
        from_device<std::int32_t>(f.selected.block_ids.data, f.ids.bytes() / 4);
    const auto streamed_counts =
        from_device<std::int32_t>(f.selected.block_counts.data, f.counts.bytes() / 4);

    const std::string label = "streamed indexer T=" + std::to_string(tokens) +
                              " B=" + std::to_string(batch) + " history=" + std::to_string(history) +
                              " layout=" + std::to_string(layout) + " phase=" +
                              std::to_string(phase);
    int failures = 0;
    if (reference_counts != streamed_counts) {
        std::cerr << label << ": counts differ\n";
        ++failures;
    }
    const int n_q = tokens * batch;
    for (int q = 0; q < n_q; ++q) {
        const int count = reference_counts[q];
        for (int i = 0; i < count; ++i) {
            const std::size_t at = std::size_t(q) * 512 + i;
            if (reference_ids[at] != streamed_ids[at]) {
                if (failures < 4)
                    std::cerr << label << ": id differs q=" << q << " i=" << i << " old="
                              << reference_ids[at] << " new=" << streamed_ids[at] << '\n';
                ++failures;
            }
        }
    }
    failures += direct.verify_guards(label);
    if (failures == 0) std::cout << label << ": bit-identical selection\n";
    return failures ? 1 : 0;
}

} // namespace

int main() {
    if (cuda_unavailable()) return 77;
    try {
        DeviceContext device;
        int failures = 0;
        failures += run(device, 1, 1, 2051, 0, Pattern::Dense, 0);
        failures += run(device, 5, 2, 2055, 1, Pattern::Dyadic, 0);
        failures += run(device, 9, 3, 32771, 0, Pattern::Concentrated, 1);
        failures += run(device, 257, 1, 8195, 1, Pattern::NearBoundary, 0);
        failures += run(device, 4, 2, 262144, 0, Pattern::Dense, 0);
        std::cout << "QSA streamed indexer: " << (failures ? "FAIL" : "PASS") << '\n';
        return failures ? 1 : 0;
    } catch (const std::exception& e) {
        std::cerr << "QSA streamed indexer: exception: " << e.what() << '\n';
        return 1;
    }
}
