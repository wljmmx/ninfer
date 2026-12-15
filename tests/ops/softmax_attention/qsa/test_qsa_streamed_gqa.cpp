// Streamed QSA sparse attention parity (2026-12-15): the existing 64-token paged Op and the new
// 4-token slot fork consume the same query/gate/selection and the same encoded K/V/scales. Blocks
// are relocated from the old page-major planes into per-slot [head][4 tokens][row] blocks, a
// residency map is resolved on device (including the partial tail block), and both outputs must be
// bit-identical because only addressing changed.
#include "core/paged_kv_storage.h"
#include "ops/softmax_attention/qsa/kv_stream.h"
#include "ops/softmax_attention/qsa/sparse_gqa_stream.h"
#include "sparse_gqa_fixture.h"

#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <vector>

// The test executable links ninfer_ops/ninfer_core without the text-architecture library that owns
// this diagnostic probe; provide the core-only link stub so unrelated decode_graph symbols resolve.
extern "C" void ninfer_layer_gpu_report() {}

using namespace ninfer;
using namespace ninfer::test;
using namespace ninfer::test::qsa::sparse;
using ops::detail::qsa::KvStreamDeviceState;
using ops::detail::qsa::KvStreamHostPool;

namespace {

std::size_t workspace_bytes(KvCacheStorage storage, int query_heads, int tokens, int batch,
                            const ops::QsaSparseGqaExecutionEnvelope& envelope,
                            DeviceExecutionView execution) {
    return std::max<std::size_t>(
        256, ops::qsa_sparse_gqa_workspace_capacity_bytes(
                 storage, query_heads, query_heads / 12, tokens, tokens, batch, envelope,
                 execution));
}

// Move every possible logical block for lane b from the fixture's 64-token page-major cache into
// the streamed host block `table_row * blocks_per_row + g`. The unselected-block bytes are copied
// too so the resolver can later be exercised on any subset without a second host pass.
void fill_host_blocks(Fixture& f, KvStreamHostPool& host, int blocks_per_row,
                      const ops::detail::qsa::SparseGqaStreamLayout& layout) {
    const auto storage = f.storage;
    for (int b = 0; b < f.B; ++b) {
        const int selector = f.selectors[b];
        if (selector < 0) continue;
        for (int g = 0; g < blocks_per_row; ++g) {
            const std::uint64_t global =
                std::uint64_t(selector) * blocks_per_row + std::uint64_t(g);
            auto* block = host.block(global);
            for (int rr = 0; rr < 4; ++rr) {
                const int j = 4 * g + rr;
                if (j / 64 >= f.table_width) continue;
                const int page = f.tables[selector * f.table_stride + j / 64];
                const int row  = j % 64;
                for (int h = 0; h < f.kv_heads; ++h) {
                    const std::size_t kdst =
                        std::size_t(layout.key_offset) + std::size_t(h) * layout.key_head +
                        std::size_t(rr) * layout.key_row;
                    const std::size_t vdst =
                        std::size_t(layout.value_offset) + std::size_t(h) * layout.value_head +
                        std::size_t(rr) * layout.value_row;
                    if (storage == KvCacheStorage::BFloat16) {
                        const auto ksrc = f.keys.offset(0, h, row, page) * 2;
                        const auto vsrc = f.values.offset(0, h, row, page) * 2;
                        std::memcpy(block + kdst,
                                    reinterpret_cast<const std::uint8_t*>(f.keys.host.data()) +
                                        ksrc,
                                    static_cast<std::size_t>(layout.key_row));
                        std::memcpy(block + vdst,
                                    reinterpret_cast<const std::uint8_t*>(f.values.host.data()) +
                                        vsrc,
                                    static_cast<std::size_t>(layout.value_row));
                    } else {
                        if (!f.encoded_key || !f.encoded_value) {
                            throw std::logic_error("quantized fixture has no encoded planes");
                        }
                        const auto& kd = f.encoded_key->data;
                        const auto& vd = f.encoded_value->data;
                        const auto& ks = f.encoded_key->scales;
                        const auto& vs = f.encoded_value->scales;
                        std::memcpy(block + kdst,
                                    reinterpret_cast<const std::uint8_t*>(kd.host.data()) +
                                        kd.offset(row, h, page),
                                    static_cast<std::size_t>(layout.key_row));
                        std::memcpy(block + vdst,
                                    reinterpret_cast<const std::uint8_t*>(vd.host.data()) +
                                        vd.offset(row, h, page),
                                    static_cast<std::size_t>(layout.value_row));
                        const std::size_t ksdst = std::size_t(layout.key_scale_offset) +
                                                  std::size_t(h) * layout.key_scale_head +
                                                  std::size_t(rr) * layout.key_scale_row;
                        const std::size_t vsdst = std::size_t(layout.value_scale_offset) +
                                                  std::size_t(h) * layout.value_scale_head +
                                                  std::size_t(rr) * layout.value_scale_row;
                        std::memcpy(block + ksdst,
                                    reinterpret_cast<const std::uint8_t*>(ks.host.data()) +
                                        ks.offset(row, h, page),
                                    static_cast<std::size_t>(layout.key_scale_row));
                        std::memcpy(block + vsdst,
                                    reinterpret_cast<const std::uint8_t*>(vs.host.data()) +
                                        vs.offset(row, h, page),
                                    static_cast<std::size_t>(layout.value_scale_row));
                    }
                }
            }
        }
    }
}

int compare_outputs(const void* a, const void* b, std::size_t bytes, const std::string& label) {
    const auto* x = static_cast<const std::uint8_t*>(a);
    const auto* y = static_cast<const std::uint8_t*>(b);
    std::size_t mismatches = 0;
    int max_abs_word = 0;
    for (std::size_t i = 0; i < bytes; i += 2) {
        std::uint16_t xv = 0, yv = 0;
        std::memcpy(&xv, x + i, 2);
        std::memcpy(&yv, y + i, 2);
        if (xv != yv) {
            ++mismatches;
            max_abs_word = std::max(max_abs_word, std::abs(int(xv) - int(yv)));
        }
    }
    if (mismatches != 0) {
        std::cerr << label << ": streamed output differs in " << mismatches << "/" << bytes / 2
                  << " BF16 words (max ordered-word delta " << max_abs_word << ")\n";
        return 1;
    }
    std::cout << label << ": bit-identical (" << bytes / 2 << " BF16 words)\n";
    return 0;
}

int run(DeviceContext& device, int tokens, int batch, int history, bool padded, int cap,
        float magnitude, KvCacheStorage storage, int query_heads, bool host_fallback = false) {
    Fixture f(tokens, batch, history, padded, storage, false, query_heads);
    f.reset(0, cap, magnitude);
    const auto bytes = workspace_bytes(storage, query_heads, tokens, batch, f.envelope,
                                       device.execution_view());

    // Reference arm: unchanged 64-token paged Op.
    GuardedDeviceBuffer reference_scratch(std::max<std::size_t>(bytes, 256));
    WorkspaceArena reference_arena(DeviceSpan{reference_scratch.data(), reference_scratch.bytes()});
    f.launch(reference_arena, device.execution_view());
    device.synchronize();
    const std::size_t output_bytes = f.qhost.size() * 2;
    std::vector<std::uint8_t> reference(output_bytes);
    f.out.copy_to_host(reference.data(), reference.size());

    // Streamed arm: relocate the exact bytes and resolve selected/tail blocks on the same stream.
    const auto layout = ops::detail::qsa::sparse_gqa_stream_layout(storage, f.kv_heads);
    const auto public_block_bytes = ops::qsa_sparse_gqa_stream_block_bytes(storage, f.kv_heads);
    if (layout.block_bytes != public_block_bytes ||
        (storage == KvCacheStorage::RotatedInt4KeyInt4ValueGroup64 && layout.block_bytes != 2176)) {
        std::cerr << "unexpected stream block layout: " << layout.block_bytes << " public "
                  << public_block_bytes << '\n';
        return 1;
    }
    const int blocks_per_row = (history + 3) / 4;
    const std::uint64_t rows = static_cast<std::uint64_t>(batch + 1);
    const std::uint64_t n_blocks = rows * static_cast<std::uint64_t>(blocks_per_row);
    if (n_blocks > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
        std::cerr << "stream geometry exceeds I32 block ids\n";
        return 1;
    }
    KvStreamHostPool host(n_blocks, layout.block_bytes);
    fill_host_blocks(f, host, blocks_per_row, layout);
    // Make the CPU writes to the pinned/UVA pool visible before the first upload.
    if (cudaDeviceSynchronize() != cudaSuccess) {
        std::cerr << "cudaDeviceSynchronize after host fill failed\n";
        return 1;
    }
    KvStreamDeviceState state(static_cast<std::int32_t>(n_blocks),
                              static_cast<std::int32_t>(n_blocks), layout.block_bytes);
    ops::detail::qsa::kv_stream_resolve_qsa_step(
        state, host, static_cast<const std::int32_t*>(f.selected.block_ids.data),
        static_cast<const std::int32_t*>(f.selected.block_counts.data),
        static_cast<const std::int32_t*>(f.batch.positions.data),
        static_cast<const std::int32_t*>(f.batch.valid_columns.data),
        static_cast<const std::int32_t*>(f.batch.table_rows.data), tokens, batch, blocks_per_row,
        static_cast<std::int32_t>(f.selected.block_ids.ne[0]), device.stream);
    device.synchronize();
    if (host_fallback) {
        // Simulate every selected/tail block missing from the slot map (what a resolver overflow
        // leaves behind): the streamed kernel must read the authoritative host blocks directly.
        std::vector<std::int32_t> pt(static_cast<std::size_t>(n_blocks));
        if (cudaMemcpy(pt.data(), state.map().page_table, pt.size() * 4,
                       cudaMemcpyDeviceToHost) != cudaSuccess) {
            std::cerr << "host-fallback map read failed\n";
            return 1;
        }
        // Alternate resident and missing slots so one call exercises both absolute-pointer kinds.
        for (std::size_t i = 0; i < pt.size(); i += 2) pt[i] = -1;
        if (cudaMemcpy(state.map().page_table, pt.data(), pt.size() * 4,
                       cudaMemcpyHostToDevice) != cudaSuccess) {
            std::cerr << "host-fallback map write failed\n";
            return 1;
        }
        device.synchronize();
    }

    const ops::QsaSparseGqaStreamCache stream_cache{
        storage,
        std::int32_t(f.kv_heads),
        state.n_slots(),
        blocks_per_row,
        state.map().page_table,
        state.slots(),
        static_cast<const std::uint8_t*>(host.device_view()),
    };
    f.out.fill(0xa5);
    GuardedDeviceBuffer stream_scratch(std::max<std::size_t>(bytes, 256));
    WorkspaceArena stream_arena(DeviceSpan{stream_scratch.data(), stream_scratch.bytes()});
    ops::qsa_sparse_gqa_streamed(f.query, f.output_gate, stream_cache, f.batch, f.selected,
                                 f.envelope, stream_arena, f.output, device.execution_view());
    device.synchronize();
    std::vector<std::uint8_t> streamed(output_bytes);
    f.out.copy_to_host(streamed.data(), streamed.size());

    const std::string label =
        "streamed GQA parity storage=" + std::to_string(int(storage)) +
        " T=" + std::to_string(tokens) + " B=" + std::to_string(batch) +
        " history=" + std::to_string(history) + " padded=" + std::to_string(int(padded)) +
        " cap=" + std::to_string(cap) + " host_fallback=" + std::to_string(int(host_fallback));
    int failures = compare_outputs(reference.data(), streamed.data(), output_bytes, label);
    failures += reference_scratch.verify_guards(label);
    failures += stream_scratch.verify_guards(label);
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) return 77;
    try {
#if defined(_WIN32)
        _putenv_s("NINFER_QSA_SPARSE_GQA_QUANT_KV", "1");
#else
        ::setenv("NINFER_QSA_SPARSE_GQA_QUANT_KV", "1", 1);
#endif
        DeviceContext device;
        int failures = 0;
        // Decode-shaped Mma, short Simt, full-prefix all-select and a multi-lane case. Histories
        // cross 64-token pages and end with partial four-token blocks, so tail-block residency and
        // row selection are both exercised.
        failures += run(device, 1, 1, 8195, false, 512, 1.0F,
                        KvCacheStorage::RotatedInt4KeyInt4ValueGroup64, 24);
        failures += run(device, 17, 1, 8195, true, 17, 1.0F,
                        KvCacheStorage::RotatedInt4KeyInt4ValueGroup64, 24);
        failures += run(device, 5, 1, 64, false, 7, 1.0F,
                        KvCacheStorage::RotatedInt4KeyInt4ValueGroup64, 24);
        failures += run(device, 257, 1, 2051, false, 512, 1.0F,
                        KvCacheStorage::RotatedInt4KeyInt4ValueGroup64, 24);
        failures += run(device, 5, 2, 2053, true, 9, 1.0F,
                        KvCacheStorage::RotatedInt4KeyInt4ValueGroup64, 24);
        failures += run(device, 1, 1, 8195, false, 512, 1.0F, KvCacheStorage::BFloat16, 24);
        failures += run(device, 17, 1, 8195, true, 17, 1.0F, KvCacheStorage::BFloat16, 24);
        // slot=-1 fallback: all blocks missing in the device map must still produce identical
        // attention from the authoritative host blocks (MMA/quantized and SIMT/bf16 paths).
        failures += run(device, 17, 1, 8195, true, 17, 1.0F,
                        KvCacheStorage::RotatedInt4KeyInt4ValueGroup64, 24, true);
        failures += run(device, 5, 1, 64, false, 7, 1.0F, KvCacheStorage::BFloat16, 24, true);
        std::cout << "QSA streamed GQA: " << (failures ? "FAIL" : "PASS") << '\n';
        return failures ? 1 : 0;
    } catch (const std::exception& e) {
        std::cerr << "QSA streamed GQA: exception: " << e.what() << '\n';
        return 1;
    }
}
