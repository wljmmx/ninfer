// End-to-end single QSA layer parity: prepare -> indexer -> tail-aware slot resolve -> sparse GQA.
// The old paged chain and the streamed host/slot chain receive identical projections and metadata,
// and must agree bit-for-bit on prepared query outputs, selection counts/ids and attention output.
#include "prepare_fixture.h"
#include "core/transfer.h"
#include "ops/softmax_attention/qsa/kv_stream.h"
#include "ops/softmax_attention/qsa/stream_layout.h"

#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

extern "C" void ninfer_layer_gpu_report() {}

using namespace ninfer;
using namespace ninfer::test;
using namespace ninfer::test::qsa::prepare;
using ops::detail::qsa::KvStreamDeviceState;
using ops::detail::qsa::KvStreamHostPool;

namespace {

int compare_words(const void* old_data, const void* new_data, std::size_t element_bytes,
                  std::size_t elements, const std::string& label) {
    const auto* a = static_cast<const std::uint8_t*>(old_data);
    const auto* b = static_cast<const std::uint8_t*>(new_data);
    const std::size_t bytes = element_bytes * elements;
    for (std::size_t i = 0; i < bytes; ++i) {
        if (a[i] != b[i]) {
            std::cerr << label << ": first byte mismatch +" << i << " old=" << int(a[i])
                      << " new=" << int(b[i]) << '\n';
            return 1;
        }
    }
    return 0;
}

struct LayerBuffers {
    int T, B, query_heads;
    Buffer<std::uint16_t> gate, attention;
    Buffer<std::int32_t> ids, counts;

    LayerBuffers(int tokens, int batch, int q_heads)
        : T(tokens), B(batch), query_heads(q_heads),
          gate(DType::BF16, {256, q_heads, tokens, batch}),
          attention(DType::BF16, {256, q_heads, tokens, batch}),
          ids(DType::I32, {512, tokens, batch}), counts(DType::I32, {tokens, batch}) {
        for (int b = 0; b < B; ++b)
            for (int t = 0; t < T; ++t)
                for (int c = 0; c < 256 * query_heads; ++c)
                    gate.host[gate.index(c % 256, c / 256, t, b)] =
                        sample(300 + t, b, c, 37);
        gate.upload();
    }
};

int run(DeviceContext& device, int tokens, int rows, int axes, int phase, int alias, int layout,
        KvCacheStorage storage, int query_heads = 24) {
    Fixture f(tokens, rows, axes, alias, layout, 0, storage, query_heads);
    f.reset(phase, true);
    LayerBuffers buffers(tokens, rows, query_heads);
    int max_p = -1;
    for (int b = 0; b < rows; ++b)
        for (int t = 0; t < f.valid.at(b); ++t) max_p = std::max(max_p, f.positions.at(t, b));
    if (max_p < 0) return 0;
    const std::uint32_t visible_cap = static_cast<std::uint32_t>(max_p + 1);
    const ops::QsaIndexerExecutionEnvelope index_env{visible_cap, 512};
    const ops::QsaSparseGqaExecutionEnvelope gqa_env{visible_cap, visible_cap};
    const auto index_workspace = ops::qsa_indexer_workspace_capacity_bytes(
        tokens, tokens, rows, index_env, device.execution_view());
    const auto gqa_workspace = ops::qsa_sparse_gqa_workspace_capacity_bytes(
        storage, query_heads, f.heads, tokens, tokens, rows, gqa_env, device.execution_view());
    const auto layout_desc = [&] {
        // Same descriptor derivation as the prepare/sparse tests; the public block-size query is
        // cross-checked below.
        ops::detail::qsa::SparseGqaStreamLayout x{};
        const auto enc = f.encoding;
        const auto data_bytes = [](const auto& v) {
            return std::uint64_t(v.data_extent) * dtype_size(v.data_dtype);
        };
        const auto scale_bytes = [](const auto& v) {
            return v.scale_extent == 0 ? std::uint64_t(0)
                                       : std::uint64_t(v.scale_extent) * dtype_size(v.scale_dtype);
        };
        const auto align16 = [](std::uint64_t n) { return (n + 15U) & ~std::uint64_t(15U); };
        const std::uint64_t kr = data_bytes(enc.key), vr = data_bytes(enc.value);
        const std::uint64_t ks = scale_bytes(enc.key), vs = scale_bytes(enc.value);
        x.key_row = std::int64_t(kr);
        x.key_head = std::int64_t(4 * kr);
        x.value_row = std::int64_t(vr);
        x.value_head = std::int64_t(4 * vr);
        x.key_scale_row = std::int64_t(ks);
        x.key_scale_head = std::int64_t(4 * ks);
        x.value_scale_row = std::int64_t(vs);
        x.value_scale_head = std::int64_t(4 * vs);
        x.value_offset = std::int64_t(align16(std::uint64_t(f.heads) * 4 * kr));
        x.key_scale_offset = std::int64_t(
            align16(std::uint64_t(x.value_offset) + std::uint64_t(f.heads) * 4 * vr));
        x.value_scale_offset = std::int64_t(
            align16(std::uint64_t(x.key_scale_offset) + std::uint64_t(f.heads) * 4 * ks));
        x.block_bytes =
            align16(std::uint64_t(x.value_scale_offset) + std::uint64_t(f.heads) * 4 * vs);
        x.key_page = x.value_page = x.key_scale_page = x.value_scale_page =
            std::int64_t(x.block_bytes);
        return x;
    }();
    if (layout_desc.block_bytes !=
        ops::qsa_sparse_gqa_stream_block_bytes(storage, f.heads)) {
        std::cerr << "layer parity: stream block size disagrees with public query\n";
        return 1;
    }
    const int blocks_per_row = max_p / 4 + 2;
    const std::int64_t n_blocks = std::int64_t(rows + 1) * blocks_per_row;

    // Reference paged chain.
    f.launch(device.execution_view());
    {
        WorkspaceArena arena(std::max<std::size_t>(256, index_workspace));
        ops::QsaBlockSelection selected{buffers.ids.view, buffers.counts.view};
        ops::qsa_indexer(f.iq_output, f.cache.index, f.batch, index_env, arena, selected,
                         device.execution_view());
    }
    {
        WorkspaceArena arena(std::max<std::size_t>(256, gqa_workspace));
        ops::QsaBlockSelection selected{buffers.ids.view, buffers.counts.view};
        ops::qsa_sparse_gqa(f.query_output, buffers.gate.view, f.cache.main, f.batch, selected,
                            gqa_env, arena, buffers.attention.view, device.execution_view());
    }
    device.synchronize();
    const auto old_attention =
        from_device<std::uint16_t>(buffers.attention.device->data(), buffers.attention.host.size());
    const auto old_ids = buffers.ids.download();
    const auto old_counts = buffers.counts.download();
    const auto old_query = f.query_output.data;
    const auto old_query_host =
        from_device<std::uint16_t>(old_query, f.q.host.size());
    (void)old_query_host;

    // Seed the streamed host/direct-index pools from the pre-existing paged history. The current
    // prepare call below writes the same token/block ranges into them, exactly as an engine chunk
    // extends an already populated authority.
    KvStreamHostPool host(static_cast<std::uint64_t>(n_blocks), layout_desc.block_bytes);
    std::memset(host.data(), 0xcd, host.bytes());
    KvStreamDeviceState state(static_cast<std::int32_t>(n_blocks),
                              static_cast<std::int32_t>(n_blocks), layout_desc.block_bytes);
    CUDA_CHECK(cudaDeviceSynchronize());
    GuardedDeviceBuffer direct_index(static_cast<std::size_t>(n_blocks) * 128 * 2);
    direct_index.fill(0xa5);
    const auto seed_keys = f.keys.download();
    const auto seed_values = f.values.download();
    const auto seed_ks = f.key_scales.download();
    const auto seed_vs = f.value_scales.download();
    const auto seed_index = f.compressed.download();
    std::vector<std::uint8_t> direct_host(static_cast<std::size_t>(n_blocks) * 128 * 2, 0xa5);
    for (int b = 0; b < rows; ++b) {
        const int table_row = f.table_rows.at(b);
        if (table_row < 0) continue;
        for (int g = 0; g < blocks_per_row; ++g) {
            const int logical_page = g / 16;
            if (logical_page >= f.tables.view.ne[0]) continue;
            const int page = f.tables.at(logical_page, table_row);
            if (page < 0) continue;
            auto* block = host.block(std::uint64_t(table_row) * blocks_per_row + g);
            const auto* idx_src = reinterpret_cast<const std::uint8_t*>(
                seed_index.data() + f.compressed.index(0, g % 16, 0, page));
            std::memcpy(direct_host.data() +
                            (std::uint64_t(table_row) * blocks_per_row + g) * 128 * 2,
                        idx_src, 128 * 2);
            for (int rr = 0; rr < 4; ++rr) {
                const int j = 4 * g + rr, page_for_token = j / 64, row = j % 64;
                if (page_for_token != logical_page) continue;
                for (int h = 0; h < f.heads; ++h) {
                    const auto copy_plane = [&](const std::vector<std::uint8_t>& src_plane,
                                                std::size_t src_offset, std::size_t dst_offset,
                                                int bytes) {
                        std::memcpy(block + dst_offset, src_plane.data() + src_offset,
                                    static_cast<std::size_t>(bytes));
                    };
                    copy_plane(seed_keys, f.keys.index(0, row, h, page),
                               std::size_t(layout_desc.key_offset) + h * layout_desc.key_head +
                                   rr * layout_desc.key_row,
                               int(layout_desc.key_row));
                    copy_plane(seed_values, f.values.index(0, row, h, page),
                               std::size_t(layout_desc.value_offset) + h * layout_desc.value_head +
                                   rr * layout_desc.value_row,
                               int(layout_desc.value_row));
                    if (layout_desc.key_scale_row != 0)
                        copy_plane(seed_ks, f.key_scales.index(0, row, h, page),
                                   std::size_t(layout_desc.key_scale_offset) +
                                       h * layout_desc.key_scale_head +
                                       rr * layout_desc.key_scale_row,
                                   int(layout_desc.key_scale_row));
                    if (layout_desc.value_scale_row != 0)
                        copy_plane(seed_vs, f.value_scales.index(0, row, h, page),
                                   std::size_t(layout_desc.value_scale_offset) +
                                       h * layout_desc.value_scale_head +
                                       rr * layout_desc.value_scale_row,
                                   int(layout_desc.value_scale_row));
                }
            }
        }
    }
    direct_index.copy_from_host(direct_host.data(), direct_host.size());

    // Streamed chain on identical freshly reset inputs.
    f.reset(phase, true);

    const ops::QsaPrepareStreamCache prepare_cache{
        storage,
        f.heads,
        blocks_per_row,
        static_cast<std::uint8_t*>(host.device_view()),
        state.slots(),
        state.map().page_table,
        static_cast<std::uint8_t*>(direct_index.data()),
    };
    ops::qsa_prepare_streamed(f.projected, f.parameters, f.batch, f.rope.view, f.before,
                              prepare_cache, f.write, f.query_output, f.iq_output,
                              device.execution_view());
    device.synchronize();
    const auto new_query_host =
        from_device<std::uint16_t>(f.query_output.data, f.q.host.size());
    WorkspaceArena index_arena(std::max<std::size_t>(256, index_workspace));
    ops::QsaBlockSelection selected{buffers.ids.view, buffers.counts.view};
    const ops::QsaIndexerStreamCache index_cache{
        static_cast<const std::uint8_t*>(direct_index.data()), blocks_per_row};
    ops::qsa_indexer_streamed(f.iq_output, index_cache, f.batch, index_env, index_arena, selected,
                              device.execution_view());
    ops::detail::qsa::kv_stream_resolve_qsa_step(
        state, host, static_cast<const std::int32_t*>(buffers.ids.view.data),
        static_cast<const std::int32_t*>(buffers.counts.view.data),
        static_cast<const std::int32_t*>(f.batch.positions.data),
        static_cast<const std::int32_t*>(f.batch.valid_columns.data),
        static_cast<const std::int32_t*>(f.batch.table_rows.data), tokens, rows, blocks_per_row,
        512, device.execution_view().stream);
    WorkspaceArena gqa_arena(std::max<std::size_t>(256, gqa_workspace));
    if (std::getenv("QSA_CHECK_SLOTS") != nullptr) {
        const auto dbg_ids = buffers.ids.download();
        const auto dbg_counts = buffers.counts.download();
        std::vector<std::int32_t> pt(static_cast<std::size_t>(n_blocks));
        std::vector<std::uint8_t> sb(static_cast<std::size_t>(n_blocks) * layout_desc.block_bytes);
        cudaMemcpy(pt.data(), state.map().page_table, pt.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(sb.data(), state.slots(), sb.size(), cudaMemcpyDeviceToHost);
        int missing = 0, mismatch = 0, checked = 0;
        for (int q = 0; q < tokens * rows; ++q) {
            const int b = q / tokens, t = q % tokens;
            if (t >= f.valid.at(b)) continue;
            const int tr = f.table_rows.at(b), p = f.positions.at(t, b);
            std::vector<int> gs;
            if (((p + 1) & 3) != 0) gs.push_back(p / 4);
            for (int i = 0; i < dbg_counts[q]; ++i) gs.push_back(dbg_ids[q * 512 + i]);
            for (int g : gs) {
                const int global = tr * blocks_per_row + g;
                const int slot = pt[global];
                if (slot < 0) {
                    ++missing;
                    continue;
                }
                ++checked;
                if (std::memcmp(sb.data() + std::size_t(slot) * layout_desc.block_bytes,
                                host.block(global), layout_desc.block_bytes) != 0)
                    ++mismatch;
            }
        }
        std::cerr << "[slot-check] checked=" << checked << " missing=" << missing
                  << " mismatch=" << mismatch << '\n';
    }
    if (std::getenv("QSA_FORCE_HOST_FALLBACK") != nullptr) {
        cudaMemsetAsync(state.map().page_table, 0xff,
                        static_cast<std::size_t>(n_blocks) * sizeof(std::int32_t),
                        device.execution_view().stream);
        device.synchronize();
    }
    const ops::QsaSparseGqaStreamCache stream_cache{
        storage,
        f.heads,
        state.n_slots(),
        blocks_per_row,
        state.map().page_table,
        state.slots(),
        static_cast<const std::uint8_t*>(host.device_view()),
    };
    ops::qsa_sparse_gqa_streamed(f.query_output, buffers.gate.view, stream_cache, f.batch,
                                 selected, gqa_env, gqa_arena, buffers.attention.view,
                                 device.execution_view());
    device.synchronize();
    const auto new_attention =
        from_device<std::uint16_t>(buffers.attention.device->data(), buffers.attention.host.size());
    const auto new_ids = buffers.ids.download();
    const auto new_counts = buffers.counts.download();

    const std::string label = "streamed layer storage=" + std::to_string(int(storage)) +
                              " T=" + std::to_string(tokens) + " B=" + std::to_string(rows) +
                              " A=" + std::to_string(axes) + " phase=" + std::to_string(phase) +
                              " alias=" + std::to_string(alias) + " layout=" +
                              std::to_string(layout);
    int failures = 0;
    failures += compare_words(old_query_host.data(), new_query_host.data(), 2,
                              old_query_host.size(), label + " prepared query");
    failures += compare_words(old_counts.data(), new_counts.data(), 4, old_counts.size(),
                              label + " counts");
    const int n_q = tokens * rows;
    for (int q = 0; q < n_q; ++q) {
        const int count = old_counts[q];
        for (int i = 0; i < count; ++i) {
            const std::size_t at = std::size_t(q) * 512 + i;
            if (old_ids[at] != new_ids[at]) {
                if (failures < 4)
                    std::cerr << label << ": selected id differs q=" << q << " i=" << i
                              << " old=" << old_ids[at] << " new=" << new_ids[at] << '\n';
                ++failures;
            }
        }
    }
    failures += compare_words(old_attention.data(), new_attention.data(), 2,
                              old_attention.size(), label + " attention");
    failures += direct_index.verify_guards(label + " direct_index");
    if (failures == 0) std::cout << label << ": bit-identical layer chain\n";
    return failures ? 1 : 0;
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
        failures += run(device, 1, 1, 3, 0, 0, 0, KvCacheStorage::BFloat16);
        failures += run(device, 5, 1, 3, 1, 1, 0, KvCacheStorage::BFloat16);
        failures += run(device, 17, 2, 1, 0, 0, 1, KvCacheStorage::BFloat16);
        failures += run(device, 65, 1, 3, 1, 2, 0, KvCacheStorage::BFloat16);
        failures += run(device, 5, 2, 3, 0, 0, 0,
                        KvCacheStorage::RotatedInt4KeyInt4ValueGroup64);
        failures += run(device, 17, 2, 1, 0, 1, 1,
                        KvCacheStorage::RotatedInt4KeyInt4ValueGroup64);
        failures += run(device, 65, 1, 3, 1, 0, 0,
                        KvCacheStorage::RotatedInt4KeyInt4ValueGroup64);
        std::cout << "QSA streamed layer: " << (failures ? "FAIL" : "PASS") << '\n';
        return failures ? 1 : 0;
    } catch (const std::exception& e) {
        std::cerr << "QSA streamed layer: exception: " << e.what() << '\n';
        return 1;
    }
}
