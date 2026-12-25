// Streamed prepare parity: share all projections/weights/metadata between the old 64-token prepare
// and the streamed 4-token fork, but relocate the main K/V/scales writes into pinned host blocks
// (and, with an identity resident map, through to device slots) plus a direct GPU index-key pool.
// Encoded bytes, query outputs, records and completed index keys must all be bit-identical.
#include "prepare_fixture.h"
#include "ops/softmax_attention/qsa/kv_stream.h"
#include "ops/softmax_attention/qsa/kv_stream_host_tier.h"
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
using ops::detail::qsa::KvStreamHostPool;
using ops::detail::qsa::KvStreamHostTier;

namespace {

int mismatch_bytes(const std::uint8_t* a, const std::uint8_t* b, std::size_t n,
                   const std::string& label, int& printed) {
    for (std::size_t i = 0; i < n; ++i) {
        if (a[i] != b[i]) {
            if (printed++ < 8)
                std::cerr << label << ": byte mismatch at +" << i << " old=" << int(a[i])
                          << " new=" << int(b[i]) << '\n';
            return 1;
        }
    }
    return 0;
}

int run(DeviceContext& device, int tokens, int rows, int axes, int alias, int layout, int phase,
        KvCacheStorage storage, int query_heads = 24, bool tiered = false) {
    Fixture f(tokens, rows, axes, alias, layout, 0, storage, query_heads);
    f.reset(phase);
    // Derive the same descriptor the production helpers use from the fixture's plane schema.
    const int kv_heads = f.heads;
    const auto l = [&] {
        ninfer::ops::detail::qsa::SparseGqaStreamLayout x{};
        // The production helper is defined in sparse_gqa_launch.cu; derive the exact same fields
        // from the public block size and the known plane schema for these two supported storages.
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
        x.value_offset = std::int64_t(align16(std::uint64_t(kv_heads) * 4 * kr));
        x.key_scale_offset =
            std::int64_t(align16(std::uint64_t(x.value_offset) + std::uint64_t(kv_heads) * 4 * vr));
        x.value_scale_offset = std::int64_t(
            align16(std::uint64_t(x.key_scale_offset) + std::uint64_t(kv_heads) * 4 * ks));
        x.block_bytes =
            align16(std::uint64_t(x.value_scale_offset) + std::uint64_t(kv_heads) * 4 * vs);
        x.key_page = x.value_page = x.key_scale_page = x.value_scale_page =
            std::int64_t(x.block_bytes);
        return x;
    }();
    const auto public_bytes = ops::qsa_sparse_gqa_stream_block_bytes(storage, kv_heads);
    if (l.block_bytes != public_bytes ||
        (storage == KvCacheStorage::RotatedInt4KeyInt4ValueGroup64 && l.block_bytes != 2176)) {
        std::cerr << "unexpected stream layout bytes=" << l.block_bytes
                  << " public=" << public_bytes << '\n';
        return 1;
    }
    int max_p = -1;
    for (int b = 0; b < rows; ++b)
        for (int t = 0; t < f.valid.at(b); ++t) max_p = std::max(max_p, f.positions.at(t, b));
    if (max_p < 0) return 0;
    const int blocks_per_row = max_p / 4 + 2;
    const std::int64_t n_blocks = std::int64_t(rows + 1) * blocks_per_row;
    const int layout_bytes = static_cast<int>(l.block_bytes);

    // Reference arm.
    f.launch(device.execution_view());
    device.synchronize();
    const auto old_q = from_device<std::uint16_t>(f.query_output.data, f.q.host.size());
    const auto old_iq = from_device<std::uint16_t>(f.iq_output.data, f.iq.host.size());
    const auto old_records =
        from_device<std::uint16_t>(f.records.device->data(), f.records.host.size());
    const auto old_rope =
        from_device<std::int32_t>(f.record_rope.device->data(), f.record_rope.host.size());
    const auto old_keys = f.keys.download();
    const auto old_values = f.values.download();
    const auto old_ks = f.key_scales.download();
    const auto old_vs = f.value_scales.download();
    const auto old_ik = f.compressed.download();

    // Streamed arm on a fresh copy of the same inputs.
    f.reset(phase);
    std::unique_ptr<KvStreamHostPool> host;
    std::unique_ptr<KvStreamHostTier> tier;
    if (tiered) {
        tier = std::make_unique<KvStreamHostTier>(static_cast<std::uint64_t>(n_blocks), l.block_bytes);
        const std::vector<std::uint8_t> seed(static_cast<std::size_t>(l.block_bytes), 0xcd);
        for (std::int64_t b = 0; b < n_blocks; ++b)
            tier->write_backing_block(static_cast<std::uint64_t>(b), seed.data());
        for (std::int64_t b = 0; b < n_blocks; ++b)
            (void)tier->pin_block(static_cast<std::uint64_t>(b));
        tier->publish_mapping();
    } else {
        host = std::make_unique<KvStreamHostPool>(static_cast<std::uint64_t>(n_blocks), l.block_bytes);
        std::memset(host->data(), 0xcd, host->bytes());
    }
    std::vector<std::int32_t> table_host(static_cast<std::size_t>(n_blocks));
    for (std::int64_t i = 0; i < n_blocks; ++i) table_host[static_cast<std::size_t>(i)] = int32_t(i);
    GuardedDeviceBuffer table(static_cast<std::size_t>(n_blocks) * 4);
    table.copy_from_host(table_host.data(), table.bytes());
    GuardedDeviceBuffer slots(static_cast<std::size_t>(n_blocks) * l.block_bytes);
    slots.fill(0xa5);
    GuardedDeviceBuffer direct_index(static_cast<std::size_t>(n_blocks) * 128 * 2);
    direct_index.fill(0xa5);

    ops::QsaPrepareStreamCache stream_cache{
        storage,
        kv_heads,
        blocks_per_row,
        tiered ? nullptr : static_cast<std::uint8_t*>(host->device_view()),
        static_cast<std::uint8_t*>(slots.data()),
        static_cast<const std::int32_t*>(table.data()),
        static_cast<std::uint8_t*>(direct_index.data()),
    };
    if (tiered) {
        stream_cache.host_window = const_cast<std::uint8_t*>(tier->window_device_base());
        stream_cache.host_slot_table = tier->device_slot_table();
    }
    ops::qsa_prepare_streamed(f.projected, f.parameters, f.batch, f.rope.view, f.before,
                              stream_cache, f.write, f.query_output, f.iq_output,
                              device.execution_view());
    device.synchronize();
    if (tiered) {
        // task-18: rebuild the pinned window after the kernel wrote through its mapped device
        // view. Evicted blocks must be flushed to the backing authority and retained slots copied
        // into the new window, so every prepare-written byte still reaches the host readback.
        const std::uint64_t target =
            n_blocks > 1 ? static_cast<std::uint64_t>(n_blocks) / 2 : std::uint64_t(1);
        const auto shrunk = tier->resize_window(target);
        if (shrunk.after_blocks != target ||
            shrunk.retained_blocks + shrunk.flushed_blocks !=
                static_cast<std::uint64_t>(n_blocks)) {
            std::cerr << "streamed prepare: window resize lost its mappings\n";
            return 1;
        }
        tier->flush_all();
    }

    const auto new_q = from_device<std::uint16_t>(f.query_output.data, f.q.host.size());
    const auto new_iq = from_device<std::uint16_t>(f.iq_output.data, f.iq.host.size());
    const auto new_records =
        from_device<std::uint16_t>(f.records.device->data(), f.records.host.size());
    const auto new_rope =
        from_device<std::int32_t>(f.record_rope.device->data(), f.record_rope.host.size());
    const auto slot_bytes = from_device<std::uint8_t>(slots.data(), slots.bytes());
    const auto index_bytes = from_device<std::uint8_t>(direct_index.data(), direct_index.bytes());

    const std::string label = "streamed prepare storage=" + std::to_string(int(storage)) +
                              " T=" + std::to_string(tokens) + " B=" + std::to_string(rows) +
                              " A=" + std::to_string(axes) + " phase=" + std::to_string(phase) +
                              " heads=" + std::to_string(kv_heads);
    int failures = 0;
    int printed = 0;
    failures += mismatch_bytes(reinterpret_cast<const std::uint8_t*>(old_q.data()),
                               reinterpret_cast<const std::uint8_t*>(new_q.data()),
                               old_q.size() * 2, label + " q", printed);
    failures += mismatch_bytes(reinterpret_cast<const std::uint8_t*>(old_iq.data()),
                               reinterpret_cast<const std::uint8_t*>(new_iq.data()),
                               old_iq.size() * 2, label + " iq", printed);
    failures += mismatch_bytes(reinterpret_cast<const std::uint8_t*>(old_records.data()),
                               reinterpret_cast<const std::uint8_t*>(new_records.data()),
                               old_records.size() * 2, label + " records", printed);
    failures += mismatch_bytes(reinterpret_cast<const std::uint8_t*>(old_rope.data()),
                               reinterpret_cast<const std::uint8_t*>(new_rope.data()),
                               old_rope.size() * 4, label + " record_rope", printed);

    const auto compare_rows = [&](const std::vector<std::uint8_t>& old_plane,
                                  const std::uint8_t* host_block, const std::uint8_t* slot_block,
                                  std::size_t old_offset, std::size_t new_offset, int bytes,
                                  const char* what) {
        failures += mismatch_bytes(old_plane.data() + old_offset, host_block + new_offset, bytes,
                                   label + " " + what + " host", printed);
        failures += mismatch_bytes(old_plane.data() + old_offset, slot_block + new_offset, bytes,
                                   label + " " + what + " slot", printed);
    };
    for (int b = 0; b < rows; ++b) {
        const int table_row = f.table_rows.at(b);
        if (table_row < 0) continue;
        for (int t = 0; t < f.valid.at(b); ++t) {
            const int p = f.positions.at(t, b);
            const int page = f.tables.at(p / 64, table_row);
            const int row = p % 64;
            const std::int64_t global = std::int64_t(table_row) * blocks_per_row + p / 4;
            const std::uint8_t* hb = tiered
                                         ? tier->backing_block(static_cast<std::uint64_t>(global))
                                         : host->block(static_cast<std::uint64_t>(global));
            const std::uint8_t* sb = slot_bytes.data() + global * layout_bytes;
            for (int h = 0; h < f.heads; ++h) {
                const std::size_t ko = f.keys.index(0, row, h, page);
                const std::size_t vo = f.values.index(0, row, h, page);
                const std::size_t dk = std::size_t(l.key_offset) + h * l.key_head +
                                       (p & 3) * l.key_row;
                const std::size_t dv = std::size_t(l.value_offset) + h * l.value_head +
                                       (p & 3) * l.value_row;
                compare_rows(old_keys, hb, sb, ko, dk, int(l.key_row), "key");
                compare_rows(old_values, hb, sb, vo, dv, int(l.value_row), "value");
                if (l.key_scale_row != 0) {
                    const std::size_t so = f.key_scales.index(0, row, h, page);
                    const std::size_t dso = std::size_t(l.key_scale_offset) + h * l.key_scale_head +
                                            (p & 3) * l.key_scale_row;
                    compare_rows(old_ks, hb, sb, so, dso, int(l.key_scale_row), "key_scale");
                }
                if (l.value_scale_row != 0) {
                    const std::size_t so = f.value_scales.index(0, row, h, page);
                    const std::size_t dso = std::size_t(l.value_scale_offset) +
                                            h * l.value_scale_head +
                                            (p & 3) * l.value_scale_row;
                    compare_rows(old_vs, hb, sb, so, dso, int(l.value_scale_row), "value_scale");
                }
            }
            if ((p & 3) == 3) {
                const std::size_t old_index_offset =
                    f.compressed.index(0, (p / 4) % 16, 0, page);
                const std::uint8_t* old_ptr = reinterpret_cast<const std::uint8_t*>(
                    old_ik.data() + old_index_offset);
                const std::uint8_t* new_ptr = index_bytes.data() + global * 128 * 2;
                if (std::memcmp(old_ptr, new_ptr, 128 * 2) != 0) {
                    if (printed++ < 8)
                        std::cerr << label << ": completed index block differs g=" << p / 4 << '\n';
                    ++failures;
                }
            }
        }
    }
    failures += table.verify_guards(label + " table");
    failures += slots.verify_guards(label + " slots");
    failures += direct_index.verify_guards(label + " index");
    if (failures == 0) std::cout << label << ": bit-identical encoded cache\n";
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
        failures += run(device, 5, 1, 3, 3, 0, 0, KvCacheStorage::BFloat16);
        failures += run(device, 17, 2, 1, 0, 1, 0, KvCacheStorage::BFloat16);
        failures += run(device, 65, 1, 3, 1, 0, 1, KvCacheStorage::BFloat16);
        failures += run(device, 1, 1, 3, 0, 0, 0, KvCacheStorage::RotatedInt4KeyInt4ValueGroup64);
        failures += run(device, 5, 1, 3, 0, 0, 1, KvCacheStorage::RotatedInt4KeyInt4ValueGroup64);
        failures += run(device, 17, 2, 1, 3, 1, 0,
                        KvCacheStorage::RotatedInt4KeyInt4ValueGroup64);
        failures += run(device, 65, 1, 3, 0, 0, 2,
                        KvCacheStorage::RotatedInt4KeyInt4ValueGroup64);
        failures += run(device, 9, 1, 3, 0, 0, 0, KvCacheStorage::BFloat16, 12);
        failures += run(device, 5, 1, 3, 0, 0, 1, KvCacheStorage::BFloat16, 24, true);
        failures += run(device, 17, 2, 1, 3, 1, 0,
                        KvCacheStorage::RotatedInt4KeyInt4ValueGroup64, 24, true);
        std::cout << "QSA streamed prepare: " << (failures ? "FAIL" : "PASS") << '\n';
        return failures ? 1 : 0;
    } catch (const std::exception& e) {
        std::cerr << "QSA streamed prepare: exception: " << e.what() << '\n';
        return 1;
    }
}
