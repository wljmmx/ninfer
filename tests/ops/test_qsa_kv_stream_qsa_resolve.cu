// Parallel QSA-native resolver invariants: query-major selections, table-row composite ids, forced
// partial tails, device-advanced epochs, hits/misses, eviction, upload-to-slot parity, and overflow
// with no residency mutation.
#include "ops/softmax_attention/qsa/kv_stream.h"

#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace ninfer::ops::detail::qsa;

#define CK(x)                                                                                 \
    do {                                                                                      \
        auto e_ = (x);                                                                        \
        if (e_ != cudaSuccess) {                                                              \
            std::fprintf(stderr, "cuda %s at %s:%d\n", cudaGetErrorString(e_), __FILE__,     \
                         __LINE__);                                                           \
            return 1;                                                                         \
        }                                                                                     \
    } while (0)

int main() {
    constexpr int rows = 3, tokens = 2, n_q = rows * tokens;
    constexpr int blocks_per_row = 16, n_blocks = (rows + 1) * blocks_per_row;
    constexpr int n_slots = 8, cap = 4, block_bytes = 64;
    const std::vector<std::int32_t> positions = {5, 6, 12, 13, 3, -1};
    const std::vector<std::int32_t> valid = {2, 2, 1};
    const std::vector<std::int32_t> table_rows = {2, 0, 1};

    KvStreamHostPool host(n_blocks, block_bytes);
    for (int b = 0; b < n_blocks; ++b)
        for (int i = 0; i < block_bytes; ++i)
            host.block(b)[i] = static_cast<std::uint8_t>((b * 37 + i * 13 + 7) & 255);
    CK(cudaDeviceSynchronize());
    KvStreamDeviceState state(n_blocks, n_slots, block_bytes);
    CK(cudaDeviceSynchronize());

    std::int32_t *d_pos = nullptr, *d_valid = nullptr, *d_rows = nullptr, *d_ids = nullptr,
                 *d_counts = nullptr;
    CK(cudaMalloc(&d_pos, n_q * 4));
    CK(cudaMalloc(&d_valid, rows * 4));
    CK(cudaMalloc(&d_rows, rows * 4));
    CK(cudaMalloc(&d_ids, n_q * cap * 4));
    CK(cudaMalloc(&d_counts, n_q * 4));
    CK(cudaMemcpy(d_pos, positions.data(), n_q * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_valid, valid.data(), rows * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_rows, table_rows.data(), rows * 4, cudaMemcpyHostToDevice));

    auto step = [&](const std::vector<std::vector<std::int32_t>>& qids, bool expect_overflow,
                    int expected_hits, int expected_misses, int expected_epoch) -> int {
        std::vector<std::int32_t> ids(n_q * cap, -1), counts(n_q, 0);
        for (int q = 0; q < n_q; ++q) {
            if (static_cast<int>(qids[q].size()) > cap) return 1;
            counts[q] = static_cast<int>(qids[q].size());
            for (int i = 0; i < counts[q]; ++i) ids[q * cap + i] = qids[q][i];
        }
        std::vector<std::int32_t> expected_blocks;
        for (int q = 0; q < n_q; ++q) {
            const int b = q / tokens, t = q % tokens;
            if (t >= valid[b]) continue;
            const int base = table_rows[b] * blocks_per_row;
            const int p = positions[q];
            if (((p + 1) & 3) != 0) expected_blocks.push_back(base + (p >> 2));
            for (int i = 0; i < counts[q]; ++i)
                expected_blocks.push_back(base + ids[q * cap + i]);
        }
        std::sort(expected_blocks.begin(), expected_blocks.end());
        expected_blocks.erase(std::unique(expected_blocks.begin(), expected_blocks.end()),
                              expected_blocks.end());

        std::vector<std::int32_t> before_pt(n_blocks), ctl(8), pt(n_blocks), sb(n_slots), ss(n_slots),
            ref(n_slots), seen(n_blocks);
        CK(cudaMemcpy(before_pt.data(), state.map().page_table, n_blocks * 4,
                      cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(d_ids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_counts, counts.data(), counts.size() * 4, cudaMemcpyHostToDevice));
        kv_stream_resolve_qsa_step(state, host, d_ids, d_counts, d_pos, d_valid, d_rows, tokens,
                                   rows, blocks_per_row, cap, 0);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(ctl.data(), state.map().ctl, 8 * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(pt.data(), state.map().page_table, n_blocks * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(sb.data(), state.map().slot_block, n_slots * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(ss.data(), state.map().slot_stamp, n_slots * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(ref.data(), state.map().slot_ref, n_slots * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(seen.data(), state.map().seen_stamp, n_blocks * 4, cudaMemcpyDeviceToHost));
        std::vector<std::uint8_t> slots(n_slots * block_bytes);
        CK(cudaMemcpy(slots.data(), state.slots(), slots.size(), cudaMemcpyDeviceToHost));

        if (ctl[0] != expected_epoch) {
            std::fprintf(stderr, "epoch %d != %d\n", ctl[0], expected_epoch);
            return 1;
        }
        if (expect_overflow) {
            if (ctl[3] == 0 || ctl[2] != 0) {
                std::fprintf(stderr, "expected overflow got ctl3=%d misses=%d distinct=%zu\n",
                             ctl[3], ctl[2], expected_blocks.size());
                return 1;
            }
            if (pt != before_pt) {
                std::fprintf(stderr, "overflow mutated residency map\n");
                return 1;
            }
            std::printf("QSA parallel resolver: overflow epoch=%d distinct=%zu unchanged-map ok\n",
                        ctl[0], expected_blocks.size());
            return 0;
        }
        if (ctl[3] != 0 || ctl[2] != expected_misses || ctl[4] != expected_hits ||
            ctl[2] + ctl[4] != static_cast<int>(expected_blocks.size())) {
            std::fprintf(stderr, "step accounting ctl3=%d misses=%d hits=%d distinct=%zu\n",
                         ctl[3], ctl[2], ctl[4], expected_blocks.size());
            return 1;
        }
        // Inverse consistency and data integrity for every requested block.
        for (int s = 0; s < n_slots; ++s) {
            if (sb[s] >= 0) {
                if (pt[sb[s]] != s) {
                    std::fprintf(stderr, "slot %d -> block %d -> slot %d\n", s, sb[s],
                                 pt[sb[s]]);
                    return 1;
                }
            }
        }
        for (const auto b : expected_blocks) {
            const int s = pt[b];
            if (s < 0 || s >= n_slots || sb[s] != b) {
                std::fprintf(stderr, "requested block %d unresolved (slot %d)\n", b, s);
                return 1;
            }
            if (std::memcmp(slots.data() + s * block_bytes, host.block(b), block_bytes) != 0) {
                std::fprintf(stderr, "slot data mismatch block %d slot %d\n", b, s);
                return 1;
            }
        }
        std::printf("QSA parallel resolver: epoch=%d distinct=%zu hits=%d misses=%d ok\n", ctl[0],
                    expected_blocks.size(), ctl[4], ctl[2]);
        return 0;
    };

    // Select enough blocks+tails to fill all 8 slots (no overflow).
    const std::vector<std::vector<std::int32_t>> first = {{{0, 2}}, {{4}}, {{1, 3}}, {{5, 7}}, {}, {}};
    if (step(first, false, 0, 8, 1) != 0) return 1;
    if (step(first, false, 8, 0, 2) != 0) return 1;
    // Replaces block 7 with block 8: one protected-aware eviction, seven hits.
    const std::vector<std::vector<std::int32_t>> second = {{{0, 2}}, {{4}}, {{1, 3}}, {{5, 8}}, {}, {}};
    if (step(second, false, 7, 1, 3) != 0) return 1;
    // 24 distinct ids > 8 slots: overflow must leave the map untouched.
    const std::vector<std::vector<std::int32_t>> overflow = {
        {{0, 1, 2, 3}}, {{4, 5, 6, 7}}, {{8, 9, 10, 11}}, {{12, 13, 14, 15}}, {}, {}};
    if (step(overflow, true, 0, 0, 4) != 0) return 1;
    // Resolver recovers after overflow; all eight blocks are still resident.
    if (step(second, false, 8, 0, 5) != 0) return 1;

    std::printf("QSA parallel resolver: PASS\n");
    return 0;
}
