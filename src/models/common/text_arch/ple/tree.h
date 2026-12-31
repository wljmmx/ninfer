#pragma once

#include "models/common/text_arch/ple/hash.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>

// Tree-16 PLE per-node helpers (task-51). Pure Host code: no CUDA type is named here.
//
// A tree verify rectangle's columns are tree nodes, not a token sequence: column u's token context
// is its ancestor chain (root column 0, parent[u] < u), never the preceding columns. The two
// pieces of PLE state that depend on preceding tokens are therefore computed per node:
//   * the n-gram hash tail: the two tokens immediately preceding u on its ancestor path (or the
//     slot's persistent tail / EOS at the root), and
//   * the four-tap convolution: the 9 normalized records preceding u on its ancestor path, padded
//     by the slot's persistent nine-column history (see ple_tree16_conv_taps).
// The accepted path advances the persistent history with df2_tree16_ple_commit_path and the Host
// hash tail with ple_tree16_commit_tail; sibling nodes never enter either.
//
// `parents` is row-major [batch][columns]: parents[b * columns + u] is -1 for the anchor (column 0)
// and inert tail columns (u >= live_nodes[b]), and in [0, u) for every live node u > 0. The device
// counterparts are df2_tree16_ple_conv_add_norm (ops/dflash2/tree16_ple.cu) and
// df2_tree16_ple_commit_path (ops/dflash2/dflash2_tree16.cu).

namespace ninfer::models::text_arch {

inline constexpr int kPleTreeMaxColumns = 16;

// One N source of a node's convolution/persistent-history window: either a column of the slot's
// persistent nine-column history (0 oldest .. 8 newest) or the record of the node at `index` on
// the ancestor path.
struct PleTree16ConvSource {
    bool from_before = true;
    std::int32_t index = 0;
    bool operator==(const PleTree16ConvSource&) const = default;
};

// Ancestor chain of `column`, depth 0 (root column 0) first; returns the chain length
// (= depth + 1) or -1 when the parent array is not a valid rooted tree (non-root with -1 parent,
// parent >= node, or a cycle longer than the column count).
[[nodiscard]] inline int ple_tree16_chain(const std::int32_t* parents, int columns, int column,
                                          std::int32_t* chain_out) noexcept {
    if (parents == nullptr || chain_out == nullptr || columns < 1 ||
        columns > kPleTreeMaxColumns || column < 0 || column >= columns) {
        return -1;
    }
    int count = 0;
    int current = column;
    while (current >= 0) {
        if (count >= columns) { return -1; }
        chain_out[count++] = current;
        const int parent = parents[current];
        if (parent < 0) {
            // Only the anchor (column 0) is a root.
            if (current != 0) { return -1; }
            break;
        }
        if (parent >= current) { return -1; }
        current = parent;
    }
    if (count < 1 || chain_out[count - 1] != 0) { return -1; }
    // Collected child-first (column, parent, ..., root); reverse to depth order.
    std::reverse(chain_out, chain_out + count);
    return count;
}

// The N column at sequence index k (relative to the anchor at depth 0) of a live tree node:
// k < 0 -> persistent history column k + 9 (k >= -9); k >= 0 -> record column of the ancestor at
// depth k. Returns false for an invalid tree, a non-live column or an out-of-range k.
[[nodiscard]] inline bool ple_tree16_conv_source(const std::int32_t* parents, int columns,
                                                 int column, int live_nodes, int k,
                                                 PleTree16ConvSource& out) noexcept {
    if (parents == nullptr || columns < 1 || columns > kPleTreeMaxColumns || column < 0 ||
        column >= columns || live_nodes < 1 || live_nodes > columns || column >= live_nodes) {
        return false;
    }
    std::int32_t chain[kPleTreeMaxColumns];
    const int count = ple_tree16_chain(parents, columns, column, chain);
    if (count < 1) { return false; }
    const int depth = count - 1;
    if (k < depth - 9 || k > depth) { return false; }
    if (k < 0) {
        out = PleTree16ConvSource{true, k + 9};
    } else {
        const std::int32_t source = chain[k];
        if (source < 0 || source >= columns) { return false; }
        out = PleTree16ConvSource{false, source};
    }
    return true;
}

// The four dilation taps of a live tree node: tap j reads N[depth - 9 + 3*j] (tap 0 reads the
// oldest of the nine preceding columns, tap 3 the node's own record). Returns false when the
// tree/parent array or the column is invalid.
[[nodiscard]] inline bool ple_tree16_conv_taps(const std::int32_t* parents, int columns,
                                               int column, int live_nodes,
                                               PleTree16ConvSource out[4]) noexcept {
    if (parents == nullptr || columns < 1 || columns > kPleTreeMaxColumns || column < 0 ||
        column >= columns || live_nodes < 1 || live_nodes > columns || column >= live_nodes) {
        return false;
    }
    std::int32_t chain[kPleTreeMaxColumns];
    const int count = ple_tree16_chain(parents, columns, column, chain);
    if (count < 1) { return false; }
    const int depth = count - 1;
    for (int tap = 0; tap < 4; ++tap) {
        const int k = depth - 9 + tap * 3;
        if (k < 0) {
            out[tap] = PleTree16ConvSource{true, k + 9};
        } else {
            out[tap] = PleTree16ConvSource{false, chain[k]};
        }
    }
    return true;
}

// The nine-column history snapshot after committing through the node at `column` (mirror of
// tree16_ple_history_sources with licensed_count = depth + 1): slot j (0 oldest .. 8 newest) is
// the persistent history column k + 9 for k = depth + 1 - 9 + j < 0, or the record at chain[k].
// Returns false for an invalid tree/column.
[[nodiscard]] inline bool ple_tree16_history_after(const std::int32_t* parents, int columns,
                                                   int column, int live_nodes,
                                                   PleTree16ConvSource out[9]) noexcept {
    if (parents == nullptr || columns < 1 || columns > kPleTreeMaxColumns || column < 0 ||
        column >= columns || live_nodes < 1 || live_nodes > columns || column >= live_nodes) {
        return false;
    }
    std::int32_t chain[kPleTreeMaxColumns];
    const int count = ple_tree16_chain(parents, columns, column, chain);
    if (count < 1) { return false; }
    const int licensed = count; // depth + 1
    for (int j = 0; j < 9; ++j) {
        const int k = licensed - 9 + j;
        if (k < 0) {
            out[j] = PleTree16ConvSource{true, k + 9};
        } else {
            out[j] = PleTree16ConvSource{false, chain[k]};
        }
    }
    return true;
}

// Hashes every live tree column with the two tokens that precede it on its ancestor path.
//   depth 0 (anchor): tail = base_tails[b]
//   depth 1:          tail = {base_tails[b][1], ids[parent]}
//   depth >= 2:       tail = {ids[grandparent], ids[parent]}
// ids/parents are row-major [batch][columns], live_nodes/base_tails are [batch], and output is
// [batch][columns][kPleHeads] (16 global rows per column, head order). Columns at or past
// live_nodes[b] are written as sixteen zero rows: their embedding is zeroed at seal and never
// read. Throws std::invalid_argument for an inconsistent array size, an invalid tree, a negative
// token id or an invalid hash head.
inline void ple_tree16_hash_rows(std::span<const std::int32_t> ids,
                                 std::span<const std::int32_t> parents,
                                 std::span<const std::uint32_t> live_nodes,
                                 std::span<const std::array<std::int32_t, 2>> base_tails,
                                 std::int32_t eos, const ple::PleHashControls& controls,
                                 std::span<std::uint32_t> output) {
    constexpr std::size_t kHeads = kPleHeads;
    const std::size_t batch = live_nodes.size();
    if (batch == 0 || base_tails.size() < batch || ids.size() != parents.size() ||
        ids.size() % batch != 0) {
        throw std::invalid_argument("PLE tree hash: inconsistent ids/parents/batch arrays");
    }
    const std::size_t columns = ids.size() / batch;
    if (columns < 1 || columns > kPleTreeMaxColumns || output.size() != ids.size() * kHeads) {
        throw std::invalid_argument("PLE tree hash: invalid columns or output size");
    }
    for (std::size_t b = 0; b < batch; ++b) {
        const std::size_t live = live_nodes[b];
        if (live < 1 || live > columns) {
            throw std::invalid_argument("PLE tree hash: a row's live node count is outside the window");
        }
        const std::size_t row = b * columns;
        const auto base = base_tails[b];
        if (base[0] < 0 || base[1] < 0) {
            throw std::invalid_argument("PLE tree hash: negative base tail");
        }
        for (std::size_t u = 0; u < columns; ++u) {
            std::uint32_t* const rows = output.data() + (row + u) * kHeads;
            if (u >= live) {
                std::fill(rows, rows + kHeads, 0u);
                continue;
            }
            const std::int32_t* const row_parents = parents.data() + row;
            std::array<std::int32_t, 2> tail{};
            if (u == 0) {
                if (row_parents[0] != -1) {
                    throw std::invalid_argument("PLE tree hash: the anchor column must have parent -1");
                }
                tail = base;
            } else {
                const std::int32_t parent = row_parents[u];
                if (parent < 0 || static_cast<std::size_t>(parent) >= u) {
                    throw std::invalid_argument("PLE tree hash: a live node's parent is out of order");
                }
                const std::int32_t grandparent = row_parents[parent];
                if (grandparent == -1) {
                    // parent is the root: one committed ancestor token plus the slot base tail.
                    tail = {base[1], ids[row + static_cast<std::size_t>(parent)]};
                } else {
                    if (grandparent < 0 || grandparent >= parent) {
                        throw std::invalid_argument("PLE tree hash: invalid ancestor chain");
                    }
                    tail = {ids[row + static_cast<std::size_t>(grandparent)],
                            ids[row + static_cast<std::size_t>(parent)]};
                }
            }
            // ple_hash validates ids/tail/eos/head domains and throws on a negative id.
            ple_hash(std::span<const std::int32_t>(&ids[row + u], 1), tail, eos, controls,
                     std::span<std::uint32_t>(rows, kHeads));
        }
    }
}

// Host hash tail after committing `count` accepted nodes of one row along `path` (path[k] is the
// window column of the k-th accepted node, path[0] = the anchor). Mirrors PleTextStage's chain
// rule: with count >= 2 the tail is the last two committed ids, otherwise the previous tail's
// newest id plus the single committed id. Returns `previous_tail` unchanged for count == 0.
inline std::array<std::int32_t, 2>
ple_tree16_commit_tail(std::span<const std::int32_t> window_ids, int tokens, int row,
                       std::span<const std::int32_t> path_row, std::uint32_t count,
                       std::array<std::int32_t, 2> previous_tail) {
    if (count == 0) { return previous_tail; }
    if (row < 0 || tokens < 1 || path_row.size() < count ||
        window_ids.size() < static_cast<std::size_t>(row + 1) * static_cast<std::size_t>(tokens)) {
        throw std::invalid_argument("PLE tree commit tail: path/count out of range");
    }
    const auto token_at = [&](std::uint32_t k) {
        const std::int32_t column = path_row[k];
        if (column < 0 || column >= tokens) {
            throw std::invalid_argument("PLE tree commit tail: path column outside the window");
        }
        const std::int32_t id = window_ids[static_cast<std::size_t>(row) * tokens + column];
        if (id < 0) { throw std::invalid_argument("PLE tree commit tail: negative token id"); }
        return id;
    };
    if (count >= 2) { return {token_at(count - 2), token_at(count - 1)}; }
    return {previous_tail[1], token_at(0)};
}

} // namespace ninfer::models::text_arch
