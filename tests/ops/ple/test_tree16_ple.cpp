// Host-only gate for the Tree-16 PLE per-node contract (models/common/text_arch/ple/tree.h,
// task-51). Pure Host code: no Device, no artifact, no model. Pins:
//   * tree-aware n-gram hash rows: every node hashes with the two tokens preceding it on its
//     ancestor path (the slot base tail at the anchor), and a chain tree equals ple_hash over the
//     linear token sequence word for word;
//   * sibling isolation: one branch's token ids never enter another branch's hash tail;
//   * ancestor convolution sources: the four dilated taps (9, 6, 3, 0) read the node's own
//     ancestor records or the persistent nine-column history, never a non-ancestor column; a
//     chain tree reduces to the existing contiguous-prefix rule;
//   * single-path vs chain: each tree node's convolution equals running the chain formula over
//     the sequence formed by the persistent history plus that node's ancestor path, bit for bit;
//   * the accepted-path hash-tail rule (commit_path) matches advance_tail on a chain path;
//   * invalid trees / out-of-range operands are refused instead of reading arbitrary columns.
#include "models/common/text_arch/ple/tree.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ninfer::models::text_arch;

namespace {

int failures = 0;

void check(bool condition, const std::string& label) {
    if (condition) { return; }
    std::fprintf(stderr, "FAILED: %s\n", label.c_str());
    ++failures;
}

PleHashControls make_controls() {
    PleHashControls controls{};
    controls.multipliers = {0x1E3779B97F4A7C15LL, 0x22B2AE3D27D4EB4FLL,
                            0x165667B19E3779F9LL};
    for (int head = 0; head < 16; ++head) {
        controls.vocab_sizes[head] = 1009 + 37 * head;
        controls.offsets[head] = 100000 + 5000 * head;
    }
    return controls;
}

std::vector<std::int32_t> chain_parents(int columns) {
    std::vector<std::int32_t> parents(static_cast<std::size_t>(columns), -1);
    for (int u = 1; u < columns; ++u) { parents[static_cast<std::size_t>(u)] = u - 1; }
    return parents;
}

std::vector<std::uint32_t> hash_reference_chain(const std::vector<std::int32_t>& ids, int columns,
                                                int batch,
                                                const std::vector<std::array<std::int32_t, 2>>& tails,
                                                std::int32_t eos, const PleHashControls& controls) {
    std::vector<std::uint32_t> out(ids.size() * kPleHeads);
    for (int b = 0; b < batch; ++b) {
        ple_hash(std::span<const std::int32_t>(ids.data() + std::size_t(b) * columns, columns),
                 tails[static_cast<std::size_t>(b)], eos, controls,
                 std::span<std::uint32_t>(out.data() + std::size_t(b) * columns * kPleHeads,
                                          std::size_t(columns) * kPleHeads));
    }
    return out;
}

std::vector<std::uint32_t> hash_one(std::int32_t id, std::array<std::int32_t, 2> tail,
                                    std::int32_t eos, const PleHashControls& controls) {
    std::vector<std::uint32_t> out(kPleHeads);
    ple_hash(std::span<const std::int32_t>(&id, 1), tail, eos, controls,
             std::span<std::uint32_t>(out.data(), out.size()));
    return out;
}

void test_chain_hash_matches_ple_hash() {
    constexpr int columns = 6, batch = 2;
    const PleHashControls controls = make_controls();
    const std::int32_t eos = 0;
    std::vector<std::int32_t> ids = {10, 11, 12, 13, 14, 15, 20, 21, 22, 23, 24, 25};
    const auto parents = chain_parents(columns);
    std::vector<std::int32_t> tree_parents;
    for (int b = 0; b < batch; ++b) {
        tree_parents.insert(tree_parents.end(), parents.begin(), parents.end());
    }
    const std::vector<std::uint32_t> live(batch, columns);
    const std::vector<std::array<std::int32_t, 2>> tails = {{3, 4}, {7, 8}};
    std::vector<std::uint32_t> out(ids.size() * kPleHeads);
    ple_tree16_hash_rows(ids, tree_parents, live, tails, eos, controls, out);
    const auto reference = hash_reference_chain(ids, columns, batch, tails, eos, controls);
    check(out == reference, "chain tree hash rows equal ple_hash over the linear sequence");
}

void test_branch_ancestor_tails() {
    const PleHashControls controls = make_controls();
    const std::int32_t eos = 0;
    // 0 root; 1,2 children of 0; 3 child of 1; 4 child of 2; 5 child of 3.
    const std::vector<std::int32_t> ids = {100, 101, 102, 103, 104, 105};
    const std::vector<std::int32_t> parents = {-1, 0, 0, 1, 2, 3};
    const std::array<std::int32_t, 2> base = {5, 6};
    const std::vector<std::uint32_t> live = {6};
    const std::vector<std::array<std::int32_t, 2>> tails = {base};
    const std::array<std::array<std::int32_t, 2>, 6> expected = {{
        {5, 6},       // anchor: persistent tail
        {6, 100},     // depth 1: base newest + root
        {6, 100},     // sibling of 1 sees only the root
        {100, 101},   // depth 2: root + parent 1
        {100, 102},   // depth 2: root + parent 2 (sibling branch)
        {101, 103},   // depth 3: parent 1 + parent 3
    }};
    std::vector<std::uint32_t> out(ids.size() * kPleHeads);
    ple_tree16_hash_rows(ids, parents, live, tails, eos, controls, out);
    for (std::size_t u = 0; u < ids.size(); ++u) {
        const auto expected_rows = hash_one(ids[u], expected[u], eos, controls);
        const auto slice = std::span<const std::uint32_t>(out.data() + u * kPleHeads, kPleHeads);
        check(std::equal(slice.begin(), slice.end(), expected_rows.begin()),
              "branch node " + std::to_string(u) + " hashes with its ancestor-path tail");
    }
    // A column-order tail for node 4 would be {102, 103}; the ancestor tail must not produce it.
    const auto column_order = hash_one(ids[4], {102, 103}, eos, controls);
    const auto ancestor = std::span<const std::uint32_t>(out.data() + 4 * kPleHeads, kPleHeads);
    check(!std::equal(ancestor.begin(), ancestor.end(), column_order.begin()),
          "a sibling branch never hashes with the preceding column's tokens");
}

void test_live_tail_columns_are_zero() {
    const PleHashControls controls = make_controls();
    const std::vector<std::int32_t> ids = {1, 2, 3, 4, 5};
    const std::vector<std::int32_t> parents = {-1, 0, 1, -1, -1};
    const std::vector<std::uint32_t> live = {3};
    const std::vector<std::array<std::int32_t, 2>> tails = {{8, 9}};
    std::vector<std::uint32_t> out(ids.size() * kPleHeads, 0xDEADu);
    ple_tree16_hash_rows(ids, parents, live, tails, 0, controls, out);
    for (std::size_t u = 3; u < ids.size(); ++u) {
        const auto slice = std::span<const std::uint32_t>(out.data() + u * kPleHeads, kPleHeads);
        check(std::all_of(slice.begin(), slice.end(), [](std::uint32_t v) { return v == 0; }),
              "inert tail column hashes to zero rows");
    }
}

void test_conv_sources_chain_matches_chain_window() {
    constexpr int columns = 12;
    const auto parents = chain_parents(columns);
    constexpr int live = columns;
    for (int u = 0; u < columns; ++u) {
        PleTree16ConvSource taps[4];
        check(ple_tree16_conv_taps(parents.data(), columns, u, live, taps),
              "chain node has four taps");
        for (int tap = 0; tap < 4; ++tap) {
            const int k = u - 9 + tap * 3;
            const PleTree16ConvSource expected =
                k < 0 ? PleTree16ConvSource{true, k + 9} : PleTree16ConvSource{false, k};
            check(taps[tap] == expected, "chain tap matches N[u-9+3*tap]");
        }
        for (int k = u - 9; k <= u; ++k) {
            PleTree16ConvSource source;
            check(ple_tree16_conv_source(parents.data(), columns, u, live, k, source),
                  "chain N[k] resolves");
            const PleTree16ConvSource expected =
                k < 0 ? PleTree16ConvSource{true, k + 9} : PleTree16ConvSource{false, k};
            check(source == expected, "chain N[k] source");
        }
        PleTree16ConvSource snapshot[9];
        check(ple_tree16_history_after(parents.data(), columns, u, live, snapshot),
              "chain history snapshot resolves");
        for (int j = 0; j < 9; ++j) {
            const int k = (u + 1) - 9 + j;
            const PleTree16ConvSource expected =
                k < 0 ? PleTree16ConvSource{true, k + 9} : PleTree16ConvSource{false, k};
            check(snapshot[j] == expected, "chain nine-column snapshot");
        }
    }
    // Out-of-range N index is refused, not silently clamped.
    PleTree16ConvSource unused;
    check(!ple_tree16_conv_source(parents.data(), columns, 0, live, 1, unused),
          "N past the node's own record is refused");
    check(!ple_tree16_conv_source(parents.data(), columns, 0, live, -10, unused),
          "N older than the nine-column history is refused");
}

void test_conv_sources_branch() {
    constexpr int columns = 10;
    // Branch A: 0 -> 1 -> 2 -> 3 -> 4 -> 5 (depth 5, column 5).
    // Branch B: 0 -> 6 -> 7 -> 8 -> 9 (depth 4, column 9).
    const std::vector<std::int32_t> parents = {-1, 0, 1, 2, 3, 4, 0, 6, 7, 8};
    constexpr int live = columns;
    PleTree16ConvSource taps[4];
    // Node 5, depth 5: k = -4, -1, 2, 5.
    check(ple_tree16_conv_taps(parents.data(), columns, 5, live, taps), "node 5 taps");
    check(taps[0] == (PleTree16ConvSource{true, 5}) &&
              taps[1] == (PleTree16ConvSource{true, 8}) &&
              taps[2] == (PleTree16ConvSource{false, 2}) &&
              taps[3] == (PleTree16ConvSource{false, 5}),
          "depth-5 node taps: history, history, depth-2 ancestor, self");
    // Node 9, depth 4: k = -5, -2, 1, 4.
    check(ple_tree16_conv_taps(parents.data(), columns, 9, live, taps), "node 9 taps");
    check(taps[0] == (PleTree16ConvSource{true, 4}) &&
              taps[1] == (PleTree16ConvSource{true, 7}) &&
              taps[2] == (PleTree16ConvSource{false, 6}) &&
              taps[3] == (PleTree16ConvSource{false, 9}),
          "depth-4 node taps: its own branch ancestor, never the sibling branch");
    // Sibling branches at the same depth read different ancestor records for tap 2.
    check(taps[2].index == 6, "branch B reads its depth-1 ancestor column 6");
    PleTree16ConvSource taps_a[4];
    check(ple_tree16_conv_taps(parents.data(), columns, 4, live, taps_a), "node 4 taps");
    check(taps_a[2] == (PleTree16ConvSource{false, 1}),
          "branch A depth-4 node reads its own depth-1 ancestor column 1");
    // A tail column (>= live) resolves nothing.
    check(!ple_tree16_conv_taps(parents.data(), columns, 5, 5, taps),
          "a non-live column has no convolution sources");
}

// Chain convolution formula for one output token at sequence index `u` (0-based from the anchor),
// with `history` the nine persistent columns (oldest first) and `records` the per-column records.
float chain_conv_at(const std::vector<float>& history, const std::vector<float>& records,
                    const std::array<float, 4>& weight, int u) {
    float value = 0.0f;
    for (int tap = 0; tap < 4; ++tap) {
        const int k = u - 9 + tap * 3;
        const float n = k < 0 ? history[static_cast<std::size_t>(k + 9)]
                              : records[static_cast<std::size_t>(k)];
        value = std::fmaf(weight[static_cast<std::size_t>(tap)], n, value);
    }
    return value;
}

float source_conv_at(const std::vector<float>& history, const std::vector<float>& records,
                     const std::array<float, 4>& weight, const PleTree16ConvSource taps[4]) {
    float value = 0.0f;
    for (int tap = 0; tap < 4; ++tap) {
        const float n = taps[tap].from_before
                            ? history[static_cast<std::size_t>(taps[tap].index)]
                            : records[static_cast<std::size_t>(taps[tap].index)];
        value = std::fmaf(weight[static_cast<std::size_t>(tap)], n, value);
    }
    return value;
}

void test_single_path_matches_chain() {
    constexpr int columns = 10;
    const std::array<float, 4> weight = {0.25f, -0.5f, 0.75f, 1.0f};
    std::vector<float> history(9);
    for (int j = 0; j < 9; ++j) { history[static_cast<std::size_t>(j)] = 0.5f + 0.25f * j; }
    std::vector<float> records(static_cast<std::size_t>(columns));
    for (int u = 0; u < columns; ++u) {
        records[static_cast<std::size_t>(u)] = 1.0f + 0.125f * u;
    }
    // Chain tree: every node's convolution is the chain formula at its own column.
    const auto chain = chain_parents(columns);
    for (int u = 0; u < columns; ++u) {
        PleTree16ConvSource taps[4];
        check(ple_tree16_conv_taps(chain.data(), columns, u, columns, taps), "chain taps");
        const float tree_value = source_conv_at(history, records, weight, taps);
        const float chain_value = chain_conv_at(history, records, weight, u);
        check(std::memcmp(&tree_value, &chain_value, sizeof(float)) == 0,
              "chain node convolution is bit-identical to the chain formula");
    }
    // Branching tree: each node's convolution equals the chain formula evaluated on the linear
    // sequence [persistent history, records along that node's ancestor path].
    const std::vector<std::int32_t> parents = {-1, 0, 1, 2, 3, 4, 0, 6, 7, 8};
    for (int u = 0; u < columns; ++u) {
        PleTree16ConvSource taps[4];
        check(ple_tree16_conv_taps(parents.data(), columns, u, columns, taps), "branch taps");
        const float tree_value = source_conv_at(history, records, weight, taps);
        std::int32_t chain_cols[16];
        const int count = ple_tree16_chain(parents.data(), columns, u, chain_cols);
        check(count >= 1, "branch chain resolves");
        // records_along_path[k] = records at the column of the depth-k ancestor.
        std::vector<float> path_records(static_cast<std::size_t>(count));
        for (int k = 0; k < count; ++k) {
            path_records[static_cast<std::size_t>(k)] =
                records[static_cast<std::size_t>(chain_cols[k])];
        }
        // Chain formula for the token at depth = count - 1 over the path sequence: N[k] for
        // k < 0 from history, else path_records[k], with taps k = depth - 9 + 3*j.
        float chain_value = 0.0f;
        for (int tap = 0; tap < 4; ++tap) {
            const int k = (count - 1) - 9 + tap * 3;
            const float n = k < 0 ? history[static_cast<std::size_t>(k + 9)]
                                  : path_records[static_cast<std::size_t>(k)];
            chain_value = std::fmaf(weight[static_cast<std::size_t>(tap)], n, chain_value);
        }
        check(std::memcmp(&tree_value, &chain_value, sizeof(float)) == 0,
              "node " + std::to_string(u) +
                  " convolution equals the single-path chain over its ancestors");
    }
}

void test_commit_tail() {
    const std::vector<std::int32_t> ids = {10, 11, 12, 13, 14};
    const int tokens = 5, row = 0;
    const std::vector<std::int32_t> identity = {0, 1, 2, 3, 4};
    check((ple_tree16_commit_tail(ids, tokens, row, identity, 3, {9, 10}) ==
           std::array<std::int32_t, 2>{11, 12}),
          "chain path tail is the last two committed ids");
    check((ple_tree16_commit_tail(ids, tokens, row, identity, 2, {9, 10}) ==
           std::array<std::int32_t, 2>{10, 11}),
          "chain path two-token tail");
    check((ple_tree16_commit_tail(ids, tokens, row, identity, 1, {9, 10}) ==
           std::array<std::int32_t, 2>{10, 10}),
          "one-token commit extends the previous tail");
    check((ple_tree16_commit_tail(ids, tokens, row, identity, 4, {9, 10}) ==
           std::array<std::int32_t, 2>{12, 13}),
          "longer chain prefix tail");
    check((ple_tree16_commit_tail(ids, tokens, row, identity, 0, {9, 10}) ==
           std::array<std::int32_t, 2>{9, 10}),
          "zero accepted tokens leave the tail unchanged");
    const std::vector<std::int32_t> branch = {0, 2, 4};
    check((ple_tree16_commit_tail(ids, tokens, row, branch, 3, {9, 10}) ==
           std::array<std::int32_t, 2>{12, 14}),
          "branch accepted-path tail uses the path columns, not the prefix columns");
    bool threw = false;
    try {
        const std::vector<std::int32_t> bad = {0, 2, 7};
        (void)ple_tree16_commit_tail(ids, tokens, row, bad, 3, {9, 10});
    } catch (const std::invalid_argument&) { threw = true; }
    check(threw, "path column outside the window is refused");
}

void test_invalid_trees_are_refused() {
    const PleHashControls controls = make_controls();
    const std::int32_t eos = 0;
    const std::vector<std::int32_t> ids = {1, 2, 3};
    const std::vector<std::uint32_t> live = {3};
    const std::vector<std::array<std::int32_t, 2>> tails = {{4, 5}};
    const auto expect_throw = [&](std::vector<std::int32_t> parents, const char* label) {
        std::vector<std::uint32_t> out(ids.size() * kPleHeads);
        bool threw = false;
        try {
            ple_tree16_hash_rows(ids, parents, live, tails, eos, controls, out);
        } catch (const std::invalid_argument&) { threw = true; }
        check(threw, label);
    };
    expect_throw({-1, 0, 3}, "a parent at or after its node is refused");
    expect_throw({-1, 0, -1}, "a non-root node with parent -1 is refused");
    expect_throw({0, 0, 1}, "an anchor with a parent is refused");
    // Column 2's parent 0 is valid, but its grandparent lookup must not read past the root.
    {
        bool threw = false;
        std::vector<std::uint32_t> out(ids.size() * kPleHeads);
        try {
            ple_tree16_hash_rows(ids, std::vector<std::int32_t>{-1, 1, 1}, live, tails, eos,
                                 controls, out);
        } catch (const std::invalid_argument&) { threw = true; }
        check(threw, "self-parent is refused");
    }
    // Tail column beyond live_nodes with a parent is ignored, but live counts are validated.
    {
        bool threw = false;
        std::vector<std::uint32_t> out(ids.size() * kPleHeads);
        try {
            ple_tree16_hash_rows(ids, std::vector<std::int32_t>{-1, 0, 1},
                                 std::vector<std::uint32_t>{4}, tails, eos, controls,
                                 out);
        } catch (const std::invalid_argument&) { threw = true; }
        check(threw, "live node count past the window is refused");
    }
    const std::vector<std::int32_t> parents = {-1, 0, 1};
    check(ple_tree16_chain(parents.data(), 3, 2, nullptr) < 0, "null chain output is refused");
    std::int32_t chain[16];
    check(ple_tree16_chain(parents.data(), 3, 2, chain) == 3 &&
              chain[0] == 0 && chain[1] == 1 && chain[2] == 2,
          "valid chain is root-first");
}

} // namespace

int main() {
    test_chain_hash_matches_ple_hash();
    test_branch_ancestor_tails();
    test_live_tail_columns_are_zero();
    test_conv_sources_chain_matches_chain_window();
    test_conv_sources_branch();
    test_single_path_matches_chain();
    test_commit_tail();
    test_invalid_trees_are_refused();
    if (failures != 0) {
        std::fprintf(stderr, "test_tree16_ple: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("test_tree16_ple: all checks passed\n");
    return 0;
}
