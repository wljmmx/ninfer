#pragma once

#include "core/layout.h"
#include "core/tensor.h"

#include <cstddef>
#include <cstdint>

namespace ninfer {

struct GdnReplayRecordSpec {
    std::int32_t layers          = 0;
    std::int32_t record_capacity = 0;
    std::int32_t width           = 0;
    std::int32_t conv_channels   = 0;
    std::int32_t qk_heads        = 0;
    std::int32_t value_heads     = 0;
    std::int32_t key_dim         = 0;
    std::int32_t value_dim       = 0;
    // Extra-pass records are compact over the selected layers. Bit l selects base layer l;
    // extra_capacity is the row capacity reserved for each selected layer beyond pass zero.
    std::uint64_t extra_layer_mask = 0;
    std::int32_t extra_capacity    = 0;
};

inline constexpr std::int32_t kMaximumGdnReplayPasses = 8;

void validate_gdn_replay_record_spec(const GdnReplayRecordSpec& spec);
[[nodiscard]] std::int32_t gdn_replay_outer_columns(const GdnReplayRecordSpec& spec);
[[nodiscard]] std::int32_t gdn_replay_compact_layer_index(std::uint64_t mask,
                                                          std::int32_t layer);

struct GdnReplayRecordLayout {
    GdnReplayRecordSpec spec;
    TensorRegion conv;
    TensorRegion key;
    TensorRegion value;
    TensorRegion gate;

    [[nodiscard]] std::size_t payload_bytes() const noexcept;
};

[[nodiscard]] GdnReplayRecordLayout plan_gdn_replay_records(LayoutBuilder& builder,
                                                            const GdnReplayRecordSpec& spec);

struct GdnReplayRecordLayer {
    Tensor conv;  // BF16 [conv_channels, width, rows]
    Tensor key;   // BF16 [key_dim, qk_heads, width, rows]
    Tensor value; // BF16 [value_dim, value_heads, width, rows]
    Tensor gate;  // FP32 [2, value_heads, width, rows], ordered {g, beta}
};

/**
 * Bound non-owning all-layer ReplaySSM transition records.
 *
 * Pass-zero layer and physical record row share the outer index
 * `layer * record_capacity + row`. Extra passes are packed by selected layer:
 * `base_outer + compact_index * extra_capacity + (pass - 1) * record_capacity + row`.
 * The object owns no allocation and stores no active-row or valid-prefix metadata.
 */
struct GdnReplayRecords {
    Tensor conv;
    Tensor key;
    Tensor value;
    Tensor gate;
    GdnReplayRecordSpec spec;

    GdnReplayRecords() = default;
    GdnReplayRecords(DeviceSpan backing, const GdnReplayRecordLayout& layout);

    [[nodiscard]] GdnReplayRecordLayer layer(std::int32_t layer, std::int32_t rows) const;
    [[nodiscard]] GdnReplayRecordLayer layer_for_pass(std::int32_t layer, std::int32_t pass,
                                                       std::int32_t rows) const;
};

} // namespace ninfer
