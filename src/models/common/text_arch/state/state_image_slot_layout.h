#pragma once

// task-39 P1 step 1: a model-family-neutral, slot-major StateImage descriptor.
//
// The descriptor is pure host planning code. It does not bind kernels or allocate device memory;
// ProgramImpl uses it as the default slot-major StateImage layout. A slot block contains ALL state
// components of ONE logical state slot in a contiguous, aligned byte range. Every model family
// goes through the same descriptor; slot blocks are padded to the supplied VMM granularity rather
// than special-casing a geometry.

#include "core/device.h"
#include "core/layout.h"
#include "core/linear_attention_state.h"
#include "core/vmm_pool.h"
#include "models/common/text_arch/state/state_image.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::models::text_arch {

enum class StateImageSlotKind : std::uint8_t {
    GdnConv = 0,
    GdnRecurrent = 1,
    QsaState = 2,
    ContinuationHidden = 3,
    DFlashLocalK = 4,
    DFlashLocalV = 5,
    Other = 6,
    QsaTailKeys = 7,
    QsaTailFirstRope = 8,
};

// Caller-supplied component for a family-specific state not covered by StateImageSpec (for
// example a QSA tail/linear state owned by a newer family). bytes_per_slot is the bytes for ONE
// slot block; layer indexes the family's layer if the component is layered (0 otherwise).
struct StateImageSlotExtra {
    StateImageSlotKind kind = StateImageSlotKind::Other;
    std::string label;
    std::uint32_t layer = 0;
    DType dtype = DType::BF16;
    std::size_t bytes_per_slot = 0;
    std::size_t alignment = 256;
};

struct StateImageSlotLayoutSpec {
    StateImageSpec state;
    std::uint32_t max_base_slots = 1; // maximum base lane slots the address space reserves (C)
    std::uint32_t loop_passes = 1;    // loop pass multiplier: max_slots = base * passes
    std::size_t slot_alignment = 256;
    // >0: round every slot block to a whole multiple of this VMM allocation granularity. Models
    // whose native component sizes are not aligned are padded, never silently disabled.
    std::size_t vmm_granularity = 0;
    std::vector<StateImageSlotExtra> extras;
};

// Explicit descriptor path for QSA tail state (raw index keys + first RoPE). QSA tail is still
// owned by PagedKVCache in the current runtime; when it is moved under StateImage, callers add these
// components so the descriptor reserves a per-slot block and the extra-slot view can map them.
inline void add_qsa_tail_components(StateImageSlotLayoutSpec& spec, std::uint32_t layers) {
    for (std::uint32_t layer = 0; layer < layers; ++layer) {
        spec.extras.push_back(StateImageSlotExtra{
            .kind = StateImageSlotKind::QsaTailKeys,
            .label = "qsa.tail.keys." + std::to_string(layer),
            .layer = layer,
            .dtype = DType::BF16,
            .bytes_per_slot = 128U * 3U * sizeof(std::uint16_t),
            .alignment = 16,
        });
        spec.extras.push_back(StateImageSlotExtra{
            .kind = StateImageSlotKind::QsaTailFirstRope,
            .label = "qsa.tail.first_rope." + std::to_string(layer),
            .layer = layer,
            .dtype = DType::I32,
            .bytes_per_slot = 3U * sizeof(std::int32_t),
            .alignment = 16,
        });
    }
}

struct StateImageSlotComponent {
    StateImageSlotKind kind = StateImageSlotKind::Other;
    std::uint32_t layer = 0;
    DType dtype = DType::BF16;
    std::size_t bytes = 0;   // bytes in one slot block for this component
    std::size_t alignment = 256;
    std::size_t offset = 0;  // offset from the start of one slot block
    std::string label;
};

struct StateImageSlotLayout {
    std::uint32_t max_base_slots = 0;
    std::uint32_t loop_passes = 0;
    std::uint32_t max_slots = 0; // base slots * loop passes (base lane + extra pass blocks)
    std::size_t slot_bytes = 0;  // aligned block stride, whole blocks reserved per max_slots
    std::size_t payload_bytes = 0; // sum of component bytes before block padding
    std::size_t vmm_granularity = 0;
    std::size_t host_image_bytes = 0;
    LinearAttentionStatePoolSpec linear;
    std::int32_t hidden = 0;
    std::optional<DFlashLocalStateSpec> dflash_local;
    std::vector<StateImageSlotComponent> components;

    [[nodiscard]] std::size_t reserved_bytes() const noexcept {
        return slot_bytes * static_cast<std::size_t>(max_slots);
    }

    [[nodiscard]] const StateImageSlotComponent*
    component(StateImageSlotKind kind, std::uint32_t layer = 0) const noexcept {
        for (const auto& item : components) {
            if (item.kind == kind && item.layer == layer) { return &item; }
        }
        return nullptr;
    }
};

namespace state_image_slot_detail {

inline std::size_t checked_mul(std::size_t a, std::size_t b, const char* what) {
    if (b != 0 && a > std::numeric_limits<std::size_t>::max() / b) {
        throw std::overflow_error(std::string("state image slot layout: ") + what);
    }
    return a * b;
}

inline std::size_t checked_add(std::size_t a, std::size_t b, const char* what) {
    if (b > std::numeric_limits<std::size_t>::max() - a) {
        throw std::overflow_error(std::string("state image slot layout: ") + what);
    }
    return a + b;
}

inline std::size_t align_up(std::size_t value, std::size_t alignment) {
    if (alignment == 0 || (alignment & (alignment - 1)) != 0) {
        throw std::invalid_argument("state image slot alignment must be a power of two");
    }
    const auto remainder = value % alignment;
    if (remainder == 0) { return value; }
    return checked_add(value, alignment - remainder, "aligned size overflow");
}

inline std::uint32_t padded_dflash_capacity(std::uint32_t capacity) {
    if (capacity == 0) {
        throw std::invalid_argument("StateImage DFlash capacity must be positive");
    }
    constexpr std::uint64_t alignment = 128;
    const std::uint64_t padded =
        (static_cast<std::uint64_t>(capacity) + alignment - 1U) & ~(alignment - 1U);
    if (padded > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::overflow_error("StateImage DFlash padded capacity exceeds int32");
    }
    return static_cast<std::uint32_t>(padded);
}

inline std::size_t tensor_bytes(DType dtype, std::initializer_list<std::int32_t> shape) {
    const Tensor view(nullptr, dtype, shape);
    return view.bytes();
}

inline void add_component(std::vector<StateImageSlotComponent>& out, StateImageSlotKind kind,
                          std::uint32_t layer, DType dtype, std::size_t bytes,
                          std::size_t alignment, std::string label) {
    if (bytes == 0) { return; }
    if (alignment == 0 || (alignment & (alignment - 1)) != 0) {
        throw std::invalid_argument("state image component alignment must be a power of two");
    }
    out.push_back(StateImageSlotComponent{.kind = kind,
                                          .layer = layer,
                                          .dtype = dtype,
                                          .bytes = bytes,
                                          .alignment = alignment,
                                          .offset = 0,
                                          .label = std::move(label)});
}

// Existing StateImageHostLayout(plan_host_state_image) byte construction, kept here as a pure
// descriptor field so descriptor-only tests do not need the device planner. Components are added
// in the same order as the host layout: conv, recurrent, hidden, DFlash K, DFlash V.
inline std::size_t plan_host_image_bytes(const StateImageSpec& spec) {
    constexpr std::size_t kAlign = 256;
    std::size_t cursor = 0;
    const auto add_region = [&](std::size_t bytes) {
        cursor = align_up(cursor, kAlign);
        cursor = checked_add(cursor, bytes, "host image overflow");
    };
    if (spec.linear.layers != 0) {
        const std::size_t conv = tensor_bytes(
            spec.linear.conv_dtype, {spec.linear.conv_channels, spec.linear.conv_width});
        const std::size_t recurrent = tensor_bytes(
            DType::FP32, {spec.linear.key_head_dim, spec.linear.value_head_dim,
                          spec.linear.value_heads});
        add_region(checked_mul(conv, spec.linear.layers, "host conv overflow"));
        add_region(checked_mul(recurrent, spec.linear.layers, "host recurrent overflow"));
    }
    if (spec.hidden > 0) {
        add_region(tensor_bytes(DType::BF16, {spec.hidden}));
    }
    if (spec.dflash_local) {
        const auto& d = *spec.dflash_local;
        const std::size_t layer = tensor_bytes(
            DType::BF16, {d.head_dim, static_cast<std::int32_t>(padded_dflash_capacity(d.capacity)),
                          d.kv_heads});
        add_region(checked_mul(layer, d.layers, "host DFlash K overflow"));
        add_region(checked_mul(layer, d.layers, "host DFlash V overflow"));
    }
    return align_up(cursor, kAlign);
}

} // namespace state_image_slot_detail

// Plan one slot-major descriptor. The component list is ordered deterministically
// (kind, layer, label), offsets are aligned per component, and slot_bytes is padded so it is a
// multiple of both slot_alignment and (when set) vmm_granularity. Every model goes through this
// same path; unsupported families add an explicit extra component instead of being refused.
[[nodiscard]] inline StateImageSlotLayout
plan_state_image_slot_layout(const StateImageSlotLayoutSpec& spec) {
    using namespace state_image_slot_detail;
    if (spec.max_base_slots == 0) {
        throw std::invalid_argument("state image max_base_slots must be positive");
    }
    if (spec.loop_passes == 0) {
        throw std::invalid_argument("state image loop_passes must be positive");
    }
    if (spec.slot_alignment == 0 || (spec.slot_alignment & (spec.slot_alignment - 1)) != 0) {
        throw std::invalid_argument("state image slot_alignment must be a power of two");
    }
    if (spec.vmm_granularity != 0 &&
        (spec.vmm_granularity & (spec.vmm_granularity - 1)) != 0) {
        throw std::invalid_argument("state image vmm_granularity must be a power of two");
    }

    const auto& linear = spec.state.linear;
    if (linear.layers != 0) {
        if (linear.conv_channels <= 0 || linear.conv_width <= 0 || linear.value_heads <= 0 ||
            linear.value_head_dim <= 0 || linear.key_head_dim <= 0) {
            throw std::invalid_argument("state image GDN geometry is incomplete");
        }
    }
    if (spec.state.hidden < 0) {
        throw std::invalid_argument("state image hidden width must be non-negative");
    }
    if (spec.state.dflash_local) {
        const auto& d = *spec.state.dflash_local;
        if (d.layers == 0 || d.capacity == 0 || d.kv_heads <= 0 || d.head_dim <= 0) {
            throw std::invalid_argument("state image DFlash local geometry is incomplete");
        }
    }

    std::vector<StateImageSlotComponent> components;
    for (std::uint32_t layer = 0; layer < linear.layers; ++layer) {
        const auto conv = tensor_bytes(
            linear.conv_dtype, {linear.conv_channels, linear.conv_width});
        const auto recurrent = tensor_bytes(
            DType::FP32, {linear.key_head_dim, linear.value_head_dim, linear.value_heads});
        add_component(components, StateImageSlotKind::GdnConv, layer, linear.conv_dtype, conv,
                      256, "gdn.conv." + std::to_string(layer));
        add_component(components, StateImageSlotKind::GdnRecurrent, layer, DType::FP32,
                      recurrent, 256, "gdn.recurrent." + std::to_string(layer));
    }
    if (spec.state.hidden > 0) {
        add_component(components, StateImageSlotKind::ContinuationHidden, 0, DType::BF16,
                      tensor_bytes(DType::BF16, {spec.state.hidden}), 256, "continuation_hidden");
    }
    if (spec.state.dflash_local) {
        const auto& d = *spec.state.dflash_local;
        const auto layer_bytes = tensor_bytes(
            DType::BF16,
            {d.head_dim, static_cast<std::int32_t>(padded_dflash_capacity(d.capacity)),
             d.kv_heads});
        for (std::uint32_t layer = 0; layer < d.layers; ++layer) {
            add_component(components, StateImageSlotKind::DFlashLocalK, layer, DType::BF16,
                          layer_bytes, 256, "dflash.k." + std::to_string(layer));
        add_component(components, StateImageSlotKind::DFlashLocalV, layer, DType::FP16,
                      layer_bytes, 256, "dflash.v." + std::to_string(layer));
        }
    }
    for (const auto& extra : spec.extras) {
        add_component(components, extra.kind, extra.layer, extra.dtype, extra.bytes_per_slot,
                      extra.alignment, extra.label);
    }

    std::sort(components.begin(), components.end(),
              [](const StateImageSlotComponent& left, const StateImageSlotComponent& right) {
                  if (left.kind != right.kind) return left.kind < right.kind;
                  if (left.layer != right.layer) return left.layer < right.layer;
                  return left.label < right.label;
              });

    StateImageSlotLayout out;
    out.max_base_slots = spec.max_base_slots;
    out.loop_passes = spec.loop_passes;
    const auto max_slots64 = checked_mul(spec.max_base_slots, spec.loop_passes,
                                         "max_slots overflow");
    if (max_slots64 > std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("state image max_slots exceeds uint32");
    }
    out.max_slots = static_cast<std::uint32_t>(max_slots64);
    out.vmm_granularity = spec.vmm_granularity;
    out.linear = spec.state.linear;
    out.linear.slot_count = out.max_slots;
    out.hidden = spec.state.hidden;
    out.dflash_local = spec.state.dflash_local;

    std::size_t offset = 0;
    for (auto& component : components) {
        offset = align_up(offset, component.alignment);
        component.offset = offset;
        offset = checked_add(offset, component.bytes, "slot payload overflow");
    }
    out.payload_bytes = offset;
    std::size_t block_alignment = spec.slot_alignment;
    if (spec.vmm_granularity > block_alignment) { block_alignment = spec.vmm_granularity; }
    out.slot_bytes = align_up(offset, block_alignment);
    if (out.slot_bytes == 0) {
        throw std::invalid_argument("state image slot has no components");
    }
    if (spec.vmm_granularity != 0 && out.slot_bytes % spec.vmm_granularity != 0) {
        throw std::logic_error("state image slot block is not VMM aligned");
    }
    (void)out.reserved_bytes(); // overflow check
    out.host_image_bytes = plan_host_image_bytes(spec.state);
    out.components = std::move(components);
    return out;
}

// Descriptor -> runtime tensor/view adapters. Pure host pointer/shape construction; no allocation
// or launch. Slot-indexed consumers must use the explicit stride fields, never Tensor.ne.
[[nodiscard]] inline LinearAttentionStateAllLayersView
make_linear_attention_all_layers_view(const StateImageSlotLayout& layout, void* base,
                                      std::uint32_t active_slots) {
    if (base == nullptr || active_slots == 0 || active_slots > layout.max_slots ||
        layout.slot_bytes == 0) {
        throw std::invalid_argument("StateImage all-layers view has invalid base/active slots");
    }
    LinearAttentionStateAllLayersView view;
    view.spec = layout.linear;
    view.spec.slot_count = layout.max_slots;
    const auto layers = layout.linear.layers;
    if (layers == 0) { return view; }
    const auto* conv0 = layout.component(StateImageSlotKind::GdnConv, 0);
    const auto* recurrent0 = layout.component(StateImageSlotKind::GdnRecurrent, 0);
    if (conv0 == nullptr || recurrent0 == nullptr) {
        throw std::invalid_argument("StateImage all-layers view is missing GDN components");
    }
    const auto conv_layer_stride =
        layers > 1
            ? [&]() -> std::size_t {
                  const auto* conv1 = layout.component(StateImageSlotKind::GdnConv, 1);
                  if (conv1 == nullptr || conv1->offset <= conv0->offset) {
                      throw std::invalid_argument("StateImage conv layer offsets are not increasing");
                  }
                  return conv1->offset - conv0->offset;
              }()
            : conv0->bytes;
    const auto recurrent_layer_stride =
        layers > 1
            ? [&]() -> std::size_t {
                  const auto* recurrent1 =
                      layout.component(StateImageSlotKind::GdnRecurrent, 1);
                  if (recurrent1 == nullptr || recurrent1->offset <= recurrent0->offset) {
                      throw std::invalid_argument(
                          "StateImage recurrent layer offsets are not increasing");
                  }
                  return recurrent1->offset - recurrent0->offset;
              }()
            : recurrent0->bytes;
    for (std::uint32_t layer = 1; layer < layers; ++layer) {
        const auto* conv = layout.component(StateImageSlotKind::GdnConv, layer);
        const auto* recurrent = layout.component(StateImageSlotKind::GdnRecurrent, layer);
        if (conv == nullptr || recurrent == nullptr ||
            conv->offset - conv0->offset != conv_layer_stride * layer ||
            recurrent->offset - recurrent0->offset != recurrent_layer_stride * layer) {
            throw std::invalid_argument("StateImage GDN layers do not have a constant pitch");
        }
    }
    auto* bytes = static_cast<std::byte*>(base);
    view.conv_layer0 = Tensor(bytes + conv0->offset, DType::BF16,
                              {layout.linear.conv_channels, layout.linear.conv_width,
                               static_cast<std::int32_t>(layout.max_slots)});
    view.recurrent_layer0 = Tensor(bytes + recurrent0->offset, DType::FP32,
                                   {layout.linear.key_head_dim, layout.linear.value_head_dim,
                                    layout.linear.value_heads,
                                    static_cast<std::int32_t>(layout.max_slots)});
    view.conv_layer_stride_bytes      = static_cast<std::int64_t>(conv_layer_stride);
    view.recurrent_layer_stride_bytes = static_cast<std::int64_t>(recurrent_layer_stride);
    view.conv_slot_stride_bytes       = static_cast<std::int64_t>(layout.slot_bytes);
    view.recurrent_slot_stride_bytes  = static_cast<std::int64_t>(layout.slot_bytes);
    return view;
}

struct StateImageHiddenSlotView {
    Tensor tensor;
    std::int64_t slot_stride_bytes = 0;
};

[[nodiscard]] inline StateImageHiddenSlotView
make_continuation_hidden_slot_view(const StateImageSlotLayout& layout, void* base,
                                   std::uint32_t active_slots) {
    if (base == nullptr || active_slots == 0 || active_slots > layout.max_slots ||
        layout.slot_bytes == 0) {
        throw std::invalid_argument("StateImage hidden view has invalid base/active slots");
    }
    const auto* hidden = layout.component(StateImageSlotKind::ContinuationHidden, 0);
    if (hidden == nullptr || layout.hidden <= 0) {
        throw std::invalid_argument("StateImage hidden view is missing the continuation component");
    }
    return {.tensor = Tensor(static_cast<std::byte*>(base) + hidden->offset, DType::BF16,
                             {layout.hidden, static_cast<std::int32_t>(layout.max_slots)}),
            .slot_stride_bytes = static_cast<std::int64_t>(layout.slot_bytes)};
}

// Descriptor view for DFlash local cyclic KV. K is BF16 and V is FP16 (same per-slot bytes but a
// distinct dtype); layers use a constant pitch within a slot and slots use the explicit block stride.
struct StateImageDflashLocalSlotView {
    Tensor k_layer0;
    Tensor v_layer0;
    std::size_t k_layer_bytes          = 0;
    std::size_t v_layer_bytes          = 0;
    std::ptrdiff_t k_layer_pitch_bytes = 0;
    std::ptrdiff_t v_layer_pitch_bytes = 0;
    std::int64_t k_slot_stride_bytes   = 0;
    std::int64_t v_slot_stride_bytes   = 0;
    std::uint32_t layers               = 0;
    std::uint32_t capacity             = 0;
    std::uint32_t padded_capacity      = 0;
    std::int32_t kv_heads              = 0;
    std::int32_t head_dim              = 0;
};

[[nodiscard]] inline StateImageDflashLocalSlotView
make_dflash_local_slot_view(const StateImageSlotLayout& layout, void* base,
                            std::uint32_t active_slots) {
    if (base == nullptr || active_slots == 0 || active_slots > layout.max_slots ||
        layout.slot_bytes == 0 || !layout.dflash_local) {
        throw std::invalid_argument("StateImage DFlash local view is invalid or absent");
    }
    const auto& dflash = *layout.dflash_local;
    const auto* k0 = layout.component(StateImageSlotKind::DFlashLocalK, 0);
    const auto* v0 = layout.component(StateImageSlotKind::DFlashLocalV, 0);
    if (k0 == nullptr || v0 == nullptr || dflash.layers == 0) {
        throw std::invalid_argument("StateImage DFlash local view is missing K/V components");
    }
    const auto k_pitch = dflash.layers > 1
                             ? layout.component(StateImageSlotKind::DFlashLocalK, 1)->offset -
                                   k0->offset
                             : k0->bytes;
    const auto v_pitch = dflash.layers > 1
                             ? layout.component(StateImageSlotKind::DFlashLocalV, 1)->offset -
                                   v0->offset
                             : v0->bytes;
    for (std::uint32_t layer = 1; layer < dflash.layers; ++layer) {
        const auto* k = layout.component(StateImageSlotKind::DFlashLocalK, layer);
        const auto* v = layout.component(StateImageSlotKind::DFlashLocalV, layer);
        if (k == nullptr || v == nullptr || k->offset - k0->offset != k_pitch * layer ||
            v->offset - v0->offset != v_pitch * layer) {
            throw std::invalid_argument("StateImage DFlash layers do not have a constant pitch");
        }
    }
    const std::uint32_t padded =
        static_cast<std::uint32_t>((static_cast<std::uint64_t>(dflash.capacity) + 127U) / 128U *
                                   128U);
    auto* bytes = static_cast<std::byte*>(base);
    StateImageDflashLocalSlotView view;
    view.k_layer0 = Tensor(bytes + k0->offset, DType::BF16,
                           {dflash.head_dim, static_cast<std::int32_t>(padded), dflash.kv_heads,
                            static_cast<std::int32_t>(layout.max_slots)});
    view.v_layer0 = Tensor(bytes + v0->offset, DType::FP16,
                           {dflash.head_dim, static_cast<std::int32_t>(padded), dflash.kv_heads,
                            static_cast<std::int32_t>(layout.max_slots)});
    view.k_layer_bytes = k0->bytes;
    view.v_layer_bytes = v0->bytes;
    view.k_layer_pitch_bytes = static_cast<std::ptrdiff_t>(k_pitch);
    view.v_layer_pitch_bytes = static_cast<std::ptrdiff_t>(v_pitch);
    view.k_slot_stride_bytes = static_cast<std::int64_t>(layout.slot_bytes);
    view.v_slot_stride_bytes = static_cast<std::int64_t>(layout.slot_bytes);
    view.layers = dflash.layers;
    view.capacity = dflash.capacity;
    view.padded_capacity = padded;
    view.kv_heads = dflash.kv_heads;
    view.head_dim = dflash.head_dim;
    return view;
}

// Generic view for caller-added components (QSA tail keys/first-RoPE, future family state). The
// descriptor supplies the per-component offset and the same-kind layer pitch; callers still own the
// actual QSA tail tensors until the PagedKVCache tail is moved under the StateImage descriptor.
struct StateImageExtraSlotView {
    const StateImageSlotComponent* component = nullptr;
    std::byte* layer0                        = nullptr;
    std::int64_t layer_stride_bytes          = 0;
    std::int64_t slot_stride_bytes           = 0;
    std::uint32_t layers                     = 1;
    std::uint32_t active_slots               = 0;

    [[nodiscard]] void* component_at(std::uint32_t slot, std::uint32_t layer = 0) const {
        if (component == nullptr || layer0 == nullptr || slot >= active_slots || layer >= layers) {
            throw std::out_of_range("StateImage extra slot view index is out of range");
        }
        return layer0 + static_cast<std::size_t>(layer) *
                            static_cast<std::size_t>(layer_stride_bytes) +
               static_cast<std::size_t>(slot) * static_cast<std::size_t>(slot_stride_bytes);
    }
};

[[nodiscard]] inline StateImageExtraSlotView
make_state_image_extra_slot_view(const StateImageSlotLayout& layout, void* base,
                                 StateImageSlotKind kind, std::uint32_t layers,
                                 std::uint32_t active_slots) {
    if (base == nullptr || layers == 0 || active_slots == 0 || active_slots > layout.max_slots ||
        layout.slot_bytes == 0) {
        throw std::invalid_argument("StateImage extra slot view is invalid");
    }
    const auto* first = layout.component(kind, 0);
    if (first == nullptr) {
        throw std::invalid_argument("StateImage extra slot view component is absent");
    }
    const auto pitch = layers > 1
                           ? layout.component(kind, 1) != nullptr
                                 ? layout.component(kind, 1)->offset - first->offset
                                 : 0
                           : first->bytes;
    if (pitch == 0) {
        throw std::invalid_argument("StateImage extra slot view has no constant layer pitch");
    }
    for (std::uint32_t layer = 1; layer < layers; ++layer) {
        const auto* current = layout.component(kind, layer);
        if (current == nullptr || current->offset - first->offset != pitch * layer) {
            throw std::invalid_argument("StateImage extra slot view layers are not constant pitch");
        }
    }
    return {.component = first,
            .layer0 = static_cast<std::byte*>(base) + first->offset,
            .layer_stride_bytes = static_cast<std::int64_t>(pitch),
            .slot_stride_bytes = static_cast<std::int64_t>(layout.slot_bytes),
            .layers = layers,
            .active_slots = active_slots};
}

// Pure host-side VMM geometry for the slot-major arena. Kept separate from the CUDA owner below so
// tests can verify reservation/mapping arithmetic without a device. slot_bytes is the VmmPool
// segment; the arena reserves max_slots segments and only maps a contiguous prefix of active slots.
struct StateImageVmmBlockPlan {
    StateImageSlotLayout layout;
    std::uint32_t initial_slots = 1;

    [[nodiscard]] std::size_t segment_bytes() const noexcept { return layout.slot_bytes; }
    [[nodiscard]] std::size_t capacity_bytes() const noexcept { return layout.reserved_bytes(); }
    [[nodiscard]] std::size_t mapped_bytes() const noexcept {
        return layout.slot_bytes * static_cast<std::size_t>(initial_slots);
    }
    [[nodiscard]] std::size_t slot_offset(std::uint32_t slot) const noexcept {
        return layout.slot_bytes * static_cast<std::size_t>(slot);
    }
    [[nodiscard]] bool valid() const noexcept {
        return layout.max_slots >= 1 && layout.slot_bytes != 0 && initial_slots >= 1 &&
               initial_slots <= layout.max_slots &&
               (layout.vmm_granularity == 0 ||
                layout.slot_bytes % layout.vmm_granularity == 0);
    }
};

inline StateImageVmmBlockPlan plan_state_image_vmm_blocks(StateImageSlotLayout layout,
                                                          std::uint32_t initial_slots) {
    if (layout.max_slots == 0 || layout.slot_bytes == 0) {
        throw std::invalid_argument("state image VMM layout is empty");
    }
    if (initial_slots == 0 || initial_slots > layout.max_slots) {
        throw std::invalid_argument("state image initial slots are outside the reserved max");
    }
    return {.layout = std::move(layout), .initial_slots = initial_slots};
}

// A non-owning, per-slot view over a slot-major backing. This is the runtime-facing shape of the
// descriptor: every component pointer is `base + slot * slot_bytes + component.offset`, so a kernel
// or API can receive the explicit `slot_stride_bytes()` instead of deriving it from Tensor.ne.
// It is usable unchanged with a host fake buffer in tests (no CUDA calls).
class StateImageSlotBlockView {
public:
    StateImageSlotBlockView() noexcept = default;
    StateImageSlotBlockView(const StateImageSlotLayout* layout, void* base,
                            std::uint32_t active_slots) noexcept
        : layout_(layout), base_(static_cast<std::byte*>(base)), active_slots_(active_slots) {}

    [[nodiscard]] const StateImageSlotLayout* layout() const noexcept { return layout_; }
    [[nodiscard]] void* data() const noexcept { return base_; }
    [[nodiscard]] std::uint32_t active_slots() const noexcept { return active_slots_; }
    [[nodiscard]] std::size_t slot_stride_bytes() const noexcept {
        return layout_ != nullptr ? layout_->slot_bytes : 0;
    }

    [[nodiscard]] void* slot_base(std::uint32_t slot) const {
        if (layout_ == nullptr || base_ == nullptr || slot >= active_slots_) {
            throw std::out_of_range("StateImage slot block view slot is out of range");
        }
        return base_ + static_cast<std::size_t>(slot) * layout_->slot_bytes;
    }

    [[nodiscard]] void* component(std::uint32_t slot, StateImageSlotKind kind,
                                  std::uint32_t layer = 0) const {
        if (layout_ == nullptr) {
            throw std::logic_error("StateImage slot block view has no descriptor");
        }
        const auto* item = layout_->component(kind, layer);
        if (item == nullptr) {
            throw std::out_of_range("StateImage slot block view component is absent");
        }
        return static_cast<std::byte*>(slot_base(slot)) + item->offset;
    }

    [[nodiscard]] std::size_t component_offset_bytes(StateImageSlotKind kind,
                                                     std::uint32_t layer = 0) const {
        if (layout_ == nullptr) { return 0; }
        const auto* item = layout_->component(kind, layer);
        return item != nullptr ? item->offset : 0;
    }

    [[nodiscard]] bool has_component(StateImageSlotKind kind, std::uint32_t layer = 0) const {
        return layout_ != nullptr && layout_->component(kind, layer) != nullptr;
    }

private:
    const StateImageSlotLayout* layout_ = nullptr;
    std::byte* base_ = nullptr;
    std::uint32_t active_slots_ = 0;
};

// Host/device-agnostic descriptor-backed slot pool. It does not own the backing or perform VMM
// mapping; it is the step-2 binding surface that turns a StateImageSlotLayout into per-slot,
// per-component pointers. StateImageVmmBlockArena is one possible backing owner; a host test can
// pass a std::vector<std::byte> through DeviceSpan to validate the exact same pointer rules.
class StateImageSlotPool {
public:
    StateImageSlotPool(DeviceSpan backing, StateImageSlotLayout layout, std::uint32_t active_slots)
        : layout_(std::move(layout)), backing_(backing), active_slots_(active_slots) {
        if (active_slots_ == 0 || active_slots_ > layout_.max_slots || layout_.slot_bytes == 0 ||
            backing_.data == nullptr ||
            backing_.bytes < layout_.slot_bytes * static_cast<std::size_t>(active_slots_)) {
            throw std::invalid_argument("StateImage slot pool backing/active slot geometry is invalid");
        }
    }

    StateImageSlotPool(const StateImageSlotPool&)            = delete;
    StateImageSlotPool& operator=(const StateImageSlotPool&) = delete;

    [[nodiscard]] const StateImageSlotLayout& layout() const noexcept { return layout_; }
    [[nodiscard]] std::uint32_t active_slots() const noexcept { return active_slots_; }
    [[nodiscard]] std::uint32_t max_slots() const noexcept { return layout_.max_slots; }
    [[nodiscard]] std::size_t slot_stride_bytes() const noexcept { return layout_.slot_bytes; }
    [[nodiscard]] DeviceSpan backing() const noexcept { return backing_; }
    [[nodiscard]] StateImageSlotBlockView block_view() const noexcept {
        return StateImageSlotBlockView(&layout_, backing_.data, active_slots_);
    }
    [[nodiscard]] void* component(std::uint32_t slot, StateImageSlotKind kind,
                                  std::uint32_t layer = 0) const {
        return block_view().component(slot, kind, layer);
    }

    // Logical active-slot ceiling for the binding phase. The physical VMM owner must have mapped
    // the new tail blocks before this is raised; lowering it is allowed only while those tail slots
    // are free in StateImageStore (enforced by the idle executor, not by this view).
    void set_active_slots(std::uint32_t active_slots) {
        if (active_slots == 0 || active_slots > layout_.max_slots) {
            throw std::out_of_range("StateImage slot pool active count is outside max_slots");
        }
        if (backing_.bytes < layout_.slot_bytes * static_cast<std::size_t>(active_slots)) {
            throw std::invalid_argument("StateImage slot pool backing is smaller than active slots");
        }
        active_slots_ = active_slots;
    }

private:
    StateImageSlotLayout layout_;
    DeviceSpan backing_{};
    std::uint32_t active_slots_ = 0;
};

// Thin device owner for the generated slot-major layout. Slot blocks are contiguous, so VmmPool's
// existing top-down acquire/release maps exactly the tail slots: grow maps new blocks after the
// active prefix, shrink returns only tail blocks. Callers must quiesce state transfers and zero a
// newly mapped slot before publishing it. Host planning/validation is in the functions above and
// requires no device; Program's default StateImage path owns its Device backing through this class.
class StateImageVmmBlockArena {
public:
    StateImageVmmBlockArena(Device device, StateImageVmmBlockPlan plan)
        : plan_(std::move(plan)),
          pool_(device, plan_.layout.reserved_bytes(), plan_.layout.slot_bytes,
                plan_.initial_slots * plan_.layout.slot_bytes),
          active_slots_(plan_.initial_slots) {
        if (!plan_.valid()) {
            throw std::invalid_argument("state image VMM block plan is invalid");
        }
    }

    StateImageVmmBlockArena(const StateImageVmmBlockArena&)            = delete;
    StateImageVmmBlockArena& operator=(const StateImageVmmBlockArena&) = delete;

    [[nodiscard]] const StateImageSlotLayout& layout() const noexcept { return plan_.layout; }
    [[nodiscard]] std::uint32_t active_slots() const noexcept { return active_slots_; }
    [[nodiscard]] std::uint32_t max_slots() const noexcept { return plan_.layout.max_slots; }
    [[nodiscard]] void* data() const noexcept { return pool_.data(); }
    [[nodiscard]] bool slot_mapped(std::uint32_t slot) const noexcept {
        return slot < active_slots_;
    }
    [[nodiscard]] void* slot_pointer(std::uint32_t slot) const noexcept {
        return static_cast<std::byte*>(pool_.data()) +
               static_cast<std::size_t>(slot) * plan_.layout.slot_bytes;
    }

    [[nodiscard]] StateImageSlotBlockView block_view() const noexcept {
        return StateImageSlotBlockView(&plan_.layout, pool_.data(), active_slots_);
    }

    // Map tail slot blocks up to target, returning the bytes newly mapped (0 if unchanged/failed
    // at the reserved ceiling). No live slot is moved; the address prefix is stable.
    [[nodiscard]] std::size_t grow_to(std::uint32_t target) {
        if (target <= active_slots_) { return 0; }
        if (target > plan_.layout.max_slots) { return 0; }
        const std::size_t want =
            static_cast<std::size_t>(target - active_slots_) * plan_.layout.slot_bytes;
        const std::size_t added = pool_.acquire(want);
        active_slots_ += static_cast<std::uint32_t>(added / plan_.layout.slot_bytes);
        return added;
    }

    // Unmap tail slot blocks down to target. The caller (idle executor/StateImageStore) must have
    // proven every tail slot is free, not pinned and has no pending transfer.
    [[nodiscard]] std::size_t shrink_to(std::uint32_t target) {
        if (target >= active_slots_ || target == 0) { return 0; }
        const std::size_t want =
            static_cast<std::size_t>(active_slots_ - target) * plan_.layout.slot_bytes;
        const std::size_t keep =
            static_cast<std::size_t>(target) * plan_.layout.slot_bytes;
        const std::size_t released = pool_.release(want, keep);
        active_slots_ -= static_cast<std::uint32_t>(released / plan_.layout.slot_bytes);
        return released;
    }

private:
    StateImageVmmBlockPlan plan_;
    VmmPool pool_;
    std::uint32_t active_slots_ = 0;
};

} // namespace ninfer::models::text_arch
