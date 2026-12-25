#include "models/common/text_arch/state/state_image.h"
#include "models/common/text_arch/state/state_image_slot_layout.h"

#include "core/device.h"
#include "core/transfer.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::models::text_arch {
namespace {

constexpr std::size_t kStateImageAlignment = 256;

std::size_t checked_mul(std::size_t left, std::size_t right, const char* label) {
    if (right != 0 && left > std::numeric_limits<std::size_t>::max() / right) {
        throw std::overflow_error(label);
    }
    return left * right;
}

std::size_t checked_add(std::size_t left, std::size_t right, const char* label) {
    if (right > std::numeric_limits<std::size_t>::max() - left) {
        throw std::overflow_error(label);
    }
    return left + right;
}

std::uint32_t padded_dflash_capacity(std::uint32_t capacity) {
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

bool same_linear_spec(const LinearAttentionStatePoolSpec& left,
                      const LinearAttentionStatePoolSpec& right) noexcept {
    return left.layers == right.layers && left.conv_channels == right.conv_channels &&
           left.conv_width == right.conv_width && left.value_heads == right.value_heads &&
           left.value_head_dim == right.value_head_dim && left.key_head_dim == right.key_head_dim &&
           left.slot_count == right.slot_count && left.conv_dtype == right.conv_dtype;
}

bool same_dflash_spec(const std::optional<DFlashLocalStateSpec>& left,
                      const std::optional<DFlashLocalStateSpec>& right) noexcept {
    if (left.has_value() != right.has_value()) { return false; }
    if (!left) { return true; }
    return left->layers == right->layers && left->capacity == right->capacity &&
           left->kv_heads == right->kv_heads && left->head_dim == right->head_dim;
}

bool same_region(const LayoutRegion& left, const LayoutRegion& right) noexcept {
    return left.offset == right.offset && left.bytes == right.bytes &&
           left.alignment == right.alignment;
}

bool same_optional_region(const std::optional<LayoutRegion>& left,
                          const std::optional<LayoutRegion>& right) noexcept {
    return left.has_value() == right.has_value() && (!left || same_region(*left, *right));
}

bool same_host_layout(const StateImageHostLayout& left,
                      const StateImageHostLayout& right) noexcept {
    return same_linear_spec(left.spec.linear, right.spec.linear) &&
           left.spec.hidden == right.spec.hidden &&
           same_dflash_spec(left.spec.dflash_local, right.spec.dflash_local) &&
           same_region(left.linear_conv, right.linear_conv) &&
           left.linear_conv_layer_bytes == right.linear_conv_layer_bytes &&
           same_region(left.linear_recurrent, right.linear_recurrent) &&
           left.linear_recurrent_layer_bytes == right.linear_recurrent_layer_bytes &&
           same_region(left.continuation_hidden, right.continuation_hidden) &&
           same_optional_region(left.dflash_local_k, right.dflash_local_k) &&
           same_optional_region(left.dflash_local_v, right.dflash_local_v) &&
           left.dflash_local_layer_bytes == right.dflash_local_layer_bytes &&
           left.image_bytes == right.image_bytes;
}

StateImageHostLayout plan_host_state_image(const StateImageSpec& spec) {
    if (spec.linear.layers == 0 || spec.linear.conv_channels <= 0 || spec.linear.conv_width <= 0 ||
        spec.linear.value_heads <= 0 || spec.linear.value_head_dim <= 0 ||
        spec.linear.key_head_dim <= 0 || spec.linear.slot_count <= 0 ||
        (spec.linear.conv_dtype != DType::BF16 && spec.linear.conv_dtype != DType::FP32) ||
        spec.hidden <= 0) {
        throw std::invalid_argument("StateImage host geometry is invalid");
    }
    if (spec.dflash_local && (spec.dflash_local->layers == 0 || spec.dflash_local->kv_heads <= 0 ||
                              spec.dflash_local->head_dim <= 0)) {
        throw std::invalid_argument("StateImage host DFlash geometry is invalid");
    }

    LayoutBuilder builder;
    StateImageHostLayout host;
    host.spec = spec;
    const Tensor conv_slot(nullptr, spec.linear.conv_dtype,
                           {spec.linear.conv_channels, spec.linear.conv_width});
    const Tensor recurrent_slot(
        nullptr, DType::FP32,
        {spec.linear.key_head_dim, spec.linear.value_head_dim, spec.linear.value_heads});
    const Tensor hidden_slot(nullptr, DType::BF16, {spec.hidden});
    host.linear_conv_layer_bytes = conv_slot.bytes();
    host.linear_conv = builder.add(checked_mul(host.linear_conv_layer_bytes, spec.linear.layers,
                                               "StateImage host convolution bytes overflow"),
                                   kStateImageAlignment, "StateImage host convolution");
    host.linear_recurrent_layer_bytes = recurrent_slot.bytes();
    host.linear_recurrent =
        builder.add(checked_mul(host.linear_recurrent_layer_bytes, spec.linear.layers,
                                "StateImage host recurrent bytes overflow"),
                    kStateImageAlignment, "StateImage host recurrent");
    host.continuation_hidden = builder.add(hidden_slot.bytes(), kStateImageAlignment,
                                           "StateImage host continuation hidden");
    if (spec.dflash_local) {
        const Tensor local_slot(
            nullptr, DType::BF16,
            {spec.dflash_local->head_dim,
             static_cast<std::int32_t>(padded_dflash_capacity(spec.dflash_local->capacity)),
             spec.dflash_local->kv_heads});
        host.dflash_local_layer_bytes = local_slot.bytes();
        const std::size_t component_bytes =
            checked_mul(host.dflash_local_layer_bytes, spec.dflash_local->layers,
                        "StateImage host DFlash local bytes overflow");
        host.dflash_local_k =
            builder.add(component_bytes, kStateImageAlignment, "StateImage host DFlash local K");
        host.dflash_local_v =
            builder.add(component_bytes, kStateImageAlignment, "StateImage host DFlash local V");
    }
    host.image_bytes = builder.finish(kStateImageAlignment, "StateImage host image");
    return host;
}

std::byte* byte_offset(std::byte* base, std::size_t offset) noexcept { return base + offset; }

const std::byte* byte_offset(const std::byte* base, std::size_t offset) noexcept {
    return base + offset;
}

void validate_slot(std::int32_t slot, std::int32_t slot_count, const char* label) {
    if (slot < 0 || slot >= slot_count) { throw std::out_of_range(label); }
}

Tensor dflash_local_layer_slot(const CyclicKVCache& cache, std::int32_t slot,
                               std::uint32_t layer, bool key) {
    const auto view = cache.slot_view(slot);
    const Tensor& base = key ? view.k_layer0 : view.v_layer0;
    const auto pitch = key ? view.k_layer_pitch_bytes : view.v_layer_pitch_bytes;
    return Tensor(static_cast<std::byte*>(base.data) +
                      static_cast<std::int64_t>(layer) * pitch,
                  base.dtype, {base.ne[0], base.ne[1], base.ne[2]});
}

LinearAttentionStateSlotBinding make_slot_binding(const StateImageSlotLayout& layout,
                                                  std::uint32_t active_slots) {
    if (layout.linear.layers == 0 || layout.slot_bytes == 0 || layout.max_slots == 0) {
        throw std::invalid_argument("StateImage slot-major layout is empty");
    }
    const auto* conv0 = layout.component(StateImageSlotKind::GdnConv, 0);
    const auto* recurrent0 = layout.component(StateImageSlotKind::GdnRecurrent, 0);
    if (conv0 == nullptr || recurrent0 == nullptr) {
        throw std::invalid_argument("StateImage slot-major layout is missing GDN components");
    }
    const auto conv_pitch =
        layout.linear.layers > 1
            ? layout.component(StateImageSlotKind::GdnConv, 1)->offset - conv0->offset
            : conv0->bytes;
    const auto recurrent_pitch =
        layout.linear.layers > 1
            ? layout.component(StateImageSlotKind::GdnRecurrent, 1)->offset - recurrent0->offset
            : recurrent0->bytes;
    for (std::uint32_t layer = 1; layer < layout.linear.layers; ++layer) {
        const auto* conv = layout.component(StateImageSlotKind::GdnConv, layer);
        const auto* recurrent = layout.component(StateImageSlotKind::GdnRecurrent, layer);
        if (conv == nullptr || recurrent == nullptr ||
            conv->offset - conv0->offset != conv_pitch * layer ||
            recurrent->offset - recurrent0->offset != recurrent_pitch * layer) {
            throw std::invalid_argument("StateImage slot-major GDN layer pitch is not constant");
        }
    }
    return {.spec = layout.linear,
            .max_slots = layout.max_slots,
            .conv_base_offset_bytes = static_cast<std::int64_t>(conv0->offset),
            .recurrent_base_offset_bytes = static_cast<std::int64_t>(recurrent0->offset),
            .conv_layer_stride_bytes = static_cast<std::int64_t>(conv_pitch),
            .recurrent_layer_stride_bytes = static_cast<std::int64_t>(recurrent_pitch),
            .conv_slot_stride_bytes = static_cast<std::int64_t>(layout.slot_bytes),
            .recurrent_slot_stride_bytes = static_cast<std::int64_t>(layout.slot_bytes),
            .active_base_slots =
                static_cast<std::int32_t>(active_slots / (layout.loop_passes ? layout.loop_passes : 1))};
}

Tensor make_slot_hidden(const StateImageSlotLayout& layout, DeviceSpan backing) {
    const auto* hidden = layout.component(StateImageSlotKind::ContinuationHidden, 0);
    if (hidden == nullptr || layout.hidden <= 0 ||
        hidden->offset + static_cast<std::size_t>(layout.hidden) * sizeof(std::uint16_t) >
            layout.slot_bytes ||
        backing.data == nullptr || backing.bytes < layout.slot_bytes) {
        throw std::invalid_argument("StateImage slot-major hidden component is invalid");
    }
    return Tensor(static_cast<std::byte*>(backing.data) + hidden->offset, DType::BF16,
                  {layout.hidden, static_cast<std::int32_t>(layout.max_slots)});
}

CyclicKVCacheSlotBinding make_dflash_slot_binding(const StateImageSlotLayout& layout) {
    if (!layout.dflash_local) {
        throw std::invalid_argument("StateImage slot-major DFlash spec is absent");
    }
    const auto& spec = *layout.dflash_local;
    const auto* k0 = layout.component(StateImageSlotKind::DFlashLocalK, 0);
    const auto* v0 = layout.component(StateImageSlotKind::DFlashLocalV, 0);
    if (k0 == nullptr || v0 == nullptr || spec.layers == 0) {
        throw std::invalid_argument("StateImage slot-major DFlash components are missing");
    }
    const auto k_pitch = spec.layers > 1
                             ? layout.component(StateImageSlotKind::DFlashLocalK, 1)->offset -
                                   k0->offset
                             : k0->bytes;
    const auto v_pitch = spec.layers > 1
                             ? layout.component(StateImageSlotKind::DFlashLocalV, 1)->offset -
                                   v0->offset
                             : v0->bytes;
    for (std::uint32_t layer = 1; layer < spec.layers; ++layer) {
        const auto* k = layout.component(StateImageSlotKind::DFlashLocalK, layer);
        const auto* v = layout.component(StateImageSlotKind::DFlashLocalV, layer);
        if (k == nullptr || v == nullptr || k->offset - k0->offset != k_pitch * layer ||
            v->offset - v0->offset != v_pitch * layer) {
            throw std::invalid_argument("StateImage slot-major DFlash layer pitch is not constant");
        }
    }
    const auto padded = static_cast<std::uint32_t>(
        (static_cast<std::uint64_t>(spec.capacity) + 127U) / 128U * 128U);
    return {.layers = spec.layers,
            .capacity = spec.capacity,
            .padded_capacity = padded,
            .num_kv_heads = spec.kv_heads,
            .head_dim = spec.head_dim,
            .max_slots = layout.max_slots,
            .k_base_offset_bytes = static_cast<std::int64_t>(k0->offset),
            .v_base_offset_bytes = static_cast<std::int64_t>(v0->offset),
            .k_layer_stride_bytes = static_cast<std::int64_t>(k_pitch),
            .v_layer_stride_bytes = static_cast<std::int64_t>(v_pitch),
            .k_slot_stride_bytes = static_cast<std::int64_t>(layout.slot_bytes),
            .v_slot_stride_bytes = static_cast<std::int64_t>(layout.slot_bytes)};
}

} // namespace

StateImageHostLayout plan_state_image_host_layout(const StateImageSpec& spec) {
    return plan_host_state_image(spec);
}

StateImageDeviceLayout plan_state_image_device_pool(LayoutBuilder& builder,
                                                    const StateImageSpec& spec) {
    if (spec.hidden <= 0) {
        throw std::invalid_argument("StateImage hidden width must be positive");
    }

    StateImageDeviceLayout out;
    out.linear = plan_linear_attention_state_pool(builder, spec.linear);
    out.continuation_hidden =
        builder.add_tensor(DType::BF16, {spec.hidden, spec.linear.slot_count}, kStateImageAlignment,
                           "StateImage continuation hidden");
    if (spec.dflash_local) {
        const DFlashLocalStateSpec& dflash = *spec.dflash_local;
        out.dflash_local =
            plan_cyclic_kv_cache(builder, dflash.layers, dflash.capacity, dflash.kv_heads,
                                 dflash.head_dim, spec.linear.slot_count);
    }

    out.host = plan_state_image_host_layout(spec);
    return out;
}

TransferWork state_image_transfer_work(const StateImageHostLayout& layout) {
    std::size_t payload = checked_add(layout.linear_conv.bytes, layout.linear_recurrent.bytes,
                                      "StateImage transfer payload overflow");
    payload             = checked_add(payload, layout.continuation_hidden.bytes,
                                      "StateImage transfer payload overflow");
    if (layout.dflash_local_k) {
        if (!layout.spec.dflash_local || !layout.dflash_local_v) {
            throw std::invalid_argument("StateImage DFlash transfer layout is incomplete");
        }
        const std::size_t component_bytes =
            checked_mul(layout.dflash_local_layer_bytes, layout.spec.dflash_local->layers,
                        "StateImage transfer payload overflow");
        payload = checked_add(
            payload, checked_mul(component_bytes, 2U, "StateImage transfer payload overflow"),
            "StateImage transfer payload overflow");
    }
    const std::uint64_t operations =
        2ULL * layout.spec.linear.layers + 1ULL +
        (layout.spec.dflash_local ? 2ULL * layout.spec.dflash_local->layers : 0ULL);
    if (operations > std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("StateImage transfer operation count exceeds uint32");
    }
    return TransferWork{.payload_bytes   = static_cast<std::uint64_t>(payload),
                        .copy_operations = static_cast<std::uint32_t>(operations)};
}

TransferWork dflash_local_transfer_work(const StateImageHostLayout& layout) {
    if (!layout.spec.dflash_local || !layout.dflash_local_k || !layout.dflash_local_v) {
        throw std::invalid_argument("StateImage has no DFlash local component");
    }
    const std::size_t component_bytes =
        checked_mul(layout.dflash_local_layer_bytes, layout.spec.dflash_local->layers,
                    "StateImage DFlash transfer payload overflow");
    const std::uint64_t operations = 2ULL * layout.spec.dflash_local->layers;
    if (component_bytes > std::numeric_limits<std::uint64_t>::max() / 2U ||
        operations > std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("StateImage DFlash transfer work exceeds its representation");
    }
    return TransferWork{.payload_bytes   = static_cast<std::uint64_t>(2U * component_bytes),
                        .copy_operations = static_cast<std::uint32_t>(operations)};
}

HostStatePool::HostStatePool(HostContextArena& arena, StateImageHostLayout layout)
    : layout_(std::move(layout)), arena_(&arena) {
    if (!same_host_layout(layout_, plan_host_state_image(layout_.spec))) {
        throw std::invalid_argument("HostStatePool image layout is invalid");
    }
    if (layout_.image_bytes < arena_->minimum_allocation_bytes()) {
        throw std::invalid_argument("Host state geometry is below the shared arena minimum");
    }
    const std::size_t maximum_slots = arena_->capacity_bytes() / layout_.image_bytes;
    if (maximum_slots > std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("Host state descriptor capacity exceeds uint32");
    }
    const auto capacity = static_cast<std::uint32_t>(maximum_slots);
    slots_.resize(capacity);
    free_slots_.resize(capacity);
    free_count_ = capacity;
    for (std::uint32_t index = 0; index < capacity; ++index) {
        free_slots_[index] = capacity - 1U - index;
    }
}

std::optional<HostStateSlotHandle> HostStatePool::allocate() noexcept {
    if (free_count_ == 0) { return std::nullopt; }
    auto storage = arena_->allocate(layout_.image_bytes);
    if (!storage) { return std::nullopt; }
    const std::uint32_t index = free_slots_[--free_count_];
    Slot& slot                = slots_[index];
    slot.storage              = std::move(*storage);
    ++occupied_;
    return HostStateSlotHandle{.index = index, .generation = slot.generation, .owner = this};
}

bool HostStatePool::can_allocate() const noexcept {
    return free_count_ != 0 && arena_->can_allocate(layout_.image_bytes);
}

bool HostStatePool::publish(HostStateSlotHandle handle) noexcept {
    if (!valid(handle)) { return false; }
    slots_[handle.index].storage.publish();
    return true;
}

bool HostStatePool::release(HostStateSlotHandle handle) noexcept {
    if (!valid(handle)) { return false; }
    Slot& slot = slots_[handle.index];
    (void)slot.storage.release();
    if (++slot.generation == 0) { ++slot.generation; }
    free_slots_[free_count_++] = handle.index;
    --occupied_;
    return true;
}

HostStateImageView HostStatePool::writable_view(HostStateSlotHandle handle) {
    if (!valid(handle)) { throw std::invalid_argument("HostStatePool handle is stale"); }
    return {.data = slot_data(handle.index), .layout = &layout_};
}

HostStateImageConstView HostStatePool::view(HostStateSlotHandle handle) const {
    if (!valid(handle)) { throw std::invalid_argument("HostStatePool handle is stale"); }
    return {.data = slot_data(handle.index), .layout = &layout_};
}

std::uint32_t HostStatePool::capacity() const noexcept {
    return static_cast<std::uint32_t>(slots_.size());
}

bool HostStatePool::valid(HostStateSlotHandle handle) const noexcept {
    return handle.owner == this && handle.index < slots_.size() &&
           slots_[handle.index].storage.valid() &&
           slots_[handle.index].generation == handle.generation;
}

std::byte* HostStatePool::slot_data(std::uint32_t index) const noexcept {
    return slots_[index].storage.data();
}

StateImageDevicePool::StateImageDevicePool(DeviceSpan backing, const StateImageDeviceLayout& layout)
    : linear_(backing, layout.linear),
      continuation_hidden_(layout.continuation_hidden.bind(backing)), host_layout_(layout.host) {
    if (continuation_hidden_.dtype != DType::BF16 || !continuation_hidden_.is_contiguous() ||
        continuation_hidden_.ne[0] != host_layout_.spec.hidden ||
        continuation_hidden_.ne[1] != linear_.slot_count()) {
        throw std::invalid_argument("StateImage continuation hidden layout is inconsistent");
    }
    if (layout.dflash_local.has_value() != host_layout_.spec.dflash_local.has_value()) {
        throw std::invalid_argument("StateImage DFlash layout is inconsistent");
    }
    StateImageSpec device_spec{.linear = layout.linear.spec, .hidden = continuation_hidden_.ne[0]};
    if (layout.dflash_local) {
        device_spec.dflash_local = DFlashLocalStateSpec{
            .layers   = static_cast<std::uint32_t>(layout.dflash_local->k.size()),
            .capacity = layout.dflash_local->capacity,
            .kv_heads = layout.dflash_local->num_kv_heads,
            .head_dim = layout.dflash_local->head_dim,
        };
    }
    if (!same_host_layout(host_layout_, plan_host_state_image(device_spec))) {
        throw std::invalid_argument("StateImage host layout does not match its device components");
    }
    if (layout.dflash_local) {
        if (layout.dflash_local->lane_capacity != linear_.slot_count()) {
            throw std::invalid_argument("StateImage components do not share one slot geometry");
        }
        dflash_local_.emplace(backing, *layout.dflash_local);
    }
    // port (sm_89): O1's step replay has to restore the recurrent state of every layer, and the
    // only way to know whether a per-step snapshot is affordable is the size of one slot. Printed
    // once, under the switch, next to the width a copy of it would move.
    if (std::getenv("NINFER_O1_REPLAY") != nullptr) {
        const auto probe = linear_.slot_view(0);
        const std::size_t per_slot = static_cast<std::size_t>(linear_.layer_count()) *
                                         (probe.conv_layer_bytes + probe.recurrent_layer_bytes) +
                                     continuation_hidden_slot(0).bytes();
        std::fprintf(stderr,
                     "[o1s] state image: layers=%u conv/layer=%zu recurrent/layer=%zu "
                     "hidden=%zu slot=%zu bytes (%.1f MiB) slots=%d\\n",
                     linear_.layer_count(), probe.conv_layer_bytes, probe.recurrent_layer_bytes,
                     continuation_hidden_slot(0).bytes(), per_slot,
                     static_cast<double>(per_slot) / (1024.0 * 1024.0), linear_.slot_count());
        std::fflush(stderr);
        // What a per-step snapshot would cost, measured here rather than estimated: a replay has to
        // copy one slot out and, when it fires, back.
        if (linear_.slot_count() >= 2) {
            constexpr int kRounds = 20;
            cudaStreamSynchronize(nullptr);
            const auto begin = std::chrono::steady_clock::now();
            for (int round = 0; round < kRounds; ++round) { copy_slot(0, 1, nullptr); }
            cudaStreamSynchronize(nullptr);
            const double ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - begin)
                                  .count() /
                              kRounds;
            std::fprintf(stderr, "[o1s] copy_slot %d rounds: %.3f ms/slot (%.0f MiB/s)\n", kRounds, ms,
                         static_cast<double>(per_slot) / (1024.0 * 1024.0) / (ms / 1000.0));
            std::fflush(stderr);
        }
    }
}

StateImageDevicePool::StateImageDevicePool(DeviceSpan backing,
                                           const StateImageSlotLayout& slot_layout,
                                           const StateImageHostLayout& host_layout,
                                           std::uint32_t active_slots)
    : linear_(backing, make_slot_binding(slot_layout, active_slots)),
      continuation_hidden_(make_slot_hidden(slot_layout, backing)), host_layout_(host_layout),
      slot_major_(true), active_slots_(active_slots), max_slots_(slot_layout.max_slots),
      hidden_slot_stride_bytes_(static_cast<std::int64_t>(slot_layout.slot_bytes)),
      loop_passes_(slot_layout.loop_passes == 0 ? 1 : slot_layout.loop_passes) {
    if (active_slots_ == 0 || active_slots_ > max_slots_) {
        throw std::invalid_argument("StateImage slot-major active slot count is out of range");
    }
    if (slot_layout.dflash_local.has_value() != host_layout_.spec.dflash_local.has_value()) {
        throw std::invalid_argument("StateImage slot-major DFlash layout is inconsistent");
    }
    if (continuation_hidden_.dtype != DType::BF16 || !continuation_hidden_.is_contiguous() ||
        continuation_hidden_.ne[0] != slot_layout.hidden ||
        continuation_hidden_.ne[1] != static_cast<std::int32_t>(max_slots_) ||
        host_layout_.spec.hidden != slot_layout.hidden ||
        host_layout_.spec.linear.layers != slot_layout.linear.layers ||
        host_layout_.spec.linear.conv_channels != slot_layout.linear.conv_channels ||
        host_layout_.spec.linear.conv_width != slot_layout.linear.conv_width ||
        host_layout_.spec.linear.value_heads != slot_layout.linear.value_heads ||
        host_layout_.spec.linear.value_head_dim != slot_layout.linear.value_head_dim ||
        host_layout_.spec.linear.key_head_dim != slot_layout.linear.key_head_dim ||
        host_layout_.spec.linear.conv_dtype != slot_layout.linear.conv_dtype ||
        host_layout_.image_bytes != slot_layout.host_image_bytes) {
        throw std::invalid_argument(
            "StateImage slot-major host layout does not match its descriptor components");
    }
    if (slot_layout.dflash_local) {
        const auto& d = *slot_layout.dflash_local;
        const auto& h = *host_layout_.spec.dflash_local;
        if (d.layers != h.layers || d.capacity != h.capacity || d.kv_heads != h.kv_heads ||
            d.head_dim != h.head_dim) {
            throw std::invalid_argument("StateImage slot-major DFlash host geometry differs");
        }
        dflash_local_.emplace(backing, make_dflash_slot_binding(slot_layout));
    }
}

void StateImageDevicePool::set_active_slots(std::uint32_t active_slots) {
    if (!slot_major_ || active_slots == 0 || active_slots > max_slots_ ||
        active_slots % loop_passes_ != 0) {
        throw std::out_of_range("StateImageDevicePool active slots are out of range");
    }
    linear_.set_active_base_slots(static_cast<std::int32_t>(active_slots / loop_passes_));
    active_slots_ = active_slots;
}

StateImageDeviceSlotView StateImageDevicePool::slot_view(std::int32_t slot) const {
    StateImageDeviceSlotView view{
        .linear              = linear_.slot_view(slot),
        .continuation_hidden = continuation_hidden_slot(slot),
    };
    if (dflash_local_) { view.dflash_local = dflash_local_->slot_view(slot); }
    return view;
}

Tensor StateImageDevicePool::continuation_hidden_slot(std::int32_t slot) const {
    validate_slot(slot, slot_count(), "StateImage slot is out of range");
    if (slot_major_) {
        return Tensor(static_cast<std::byte*>(continuation_hidden_.data) +
                          static_cast<std::int64_t>(slot) * hidden_slot_stride_bytes_,
                      DType::BF16, {host_layout_.spec.hidden});
    }
    return continuation_hidden_.slice(1, slot, 1).view({host_layout_.spec.hidden});
}

CyclicKVCache* StateImageDevicePool::dflash_local() noexcept {
    return dflash_local_ ? &*dflash_local_ : nullptr;
}

const CyclicKVCache* StateImageDevicePool::dflash_local() const noexcept {
    return dflash_local_ ? &*dflash_local_ : nullptr;
}

void StateImageDevicePool::zero_slot(std::int32_t slot, cudaStream_t stream) {
    validate_slot(slot, slot_count(), "StateImage zero slot is out of range");
    linear_.zero_slot(slot, stream);
    const Tensor hidden = continuation_hidden_slot(slot);
    CUDA_CHECK(cudaMemsetAsync(hidden.data, 0, hidden.bytes(), stream));
    if (dflash_local_) {
        for (std::uint32_t layer = 0; layer < dflash_local_->layer_count(); ++layer) {
            const Tensor k = dflash_local_layer_slot(*dflash_local_, slot, layer, true);
            const Tensor v = dflash_local_layer_slot(*dflash_local_, slot, layer, false);
            CUDA_CHECK(cudaMemsetAsync(k.data, 0, k.bytes(), stream));
            CUDA_CHECK(cudaMemsetAsync(v.data, 0, v.bytes(), stream));
        }
    }
}

void StateImageDevicePool::zero_all(cudaStream_t stream) {
    if (slot_major_) {
        for (std::int32_t slot = 0; slot < slot_count(); ++slot) { zero_slot(slot, stream); }
        return;
    }
    linear_.zero_all(stream);
    CUDA_CHECK(cudaMemsetAsync(continuation_hidden_.data, 0, continuation_hidden_.bytes(), stream));
    if (dflash_local_) {
        for (std::uint32_t layer = 0; layer < dflash_local_->layer_count(); ++layer) {
            const CyclicKVCacheLayerView view = dflash_local_->layer_view(layer);
            CUDA_CHECK(cudaMemsetAsync(view.k.data, 0, view.k.bytes(), stream));
            CUDA_CHECK(cudaMemsetAsync(view.v.data, 0, view.v.bytes(), stream));
        }
    }
}

void StateImageDevicePool::copy_slot(std::int32_t source, std::int32_t destination,
                                     cudaStream_t stream) {
    validate_slot(source, slot_count(), "StateImage copy source is out of range");
    validate_slot(destination, slot_count(), "StateImage copy destination is out of range");
    if (source == destination) { return; }
    linear_.copy_slot(source, destination, stream);
    const Tensor source_hidden      = continuation_hidden_slot(source);
    const Tensor destination_hidden = continuation_hidden_slot(destination);
    // One helper names the direction, so a reader of the call site does not have to decode the
    // cudaMemcpyKind argument (V10-12's first slice; the rest of this file follows).
    core::copy_bytes(destination_hidden.data, source_hidden.data, destination_hidden.bytes(),
                     core::TransferDirection::DeviceToDevice, stream);
    if (dflash_local_) {
        dflash_local_->copy_slot_from(*dflash_local_, source, destination, stream);
    }
}

void StateImageDevicePool::copy_dflash_local(std::int32_t source, std::int32_t destination,
                                             cudaStream_t stream) {
    validate_slot(source, slot_count(), "StateImage DFlash copy source is out of range");
    validate_slot(destination, slot_count(), "StateImage DFlash copy destination is out of range");
    if (!dflash_local_) { throw std::logic_error("StateImage has no DFlash local component"); }
    if (source != destination) {
        dflash_local_->copy_slot_from(*dflash_local_, source, destination, stream);
    }
}

void StateImageDevicePool::validate_host_layout(const StateImageHostLayout* layout,
                                                const std::byte* data) const {
    if (layout == nullptr || data == nullptr || !same_host_layout(*layout, host_layout_)) {
        throw std::invalid_argument("Host and device StateImage layouts do not match");
    }
}

void StateImageDevicePool::copy_to_host(std::int32_t source, HostStateImageView destination,
                                        cudaStream_t stream) const {
    validate_slot(source, slot_count(), "StateImage copy-to-host source is out of range");
    validate_host_layout(destination.layout, destination.data);
    for (std::uint32_t layer = 0; layer < linear_.layer_count(); ++layer) {
        const Tensor conv = linear_.conv_slot(layer, source);
        core::copy_bytes(byte_offset(destination.data, host_layout_.linear_conv.offset +
                                                           layer * host_layout_.linear_conv_layer_bytes),
                         conv.data, conv.bytes(), core::TransferDirection::DeviceToHost, stream);
        const Tensor recurrent = linear_.recurrent_slot(layer, source);
        core::copy_bytes(
            byte_offset(destination.data, host_layout_.linear_recurrent.offset +
                                              layer * host_layout_.linear_recurrent_layer_bytes),
            recurrent.data, recurrent.bytes(), core::TransferDirection::DeviceToHost, stream);
    }
    const Tensor hidden = continuation_hidden_slot(source);
    core::copy_bytes(byte_offset(destination.data, host_layout_.continuation_hidden.offset),
                     hidden.data, hidden.bytes(), core::TransferDirection::DeviceToHost, stream);
    if (dflash_local_) {
        for (std::uint32_t layer = 0; layer < dflash_local_->layer_count(); ++layer) {
            const Tensor k = dflash_local_layer_slot(*dflash_local_, source, layer, true);
            const Tensor v = dflash_local_layer_slot(*dflash_local_, source, layer, false);
            core::copy_bytes(
                byte_offset(destination.data, host_layout_.dflash_local_k->offset +
                                                  layer * host_layout_.dflash_local_layer_bytes),
                k.data, k.bytes(), core::TransferDirection::DeviceToHost, stream);
            core::copy_bytes(
                byte_offset(destination.data, host_layout_.dflash_local_v->offset +
                                                  layer * host_layout_.dflash_local_layer_bytes),
                v.data, v.bytes(), core::TransferDirection::DeviceToHost, stream);
        }
    }
}

void StateImageDevicePool::copy_from_host(HostStateImageConstView source, std::int32_t destination,
                                          cudaStream_t stream) {
    validate_slot(destination, slot_count(),
                  "StateImage copy-from-host destination is out of range");
    validate_host_layout(source.layout, source.data);
    for (std::uint32_t layer = 0; layer < linear_.layer_count(); ++layer) {
        const Tensor conv = linear_.conv_slot(layer, destination);
        core::copy_bytes(conv.data,
                         byte_offset(source.data, host_layout_.linear_conv.offset +
                                                      layer * host_layout_.linear_conv_layer_bytes),
                         conv.bytes(), core::TransferDirection::HostToDevice, stream);
        const Tensor recurrent = linear_.recurrent_slot(layer, destination);
        core::copy_bytes(
            recurrent.data,
            byte_offset(source.data, host_layout_.linear_recurrent.offset +
                                         layer * host_layout_.linear_recurrent_layer_bytes),
            recurrent.bytes(), core::TransferDirection::HostToDevice, stream);
    }
    const Tensor hidden = continuation_hidden_slot(destination);
    core::copy_bytes(hidden.data,
                     byte_offset(source.data, host_layout_.continuation_hidden.offset),
                     hidden.bytes(), core::TransferDirection::HostToDevice, stream);
    if (dflash_local_) {
        for (std::uint32_t layer = 0; layer < dflash_local_->layer_count(); ++layer) {
            const Tensor k = dflash_local_layer_slot(*dflash_local_, destination, layer, true);
            const Tensor v = dflash_local_layer_slot(*dflash_local_, destination, layer, false);
            core::copy_bytes(
                k.data,
                byte_offset(source.data, host_layout_.dflash_local_k->offset +
                                             layer * host_layout_.dflash_local_layer_bytes),
                k.bytes(), core::TransferDirection::HostToDevice, stream);
            core::copy_bytes(
                v.data,
                byte_offset(source.data, host_layout_.dflash_local_v->offset +
                                             layer * host_layout_.dflash_local_layer_bytes),
                v.bytes(), core::TransferDirection::HostToDevice, stream);
        }
    }
}

} // namespace ninfer::models::text_arch
