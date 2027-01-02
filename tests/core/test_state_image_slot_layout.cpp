// task-39 P1 step 1 host checks: model-family-neutral slot-major StateImage descriptor and its
// pure VMM block geometry. No device, CUDA allocation, Program integration or runtime default.
#include "models/common/text_arch/state/state_image_slot_layout.h"
#include "models/common/text_arch/program/storage/state_store.h"
#include "models/common/text_arch/state/state_image_finite.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

namespace {
using namespace ninfer;
using namespace ninfer::models::text_arch;

int failures = 0;
void require(bool condition, const char* what) {
    if (condition) { return; }
    ++failures;
    std::fprintf(stderr, "FAIL: %s\n", what);
}

StateImageSpec simple_gdn(std::uint32_t layers, std::int32_t hidden) {
    return StateImageSpec{
        .linear = {.layers = layers,
                   .conv_channels = 8,
                   .conv_width = 4,
                   .value_heads = 2,
                   .value_head_dim = 4,
                   .key_head_dim = 4,
                   .slot_count = 1,
                   .conv_dtype = DType::BF16},
        .hidden = hidden,
    };
}

bool aligned(std::size_t offset, std::size_t alignment) { return offset % alignment == 0; }

} // namespace

int main() {
    // 1) A generic GDN family (not Qwen4): two layers, hidden only, arbitrary vmm granularity.
    {
        StateImageSlotLayoutSpec spec{.state = simple_gdn(2, 16),
                                      .max_base_slots = 2,
                                      .loop_passes = 1,
                                      .slot_alignment = 256,
                                      .vmm_granularity = 4096};
        const auto layout = plan_state_image_slot_layout(spec);
        require(layout.max_slots == 2 && layout.loop_passes == 1,
                "max slots = base slots * loop passes");
        require(layout.components.size() == 5,
                "two conv + two recurrent + continuation hidden components");
        const auto* c0 = layout.component(StateImageSlotKind::GdnConv, 0);
        const auto* r0 = layout.component(StateImageSlotKind::GdnRecurrent, 0);
        require(c0 != nullptr && c0->bytes == 64 && aligned(c0->offset, 256),
                "conv layer 0 is 64 bytes at a 256-aligned offset");
        require(r0 != nullptr && r0->bytes == 128 && aligned(r0->offset, 256),
                "recurrent layer 0 is 128 bytes at a 256-aligned offset");
        require(layout.component(StateImageSlotKind::ContinuationHidden, 0) != nullptr,
                "continuation hidden is in the descriptor");
        require(layout.payload_bytes > 0 && layout.slot_bytes >= layout.payload_bytes &&
                    aligned(layout.slot_bytes, 4096),
                "slot block is padded to the supplied VMM granularity");
        require(layout.reserved_bytes() == layout.slot_bytes * layout.max_slots,
                "reservation is max_slots whole slot blocks");
        // Host image: conv 2*64=128 aligned to 256, recurrent 2*128=256, hidden 16*2=32,
        // then the final image rounds to 256 -> 768 bytes.
        require(layout.host_image_bytes == 768,
                "descriptor host image bytes match the host layout arithmetic");
        for (const auto& c : layout.components) {
            require(c.bytes != 0 && c.offset + c.bytes <= layout.payload_bytes &&
                        c.offset + c.bytes <= layout.slot_bytes,
                    "component lies within the slot payload/block and does not wrap");
        }
        // Every offset pair is non-overlapping by construction of the ascending cursor.
        std::size_t end = 0;
        for (const auto& c : layout.components) {
            require(c.offset >= end, "components are packed in ascending non-overlapping order");
            end = c.offset + c.bytes;
        }
        std::vector<std::byte> backing(layout.reserved_bytes());
        const auto all_layers =
            make_linear_attention_all_layers_view(layout, backing.data(), 2);
        require(all_layers.spec.layers == 2 && all_layers.spec.slot_count == layout.max_slots &&
                    all_layers.conv_slot_stride_bytes ==
                        static_cast<std::int64_t>(layout.slot_bytes) &&
                    all_layers.recurrent_slot_stride_bytes ==
                        static_cast<std::int64_t>(layout.slot_bytes),
                "descriptor maps to all-layers view with explicit slot stride bytes");
        require(all_layers.conv_layer_stride_bytes ==
                        static_cast<std::int64_t>(layout.component(StateImageSlotKind::GdnConv, 1)
                                                      ->offset -
                                                  layout.component(StateImageSlotKind::GdnConv, 0)
                                                      ->offset) &&
                    all_layers.recurrent_layer_stride_bytes ==
                        static_cast<std::int64_t>(
                            layout.component(StateImageSlotKind::GdnRecurrent, 1)->offset -
                            layout.component(StateImageSlotKind::GdnRecurrent, 0)->offset),
                "descriptor maps conv/recurrent layer pitch to all-layers view");
        require(static_cast<std::byte*>(all_layers.conv_layer0.data) ==
                        backing.data() + layout.component(StateImageSlotKind::GdnConv, 0)->offset &&
                    static_cast<std::byte*>(all_layers.recurrent_layer0.data) ==
                        backing.data() +
                            layout.component(StateImageSlotKind::GdnRecurrent, 0)->offset,
                "descriptor maps layer0 pointers into the slot-major backing");
        const auto hidden_view =
            make_continuation_hidden_slot_view(layout, backing.data(), 2);
        require(hidden_view.slot_stride_bytes ==
                        static_cast<std::int64_t>(layout.slot_bytes) &&
                    static_cast<std::byte*>(hidden_view.tensor.data) ==
                        backing.data() +
                            layout.component(StateImageSlotKind::ContinuationHidden, 0)->offset,
                "descriptor maps continuation hidden Tensor with explicit slot stride");
        const LinearAttentionStateSlotBinding binding{
            .spec = layout.linear,
            .max_slots = layout.max_slots,
            .conv_base_offset_bytes = static_cast<std::int64_t>(c0->offset),
            .recurrent_base_offset_bytes = static_cast<std::int64_t>(r0->offset),
            .conv_layer_stride_bytes = all_layers.conv_layer_stride_bytes,
            .recurrent_layer_stride_bytes = all_layers.recurrent_layer_stride_bytes,
            .conv_slot_stride_bytes = static_cast<std::int64_t>(layout.slot_bytes),
            .recurrent_slot_stride_bytes = static_cast<std::int64_t>(layout.slot_bytes),
        };
        LinearAttentionStatePool slot_major_pool(DeviceSpan{backing.data(), backing.size()}, binding);
        require(slot_major_pool.slot_count() == layout.max_slots &&
                    slot_major_pool.layer_count() == 2 &&
                    slot_major_pool.conv_slot_stride_bytes() ==
                        static_cast<std::int64_t>(layout.slot_bytes) &&
                    slot_major_pool.recurrent_slot_stride_bytes() ==
                        static_cast<std::int64_t>(layout.slot_bytes),
                "slot-major LinearAttentionStatePool exposes descriptor slot stride");
        const auto conv_slot_1 = slot_major_pool.conv_slot(0, 1);
        require(static_cast<std::byte*>(conv_slot_1.data) ==
                        backing.data() + c0->offset + layout.slot_bytes &&
                    static_cast<std::byte*>(slot_major_pool.layer_view(0).conv.data) ==
                        backing.data() + c0->offset &&
                    slot_major_pool.slot_view(1).conv_layer0.data == conv_slot_1.data,
                "slot-major pool per-slot views use explicit block stride while layer0 stays fixed");
    }

    // 1b) StateImageDevicePool slot-major constructor: descriptor + VMM backing, no GPU calls.
    {
        StateImageSlotLayoutSpec spec{.state = simple_gdn(2, 16),
                                      .max_base_slots = 2,
                                      .loop_passes = 1,
                                      .slot_alignment = 256,
                                      .vmm_granularity = 4096};
        const auto layout = plan_state_image_slot_layout(spec);
        LayoutBuilder builder;
        const auto device_layout = plan_state_image_device_pool(builder, spec.state);
        const auto host_only_layout = plan_state_image_host_layout(spec.state);
        require(host_only_layout.image_bytes == device_layout.host.image_bytes &&
                    host_only_layout.linear_conv.bytes ==
                        device_layout.host.linear_conv.bytes &&
                    host_only_layout.continuation_hidden.bytes ==
                        device_layout.host.continuation_hidden.bytes,
                "host-only StateImage planner matches the device planner's host geometry");
        std::vector<std::byte> slot_backing(layout.reserved_bytes());
        StateImageDevicePool pool(DeviceSpan{slot_backing.data(), slot_backing.size()}, layout,
                                  device_layout.host, 2);
        require(pool.slot_major() && pool.slot_count() == 2 && pool.max_slot_count() == 2 &&
                    pool.linear().slot_count() == 2 &&
                    pool.linear().conv_slot_stride_bytes() ==
                        static_cast<std::int64_t>(layout.slot_bytes),
                "StateImageDevicePool slot-major reports active/max slots and LinearAttention stride");
        const auto* hidden = layout.component(StateImageSlotKind::ContinuationHidden, 0);
        const Tensor hidden1 = pool.continuation_hidden_slot(1);
        require(hidden != nullptr && hidden1.bytes() == 16U * sizeof(std::uint16_t) &&
                    static_cast<std::byte*>(hidden1.data) ==
                        slot_backing.data() + hidden->offset + layout.slot_bytes &&
                    pool.continuation_hidden_slot_stride_bytes() ==
                        static_cast<std::int64_t>(layout.slot_bytes),
                "slot-major StateImageDevicePool hidden slot pointer uses explicit slot stride");
        const auto slot_view = pool.slot_view(1);
        require(static_cast<std::byte*>(slot_view.linear.conv_layer0.data) ==
                        slot_backing.data() +
                            layout.component(StateImageSlotKind::GdnConv, 0)->offset +
                            layout.slot_bytes &&
                    static_cast<std::byte*>(slot_view.continuation_hidden.data) ==
                        static_cast<std::byte*>(hidden1.data),
                "slot-major StateImageDevicePool slot_view maps conv/hidden at slot 1");
    }

    // 1c) Manual tail grow/shrink: StateImageStore free slots + StateImageDevicePool active slots.
    {
        StateImageSlotLayoutSpec spec{.state = simple_gdn(1, 16),
                                      .max_base_slots = 2,
                                      .loop_passes = 1,
                                      .slot_alignment = 256,
                                      .vmm_granularity = 4096};
        const auto layout = plan_state_image_slot_layout(spec);
        LayoutBuilder builder;
        const auto device_layout = plan_state_image_device_pool(builder, spec.state);
        std::vector<std::byte> elastic_backing(layout.reserved_bytes());
        StateImageDevicePool elastic_pool(DeviceSpan{elastic_backing.data(), elastic_backing.size()},
                                          layout, device_layout.host, 1);
        detail::StateImageStore store(elastic_pool, nullptr, 3, 1, 2);
        require(store.device_capacity() == 1 && store.max_device_capacity() == 2 &&
                    elastic_pool.slot_count() == 1 && elastic_pool.max_slot_count() == 2,
                "manual elastic state starts at active 1 / max 2 with stable store limits");
        elastic_pool.set_active_slots(2);
        require(store.grow_device_slots(2) && store.device_capacity() == 2,
                "tail slot mapping publishes a new active slot and grows the free-slot budget");
        require(store.can_shrink_device_slots(1) && store.shrink_device_slots(1) &&
                    store.device_capacity() == 1,
                "free tail slot can be returned without moving active slots");
        elastic_pool.set_active_slots(1);
        require(elastic_pool.slot_count() == 1, "pool active slots shrink back to the mapped tail");
        // task-62: the 1->2->1 grow/shrink cycle is repeatable, and an empty checkpoint set has no
        // droppable device replicas (the worker's tail-pin cleanup ladder starts from this state).
        require(store.droppable_checkpoint_device_replicas() == 0,
                "empty host-less state store reports droppable checkpoint replicas");
        elastic_pool.set_active_slots(2);
        require(store.grow_device_slots(2) && store.can_shrink_device_slots(1) &&
                    store.shrink_device_slots(1),
                "state store repeat grow/shrink cycle did not succeed");
        elastic_pool.set_active_slots(1);
        require(store.droppable_checkpoint_device_replicas() == 0,
                "repeated cycle left unexpected droppable checkpoint replicas");
    }

    // 1e) task-74: an active-safe shrink may not take a tail slot still held by a resident
    // lane. Freeing the tail slot (without moving any low resident handle) makes it shrinkable.
    {
        StateImageSlotLayoutSpec spec{.state = simple_gdn(1, 16),
                                      .max_base_slots = 8,
                                      .loop_passes = 1,
                                      .slot_alignment = 256,
                                      .vmm_granularity = 4096};
        const auto layout = plan_state_image_slot_layout(spec);
        LayoutBuilder builder;
        const auto device_layout = plan_state_image_device_pool(builder, spec.state);
        std::vector<std::byte> backing(layout.reserved_bytes());
        StateImageDevicePool pool(DeviceSpan{backing.data(), backing.size()}, layout,
                                  device_layout.host, 8);
        detail::StateImageStore store(pool, nullptr, 8, 8, 8);
        std::vector<detail::StateImageHandle> handles;
        for (int i = 0; i < 8; ++i) {
            auto handle = store.reserve_destination();
            require(handle.has_value(), "task-74 resident-state allocation failed");
            if (handle) { handles.push_back(*handle); }
        }
        require(handles.size() == 8, "task-74 did not allocate eight resident states");
        require(store.physical_slot(handles[0]) == 0 && store.physical_slot(handles[1]) == 1,
                "task-74 active-safe state handles must allocate low slots first");
        const auto tail_before = store.tail_occupancy_at_or_above(7);
        require(tail_before.reserved_or_other == 1 && tail_before.active_state_slots == 0 &&
                    tail_before.device_only_checkpoints == 0 &&
                    !store.lowest_free_device_slot().has_value(),
                "task-78 tail occupancy must report the reserved slot7 and no free slot");
        auto release_slot = [&](std::int32_t slot) {
            for (const auto handle : handles) {
                if (!store.valid(handle)) { continue; }
                if (store.physical_slot(handle) == slot) {
                    store.release(handle);
                    return true;
                }
            }
            return false;
        };
        require(!store.can_shrink_device_slots(7),"unexpected shrinkable tail before release");
        require(release_slot(7), "task-74 could not release resident tail slot7");
        require(store.lowest_free_device_slot().has_value() &&
                    *store.lowest_free_device_slot() == 7U,
                "task-78 lowest free base slot must become7 after release");
        require(store.can_shrink_device_slots(7),
                "free tail slot7 must be shrinkable while low resident slots stay live");
        require(!store.can_shrink_device_slots(6),
                "resident slot6 must block shrink to6");
        require(release_slot(6), "task-74 could not release resident tail slot6");
        require(store.can_shrink_device_slots(6) && store.shrink_device_slots(6) &&
                    store.device_capacity() == 6,
                "freeing the tail must allow shrink to6 without moving resident low slots");
    }

    // 1d) task-64: grow_device_slots must not expose stale free ids when low slots are occupied.
    // C8 state4->8 follows this exact shape: shrink to 4, four lanes allocate, one slot is
    // released while three remain occupied (retained checkpoints), then grow to 8. The buggy
    // append-at-vector-size path counted stale entries 1..3 as free, handing the same Device
    // slot to new lanes (duplicate physical state slots -> gdn_replay_fold rows overlap).
    {
        StateImageSlotLayoutSpec spec{.state = simple_gdn(1, 16),
                                      .max_base_slots = 8,
                                      .loop_passes = 1,
                                      .slot_alignment = 256,
                                      .vmm_granularity = 4096};
        const auto layout = plan_state_image_slot_layout(spec);
        LayoutBuilder builder;
        const auto device_layout = plan_state_image_device_pool(builder, spec.state);
        std::vector<std::byte> backing(layout.reserved_bytes());
        StateImageDevicePool pool(DeviceSpan{backing.data(), backing.size()}, layout,
                                  device_layout.host, 8);
        detail::StateImageStore store(pool, nullptr, 8, 8, 8);
        // Mimic the startup capture-driven free-list order [0..7], then shrink to state4.
        std::vector<detail::StateImageHandle> all;
        for (int i = 0; i < 8; ++i) {
            auto state = store.reserve_destination();
            require(state.has_value(), "task-64 initial state allocation failed");
            if (!state) { break; }
            all.push_back(*state);
        }
        for (const auto state : all) { (void)store.release(state); }
        require(store.shrink_device_slots(4), "task-64 state4 shrink failed");
        // State4 phase: four distinct lanes allocate, then only one slot is released while the
        // other three are retained (checkpoint/pin).
        std::vector<detail::StateImageHandle> low;
        for (int i = 0; i < 4; ++i) {
            auto state = store.reserve_destination();
            require(state.has_value(), "task-64 state4 allocation failed");
            if (!state) { break; }
            low.push_back(*state);
        }
        require(low.size() == 4, "task-64 state4 did not allocate four states");
        (void)store.release(low[3]);
        low.resize(3); // three occupied low slots remain
        require(store.grow_device_slots(8), "task-64 state4->8 store grow failed");
        std::vector<detail::StateImageHandle> burst;
        for (int i = 0; i < 5; ++i) {
            auto state = store.reserve_destination();
            require(state.has_value(), "task-64 burst device-slot allocation failed");
            if (!state) { break; }
            burst.push_back(*state);
        }
        require(burst.size() == 5, "task-64 grow exposed too few free device slots");
        for (const auto state : burst) {
            const auto slot = store.physical_slot(state);
            for (const auto held : low) {
                require(slot != store.physical_slot(held),
                        "task-64 grow exposed a still-occupied low slot to a new lane");
            }
        }
        // The three retained low slots become free later; reallocation must still not duplicate
        // any of the five active burst slots.
        for (const auto state : low) { (void)store.release(state); }
        std::vector<detail::StateImageHandle> later;
        for (int i = 0; i < 3; ++i) {
            auto state = store.reserve_destination();
            require(state.has_value(), "task-64 later lane allocation failed");
            if (!state) { break; }
            later.push_back(*state);
        }
        require(later.size() == 3, "task-64 later lanes did not allocate three states");
        std::vector<std::int32_t> active_slots;
        for (const auto state : burst) { active_slots.push_back(store.physical_slot(state)); }
        for (const auto state : later) { active_slots.push_back(store.physical_slot(state)); }
        std::int64_t duplicates = 0;
        for (std::size_t i = 0; i < active_slots.size(); ++i) {
            for (std::size_t j = i + 1; j < active_slots.size(); ++j) {
                if (active_slots[i] == active_slots[j]) { ++duplicates; }
            }
        }
        require(active_slots.size() == 8 && duplicates == 0,
                "task-64 grow exposed duplicate physical StateImage slots (replay row overlap)");
    }

    // 2) GDN + DFlash local (Qwen4-like family, arbitrary geometry): K/V components per layer.
    {
        StateImageSlotLayoutSpec spec{.state = simple_gdn(1, 16),
                                      .max_base_slots = 4,
                                      .loop_passes = 2,
                                      .slot_alignment = 256,
                                      .vmm_granularity = 2048};
        spec.state.dflash_local = DFlashLocalStateSpec{
            .layers = 2, .capacity = 129, .kv_heads = 2, .head_dim = 2};
        const auto layout = plan_state_image_slot_layout(spec);
        require(layout.max_slots == 8, "C=4 with T=2 reserves eight slot blocks");
        require(layout.component(StateImageSlotKind::DFlashLocalK, 1) != nullptr &&
                    layout.component(StateImageSlotKind::DFlashLocalV, 1) != nullptr,
                "each DFlash layer has K and V components");
        const auto* k0 = layout.component(StateImageSlotKind::DFlashLocalK, 0);
        require(k0 != nullptr && k0->bytes == 2048 && aligned(k0->offset, 256),
                "DFlash local layer 0 uses the padded capacity and per-slot bytes");
        require(layout.slot_bytes % 2048 == 0 && layout.reserved_bytes() == layout.slot_bytes * 8,
                "DFlash family slot block is generic VMM padded and reserved for max slots");
        std::vector<std::byte> dflash_backing(layout.reserved_bytes());
        const auto dflash_view =
            make_dflash_local_slot_view(layout, dflash_backing.data(), 2);
        require(dflash_view.k_layer0.dtype == DType::BF16 &&
                    dflash_view.v_layer0.dtype == DType::FP16 &&
                    dflash_view.k_layer0.ne[2] == 2 && dflash_view.padded_capacity == 256 &&
                    dflash_view.layers == 2 &&
                    dflash_view.k_slot_stride_bytes ==
                        static_cast<std::int64_t>(layout.slot_bytes) &&
                    dflash_view.v_slot_stride_bytes ==
                        static_cast<std::int64_t>(layout.slot_bytes),
                "DFlash local view keeps K BF16 / V FP16 and explicit slot stride");
        require(dflash_view.k_layer0.data ==
                        dflash_backing.data() +
                            layout.component(StateImageSlotKind::DFlashLocalK, 0)->offset &&
                    dflash_view.v_layer0.data ==
                        dflash_backing.data() +
                            layout.component(StateImageSlotKind::DFlashLocalV, 0)->offset &&
                    dflash_view.k_layer_pitch_bytes ==
                        layout.component(StateImageSlotKind::DFlashLocalK, 1)->offset -
                            layout.component(StateImageSlotKind::DFlashLocalK, 0)->offset,
                "DFlash local view maps K/V layer0 pointers and constant layer pitch");
        LayoutBuilder dflash_builder;
        const auto dflash_device = plan_state_image_device_pool(dflash_builder, spec.state);
        std::vector<std::byte> dflash_pool_backing(layout.reserved_bytes());
        StateImageDevicePool dflash_pool(DeviceSpan{dflash_pool_backing.data(),
                                                    dflash_pool_backing.size()},
                                         layout, dflash_device.host, 2);
        require(dflash_pool.dflash_local() != nullptr && dflash_pool.slot_major(),
                "slot-major StateImageDevicePool accepts a DFlash local component");
        const auto dflash_slot = dflash_pool.slot_view(1);
        require(dflash_slot.dflash_local.has_value() &&
                    static_cast<std::byte*>(dflash_slot.dflash_local->k_layer0.data) ==
                        dflash_pool_backing.data() +
                            layout.component(StateImageSlotKind::DFlashLocalK, 0)->offset +
                            layout.slot_bytes,
                "slot-major DFlash local slot 1 pointer uses the explicit block stride");
    }

    // 3) Non-GDN dense family: no linear attention components, hidden only.
    {
        StateImageSpec empty{.linear = {}, .hidden = 64};
        empty.linear.slot_count = 1;
        StateImageSlotLayoutSpec spec{.state = empty,
                                      .max_base_slots = 2,
                                      .loop_passes = 1,
                                      .vmm_granularity = 1024};
        const auto layout = plan_state_image_slot_layout(spec);
        require(layout.components.size() == 1 &&
                    layout.component(StateImageSlotKind::ContinuationHidden, 0) != nullptr,
                "a non-GDN model still gets a hidden-only slot descriptor");
        require(layout.slot_bytes % 1024 == 0 && layout.max_slots == 2,
                "non-GDN model is VMM-padded generically, not dispatched by model name");
    }

    // 4) Family-specific extra state (QSA/linear state) without changing the shared descriptor.
    {
        StateImageSlotLayoutSpec spec{.state = simple_gdn(1, 8),
                                      .max_base_slots = 4,
                                      .loop_passes = 1,
                                      .slot_alignment = 256,
                                      .vmm_granularity = 4096};
        spec.extras.push_back(StateImageSlotExtra{.kind = StateImageSlotKind::QsaState,
                                                  .label = "qsa.tail.0",
                                                  .layer = 0,
                                                  .dtype = DType::BF16,
                                                  .bytes_per_slot = 1280,
                                                  .alignment = 512});
        const auto layout = plan_state_image_slot_layout(spec);
        const auto* qsa = layout.component(StateImageSlotKind::QsaState, 0);
        require(qsa != nullptr && qsa->bytes == 1280 && aligned(qsa->offset, 512),
                "QSA/extra component is descriptor-integrated and aligned");
        require(layout.components.size() == 4,
                "QSA extra joins the same descriptor as GDN/hidden components");
        require(layout.slot_bytes % 4096 == 0 && layout.max_slots == 4,
                "extra-component family still uses the common VMM-padded slot geometry");
        const auto plan = plan_state_image_vmm_blocks(layout, 2);
        require(plan.valid() && plan.segment_bytes() == layout.slot_bytes &&
                    plan.capacity_bytes() == layout.reserved_bytes() &&
                    plan.mapped_bytes() == layout.slot_bytes * 2,
                "VMM block plan reserves max slots and maps only the initial prefix");
        require(plan.slot_offset(0) == 0 && plan.slot_offset(1) == layout.slot_bytes,
                "slot blocks are contiguous and fixed-offset");
        std::vector<std::byte> host(plan.capacity_bytes());
        const StateImageSlotBlockView view(&layout, host.data(), 2);
        const auto* c0 = layout.component(StateImageSlotKind::GdnConv, 0);
        const auto* r0 = layout.component(StateImageSlotKind::GdnRecurrent, 0);
        require(c0 != nullptr && r0 != nullptr, "view test components exist");
        require(view.slot_stride_bytes() == layout.slot_bytes &&
                    view.component_offset_bytes(StateImageSlotKind::GdnConv, 0) ==
                        (c0 != nullptr ? c0->offset : 0),
                "slot block view exposes explicit slot stride and component offset");
        auto* conv0_slot0 = view.component(0, StateImageSlotKind::GdnConv, 0);
        auto* conv0_slot1 = view.component(1, StateImageSlotKind::GdnConv, 0);
        auto* rec0_slot0 = view.component(0, StateImageSlotKind::GdnRecurrent, 0);
        require(static_cast<std::byte*>(conv0_slot1) -
                            static_cast<std::byte*>(conv0_slot0) ==
                        static_cast<std::ptrdiff_t>(layout.slot_bytes),
                "the same component in adjacent slots differs by the slot block stride");
        require(static_cast<std::byte*>(rec0_slot0) - host.data() >= 0 &&
                    static_cast<std::size_t>(static_cast<std::byte*>(rec0_slot0) - host.data()) +
                            (r0 != nullptr ? r0->bytes : 0) <=
                        host.size(),
                "component view lies inside the host backing without overlap/wrap");
        bool threw = false;
        try { (void)view.component(2, StateImageSlotKind::GdnConv, 0); }
        catch (const std::out_of_range&) { threw = true; }
        require(threw, "slot block view rejects a slot past active_slots");
        threw = false;
        try { (void)view.component(0, StateImageSlotKind::DFlashLocalK, 0); }
        catch (const std::out_of_range&) { threw = true; }
        require(threw, "slot block view rejects an absent component");
        const auto extra_view = make_state_image_extra_slot_view(
            layout, host.data(), StateImageSlotKind::QsaState, 1, 2);
        require(extra_view.component_at(0, 0) ==
                        view.component(0, StateImageSlotKind::QsaState, 0) &&
                    extra_view.slot_stride_bytes ==
                        static_cast<std::int64_t>(layout.slot_bytes),
                "generic extra slot view maps QSA/other components with explicit slot stride");

        std::vector<std::byte> full(layout.reserved_bytes());
        StateImageSlotPool pool(DeviceSpan{full.data(), full.size()}, layout, 2);
        require(pool.slot_stride_bytes() == layout.slot_bytes &&
                    pool.component(1, StateImageSlotKind::GdnConv, 0) ==
                        static_cast<std::byte*>(full.data()) + layout.slot_bytes + c0->offset,
                "descriptor slot pool exposes per-slot component pointers at explicit stride");
        pool.set_active_slots(layout.max_slots);
        require(pool.active_slots() == layout.max_slots, "slot pool active slots can grow to max");
        threw = false;
        try { pool.set_active_slots(layout.max_slots + 1); }
        catch (const std::out_of_range&) { threw = true; }
        require(threw, "slot pool rejects active slots above the descriptor max");
        threw = false;
        try {
            std::vector<std::byte> small(layout.slot_bytes);
            StateImageSlotPool bad(DeviceSpan{small.data(), small.size()}, layout, 2);
            (void)bad;
        } catch (const std::invalid_argument&) { threw = true; }
        require(threw, "slot pool rejects backing smaller than its active slots");
    }

    // 4b) Explicit QSA tail descriptor components (two indexed layers).
    {
        StateImageSlotLayoutSpec spec{.state = simple_gdn(1, 8),
                                      .max_base_slots = 2,
                                      .loop_passes = 1,
                                      .slot_alignment = 256,
                                      .vmm_granularity = 4096};
        add_qsa_tail_components(spec, 2);
        const auto layout = plan_state_image_slot_layout(spec);
        const auto* keys0 = layout.component(StateImageSlotKind::QsaTailKeys, 0);
        const auto* rope1 = layout.component(StateImageSlotKind::QsaTailFirstRope, 1);
        require(keys0 != nullptr && keys0->bytes == 768 &&
                    rope1 != nullptr && rope1->bytes == 12 &&
                    layout.components.size() == 7,
                "QSA tail keys/first-rope components are descriptor-reserved per indexed layer");
        std::vector<std::byte> qsa_backing(layout.reserved_bytes());
        const auto keys_view = make_state_image_extra_slot_view(
            layout, qsa_backing.data(), StateImageSlotKind::QsaTailKeys, 2, 2);
        require(keys_view.slot_stride_bytes ==
                        static_cast<std::int64_t>(layout.slot_bytes) &&
                    static_cast<std::byte*>(keys_view.component_at(1, 1)) ==
                        qsa_backing.data() +
                            layout.component(StateImageSlotKind::QsaTailKeys, 1)->offset +
                            layout.slot_bytes,
                "QSA tail extra-slot view maps layer/slot pointers with explicit stride");
    }

    // 5) Tiny, non-aligned family geometry is padded generically; never refused or silently fixed.
    {
        StateImageSlotLayoutSpec spec{.state = simple_gdn(1, 3),
                                      .max_base_slots = 3,
                                      .loop_passes = 1,
                                      .slot_alignment = 256,
                                      .vmm_granularity = 65536};
        const auto layout = plan_state_image_slot_layout(spec);
        require(layout.slot_bytes == 65536 && layout.reserved_bytes() == 65536 * 3,
                "a small/unaligned family gets padded slot blocks, not a fixed-layout fallback");
        const auto plan = plan_state_image_vmm_blocks(layout, 1);
        require(plan.valid() && plan.mapped_bytes() == 65536 &&
                    plan.capacity_bytes() == 65536 * 3,
                "VMM plan maps the initial slot and reserves the full max-slot range");
    }

    // 6) Invalid plans are rejected before any allocation can happen.
    {
        StateImageSlotLayoutSpec zero{.state = simple_gdn(1, 3), .max_base_slots = 0};
        bool threw = false;
        try { (void)plan_state_image_slot_layout(zero); } catch (const std::invalid_argument&) {
            threw = true;
        }
        require(threw, "zero max_base_slots is rejected");
        StateImageSlotLayout layout;
        layout.max_slots = 2;
        layout.slot_bytes = 4096;
        threw = false;
        try { (void)plan_state_image_vmm_blocks(layout, 3); } catch (const std::invalid_argument&) {
            threw = true;
        }
        require(threw, "initial slots beyond the reserved max are rejected");
        StateImageSlotLayoutSpec bad_align{.state = simple_gdn(1, 3),
                                           .max_base_slots = 1,
                                           .slot_alignment = 300};
        threw = false;
        try { (void)plan_state_image_slot_layout(bad_align); } catch (const std::invalid_argument&) {
            threw = true;
        }
        require(threw, "a non-power-of-two slot alignment is rejected");
    }

    // 163: layout-aware finiteness of a StateImage payload (the gate used by export_state and
    // import_state). BF16 slices and the alignment gaps between regions are not float32 and
    // must never be scanned, or a valid checkpoint would be refused.
    {
        StateImageSpec spec = simple_gdn(2, 32);
        StateImageHostLayout layout = plan_state_image_host_layout(spec);
        require(layout.linear_recurrent.bytes != 0 && layout.linear_conv.bytes != 0,
                "163: host layout has conv and recurrent slices");
        require(layout.spec.linear.conv_dtype == DType::BF16, "163: simple_gdn conv is BF16");

        // Fill the whole image with a NaN bit pattern, then put finite floats in the scanned
        // slices. Gaps and the BF16 conv slice still hold NaN bytes and must be ignored.
        const std::uint32_t nan_bits = 0x7FC00000U;
        std::vector<std::byte> image(layout.image_bytes, std::byte{0});
        for (std::size_t i = 0; i + sizeof(nan_bits) <= image.size(); i += sizeof(nan_bits)) {
            std::memcpy(image.data() + i, &nan_bits, sizeof(nan_bits));
        }
        const auto put_float = [](std::vector<std::byte>& bytes, std::size_t offset, float value) {
            std::memcpy(bytes.data() + offset, &value, sizeof(value));
        };
        for (std::size_t i = 0; i < layout.linear_recurrent.bytes / sizeof(float); ++i) {
            put_float(image, layout.linear_recurrent.offset + i * sizeof(float), 1.5F);
        }
        require(state_image_nonfinite_slice(image.data(), image.size(), layout) == nullptr,
                "163: NaN bytes in padding and the BF16 conv slice are not scanned");

        put_float(image, layout.linear_recurrent.offset + 2 * sizeof(float),
                  std::numeric_limits<float>::quiet_NaN());
        require(state_image_nonfinite_slice(image.data(), image.size(), layout) != nullptr,
                "163: NaN in the recurrent slice is refused");
        put_float(image, layout.linear_recurrent.offset + 2 * sizeof(float), 2.0F);

        put_float(image, layout.linear_recurrent.offset + 3 * sizeof(float),
                  std::numeric_limits<float>::infinity());
        require(state_image_nonfinite_slice(image.data(), image.size(), layout) != nullptr,
                "163: Inf in the recurrent slice is refused");
        put_float(image, layout.linear_recurrent.offset + 3 * sizeof(float), 3.0F);
        require(state_image_nonfinite_slice(
                    image.data(),
                    layout.linear_recurrent.offset + layout.linear_recurrent.bytes - 1, layout) !=
                    nullptr,
                "163: a payload shorter than the scanned slice is refused");

        // With an FP32 conv slice it is scanned too: finite values pass, NaN is refused.
        spec.linear.conv_dtype = DType::FP32;
        StateImageHostLayout fp32_layout = plan_state_image_host_layout(spec);
        std::vector<std::byte> fp32_image(fp32_layout.image_bytes, std::byte{0});
        for (std::size_t i = 0; i < fp32_layout.linear_conv.bytes / sizeof(float); ++i) {
            put_float(fp32_image, fp32_layout.linear_conv.offset + i * sizeof(float), 0.25F);
        }
        for (std::size_t i = 0; i < fp32_layout.linear_recurrent.bytes / sizeof(float); ++i) {
            put_float(fp32_image, fp32_layout.linear_recurrent.offset + i * sizeof(float), 0.5F);
        }
        require(state_image_nonfinite_slice(fp32_image.data(), fp32_image.size(), fp32_layout) == nullptr,
                "163: finite FP32 conv and recurrent slices pass");
        put_float(fp32_image, fp32_layout.linear_conv.offset + 1 * sizeof(float),
                  std::numeric_limits<float>::infinity());
        require(state_image_nonfinite_slice(fp32_image.data(), fp32_image.size(), fp32_layout) != nullptr,
                "163: Inf in the FP32 conv slice is refused");
    }

    if (failures != 0) {
        std::fprintf(stderr, "%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("state image slot layout: all checks passed\n");
    return 0;
}
