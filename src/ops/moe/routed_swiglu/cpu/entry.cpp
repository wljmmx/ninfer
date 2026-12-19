#include "ninfer/ops/moe.h"

#include "core/ggml_types.h"
#include "ops/common/host/operands.h"
#include "ops/moe/kernels/cpu/groupwise_int/work.h"
#include "ops/moe/routed_swiglu/cpu/dispatch.h"
#include "ops/moe/routed_swiglu/cpu/split.h"
#include "ops/moe/workspace.h"

#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace ninfer::ops {
namespace {
namespace impl            = detail::moe_routed_cpu;
namespace kernel          = detail::moe_cpu;
namespace operand         = common::operand;
constexpr int max_experts = 512;
constexpr auto op         = "routed_swiglu CPU";

void require(bool condition, const char* message) {
    if (!condition) { throw std::invalid_argument(message); }
}

class Operands {
public:
    Operands(const Tensor& x, Tensor& out, MemoryArena& workspace, std::size_t capacity,
             int hidden) {
        operand::tensor(x, DType::BF16, {hidden, x.ne[1]}, 2, op, "x", Device::cpu());
        operand::tensor(out, DType::FP32, {hidden, x.ne[1]}, 4, op, "destination", Device::cpu());
        operand::device(workspace.device(), Device::cpu(), op, "workspace");
        require(capacity <= workspace.capacity() - workspace.used(),
                "routed_swiglu CPU: insufficient workspace");
        output_ = operand::range(out, op);
        if (capacity) {
            const auto* begin =
                static_cast<const std::byte*>(workspace.storage().data) + workspace.used();
            require(operand::aligned(begin, 256),
                    "routed_swiglu CPU: workspace cursor must be 256-byte aligned");
            scratch_ = operand::range(begin, capacity, op);
            operand::disjoint(output_, scratch_, op);
        }
        read(x.data, x.bytes());
    }

    void tensor(const Tensor& value, DType dtype, std::initializer_list<int> shape,
                const char* name) const {
        operand::tensor(value, dtype, shape, dtype_size(dtype), op, name, Device::cpu());
        read(value.data, value.bytes());
    }

    void bank(const WeightBankView& bank, QType type, QuantLayout format_layout, int rows,
              int columns, int count, const std::array<bool, max_experts>& selected) const {
        require(bank.parent && bank.parent->data, "routed_swiglu CPU: missing weight bank");
        operand::device(bank.parent->device, Device::cpu(), op, "weight bank");
        const auto& layout       = bank.layout;
        const auto& geometry     = bank.parent->geometry;
        const auto elements      = std::size_t(rows) * columns;
        // GGML block banks carry no separate scale plane and no group: each row is a run of encoded
        // blocks, so only the region, the format and the row width are checked here.
        if (core::is_ggml_block(type)) {
            const auto ggml = core::ggml_block_geometry(type);
            const std::uint64_t row_bytes =
                std::uint64_t(columns) / ggml.block * ggml.type_bytes;
            require(layout.format == type && layout.layout == QuantLayout::GgmlBlock &&
                        layout.region.count == unsigned(count) &&
                        layout.region.rows == unsigned(rows) &&
                        layout.columns == unsigned(columns) &&
                        geometry.padded_columns == unsigned(columns) &&
                        std::int64_t(columns) % std::int64_t(ggml.block) == 0,
                    "routed_swiglu CPU: invalid GGML weight bank");
            require(layout.codes.expert_stride == std::uint64_t(rows) * row_bytes,
                    "routed_swiglu CPU: GGML bank stride disagrees with its row geometry");
            return;
        }
        const bool nvfp4         = type == QType::NVFP4;
        // port (sm_89, P4-B): Q8_G32_FP16 carries one plain int8 code per dimension (no high
        // plane) with an FP16 scale per 32-value group, so its code plane is elements bytes
        // and its scale plane elements/16 — against elements/2 and elements/32 for the
        // packed 4..6-bit family.
        const bool q8            = type == QType::Q8_G32_FP16;
        const auto native_layout = layout.layout == QuantLayout::BatchedBlockScaleK16M128x4
                                       ? QuantLayout::BlockScaleK16M128x4
                                       : layout.layout;
        const auto high_bytes    = type == QType::Q5_G64_FP16   ? elements / 8
                                   : type == QType::Q6_G64_FP16 ? elements / 4
                                                                : 0;
        const auto code_bytes    = q8 ? elements : elements / 2;
        const auto scale_bytes   = q8 ? elements / 16
                                      : elements / (nvfp4 ? 16 : 32);
        require(layout.format == type && native_layout == format_layout &&
                    layout.region.count == unsigned(count) &&
                    layout.region.rows == unsigned(rows) && layout.columns == unsigned(columns),
                "routed_swiglu CPU: weight bank differs from the profile");
        require(geometry.group_size == (nvfp4 ? 16 : q8 ? 32 : 64) &&
                    geometry.padded_columns == unsigned(columns) &&
                    geometry.scale_block_rows == 1 && layout.has_divisors == nvfp4,
                "routed_swiglu CPU: invalid weight geometry");
        // port (sm_89): a host-tier bank packs each expert into one segment, so the expected
        // layout has rebased plane offsets instead of the shared-array ones. A fused bank cannot be
        // packed that way - its three plane runs sit hundreds of MB apart - and names each plane's
        // origin through its own per-plane table instead, so the offsets are not comparable and only
        // the plane sizes and the region are checked.
        auto expected = describe_weight_bank(geometry, layout.region);
        if (bank.expert_offsets) {
            expected.codes.offset  = 0;
            expected.high.offset   = layout.codes.expert_bytes;
            expected.scales.offset = layout.codes.expert_bytes + layout.high.expert_bytes;
        }
        const bool per_plane = bank.codes_offsets != nullptr || bank.high_offsets != nullptr ||
                               bank.scales_offsets != nullptr;
        const bool planes_agree =
            per_plane
                ? layout.region == expected.region && layout.format == expected.format &&
                      layout.layout == expected.layout && layout.columns == expected.columns &&
                      layout.codes.expert_stride == expected.codes.expert_stride &&
                      layout.high.expert_stride == expected.high.expert_stride &&
                      layout.scales.expert_stride == expected.scales.expert_stride &&
                      layout.has_divisors == expected.has_divisors
                : layout == expected;
        require(layout.codes.expert_bytes == code_bytes &&
                    layout.high.expert_bytes == high_bytes &&
                    layout.scales.expert_bytes == scale_bytes &&
                    planes_agree,
                "routed_swiglu CPU: invalid native weight planes");
        require(bank.parent->weight_divisors.size() == geometry.divisor_count,
                "routed_swiglu CPU: invalid divisor storage");
        for (int expert = 0; expert < count; ++expert) {
            if (!selected[expert]) { continue; }
            for (const auto role : {ExpertPlaneKind::Codes, ExpertPlaneKind::High,
                                   ExpertPlaneKind::Scales}) {
                const auto& plane = role == ExpertPlaneKind::Codes  ? layout.codes
                                    : role == ExpertPlaneKind::High ? layout.high
                                                                    : layout.scales;
                if (!plane.expert_bytes) { continue; }
                const auto memory = bank.plane(role, expert);
                require(operand::aligned(memory.data, 16),
                        "routed_swiglu CPU: weight plane must be 16-byte aligned");
                read(memory.data, memory.bytes);
            }
            if (nvfp4) {
                const auto* divisor = bank.parent->weight_divisors.data() + layout.divisor_begin +
                                      expert * layout.divisor_stride;
                require(std::isfinite(*divisor) && *divisor > 0,
                        "routed_swiglu CPU: invalid expert divisor");
                read(divisor, sizeof(float));
            }
        }
    }

private:
    void read(const void* pointer, std::size_t bytes) const {
        if (!bytes) { return; }
        const auto range = operand::range(pointer, bytes, op);
        operand::disjoint(output_, range, op);
        if (scratch_.begin != scratch_.end) { operand::disjoint(scratch_, range, op); }
    }

    operand::Range output_{}, scratch_{};
};

} // namespace

std::size_t routed_swiglu_workspace_capacity_bytes(const RoutedSwiGLUProfile& profile,
                                                   ExpertSubsetKind subset, std::int32_t first,
                                                   std::int32_t last) {
    const auto& shape = impl::shape_dispatch(profile);
    impl::validate_capacity(subset, first, last);
    return subset == ExpertSubsetKind::None ? 0 : shape.capacity(last);
}

// port (sm_89): the gate/up/down form's CPU half. Its mats do not belong to a fused shape family,
// so the scratch is the activation plane alone: [intermediate, tokens] FP32.
std::size_t split_routed_swiglu_workspace_capacity_bytes(const RoutedSwiGLUProfile& profile,
                                                         ExpertSubsetKind subset,
                                                         std::int32_t first, std::int32_t last) {
    impl::validate_capacity(subset, first, last);
    if (subset == ExpertSubsetKind::None) { return 0; }
    if (profile.ffn.hidden <= 0 || profile.ffn.intermediate <= 0) {
        throw std::invalid_argument("routed_swiglu CPU: empty split profile");
    }
    if (std::getenv("NINFER_CPU_SPLIT_FAST") != nullptr &&
        profile.ffn.gate_up_type == QType::Q4_G64_FP16 &&
        profile.ffn.down_type == QType::Q5_G64_FP16 && profile.ffn.hidden == 2048 &&
        profile.ffn.intermediate == 512 && profile.experts == 256 && profile.top_k == 8 &&
        profile.ffn.gate_up_layout == QuantLayout::RowSplit &&
        profile.ffn.down_layout == QuantLayout::RowSplit) {
        return detail::moe_cpu::groupwise_int::capacity(last, 8);
    }
    return impl::split_capacity(profile.ffn.hidden, profile.ffn.intermediate, last);
}

void routed_swiglu(const Tensor& x, const RoutedSwiGLUProfile& profile,
                   const CpuSwiGLUExperts& experts, const ExpertRoutes& routes, ExpertSubset subset,
                   Tensor& destination, MemoryArena& workspace, CpuExecutionView execution,
                   std::uint32_t* missed_routes) {
    // The CPU half of a split layer runs exactly the routes its mask kept, so it never skips one.
    (void)missed_routes;
    const bool split_form = experts.gate.parent != nullptr || experts.up.parent != nullptr;
    const int tokens      = x.ne[1];
    impl::validate_capacity(subset.kind, tokens, tokens);
    const bool fast_split_capacity =
        subset.kind != ExpertSubsetKind::None &&
        std::getenv("NINFER_CPU_SPLIT_FAST") != nullptr &&
        profile.ffn.gate_up_type == QType::Q4_G64_FP16 &&
        profile.ffn.down_type == QType::Q5_G64_FP16 && profile.ffn.hidden == 2048 &&
        profile.ffn.intermediate == 512 && profile.experts == 256 && profile.top_k == 8 &&
        profile.ffn.gate_up_layout == QuantLayout::RowSplit &&
        profile.ffn.down_layout == QuantLayout::RowSplit;
    const auto capacity =
        subset.kind == ExpertSubsetKind::None
            ? std::size_t{0}
            : fast_split_capacity
                  ? detail::moe_cpu::groupwise_int::capacity(tokens, 8)
            : split_form ? impl::split_capacity(profile.ffn.hidden, profile.ffn.intermediate, tokens)
                         : impl::shape_dispatch(profile).capacity(tokens);
    // port (sm_89): the split half's scratch is the one number in this op that has been wrong for a
    // while - arming the CPU path fails with `workspace wants 23296 bytes ... arena holds 2560`, i.e.
    // the capacity says one activation plane and something inside asks for more. The shape that
    // produced the number is printed once so the formula can be corrected from a reading rather than
    // from arithmetic: `NINFER_CPU_ARENA_DEBUG=1`.
    if (std::getenv("NINFER_CPU_ARENA_DEBUG") != nullptr) {
        static bool announced = false;
        if (!announced) {
            announced = true;
            std::fprintf(stderr,
                         "[cpu-arena] hidden=%d intermediate=%d tokens=%d top_k=%d capacity=%zu\n",
                         profile.ffn.hidden, profile.ffn.intermediate, tokens, profile.top_k,
                         capacity);
            std::fflush(stderr);
        }
    }
    // port (sm_89): NINFER_CPU_TIMING separates the per-call setup (operand validation, route
    // bookkeeping, the scratch cursor) from the kernels. At a split layer's granularity the setup is
    // paid once per layer per token, so it competes with the arithmetic.
    const bool timing  = std::getenv("NINFER_CPU_TIMING") != nullptr;
    const auto started = std::chrono::steady_clock::now();
    auto workspace_scope = workspace.scope();
    MemoryArena scratch(detail::aligned_scratch(workspace, capacity));
    const Operands operands(x, destination, scratch, capacity, profile.ffn.hidden);
    if (subset.kind == ExpertSubsetKind::None) {
        std::memset(destination.data, 0, destination.bytes());
        return;
    }

    operands.tensor(routes.ids, DType::I32, {profile.top_k, tokens}, "route IDs");
    operands.tensor(routes.coefficients, DType::FP32, {profile.top_k, tokens}, "coefficients");
    const std::int32_t* mask = nullptr;
    if (subset.kind == ExpertSubsetKind::MaskOnes || subset.kind == ExpertSubsetKind::MaskZeros) {
        operands.tensor(subset.mask, DType::I32, {profile.experts}, "mask");
        mask = static_cast<const std::int32_t*>(subset.mask.data);
        // port (sm_89): one pass over the words instead of one branch per expert. The mask is
        // validated on every call - 40 times per split token - and a branch per entry was pure
        // per-call overhead: the same check as a branchless or of `value & ~1` costs a few cycles
        // per word and never mispredicts.
        std::uint32_t non_binary = 0;
        for (int e = 0; e < profile.experts; ++e) {
            non_binary |= static_cast<std::uint32_t>(mask[e]) & ~std::uint32_t{1};
        }
        require(non_binary == 0, "routed_swiglu CPU: mask must be binary");
    }
    const auto* ids          = static_cast<const std::int32_t*>(routes.ids.data);
    const auto* coefficients = static_cast<const float*>(routes.coefficients.data);
    std::array<bool, max_experts> selected{};
    bool has_work = false;
    if (std::getenv("NINFER_CPU_ROUTE_DUMP") != nullptr) {
        for (int t = 0; t < tokens; ++t) {
            const auto row = std::size_t(t) * profile.top_k;
            int finite     = 0;
            for (int j = 0; j < profile.top_k; ++j) {
                if (std::isfinite(coefficients[row + j])) { ++finite; }
            }
            std::fprintf(stderr, "[route-dump] t=%d finite=%d/%d c0=%.9g ids=%d,%d tokens=%d\n", t,
                         finite, profile.top_k, static_cast<double>(coefficients[row]),
                         ids[row], ids[row + 1], tokens);
        }
        std::fflush(stderr);
    }
    for (int t = 0; t < tokens; ++t) {
        const auto offset = std::size_t(t) * profile.top_k;
        for (int j = 0; j < profile.top_k; ++j) {
            const int expert = ids[offset + j];
            if (!(expert >= 0 && expert < profile.experts &&
                  std::isfinite(coefficients[offset + j]))) {
                // port (sm_89): report the offending values. The two causes need different fixes:
                // an out-of-range id means the router or its input is already wrong, a non-finite
                // coefficient means the layer produced NaN.
                std::fprintf(stderr,
                             "[cpu-route] t=%d j=%d id=%d experts=%d coef=%.9g finite=%d tokens=%d\n",
                             t, j, expert, profile.experts, static_cast<double>(coefficients[offset + j]),
                             int(std::isfinite(coefficients[offset + j])), tokens);
            }
            require(expert >= 0 && expert < profile.experts &&
                        std::isfinite(coefficients[offset + j]),
                    "routed_swiglu CPU: invalid route ID or coefficient");
            for (int previous = 0; previous < j; ++previous) {
                require(expert != ids[offset + previous], "routed_swiglu CPU: duplicate route ID");
            }
            if (kernel::participates(subset.kind, mask, expert)) {
                selected[expert] = true;
                has_work         = true;
            }
        }
    }
    if (!has_work) {
        std::memset(destination.data, 0, destination.bytes());
        return;
    }
    // port (sm_89): the gate/up/down form. Each matrix is validated against its own row domain:
    // gate and up are I rows wide, down is H rows — the fused 2I row map is not this form's.
    if (split_form && !core::is_ggml_block(profile.ffn.gate_up_type)) {
        require(experts.gate_up.parent == nullptr,
                "routed_swiglu CPU: a split gate/up bank cannot carry a fused gate_up view");
        require(experts.up.parent != nullptr, "routed_swiglu CPU: split gate without an up bank");
        require(experts.down.parent != nullptr, "routed_swiglu CPU: split form without a down bank");
        operands.bank(experts.gate, profile.ffn.gate_up_type, profile.ffn.gate_up_layout,
                      profile.ffn.intermediate, profile.ffn.hidden, profile.experts, selected);
        operands.bank(experts.up, profile.ffn.gate_up_type, profile.ffn.gate_up_layout,
                      profile.ffn.intermediate, profile.ffn.hidden, profile.experts, selected);
        operands.bank(experts.down, profile.ffn.down_type, profile.ffn.down_layout,
                      profile.ffn.hidden, profile.ffn.intermediate, profile.experts, selected);
        auto scope = scratch.scope();
        const bool fast_split =
            std::getenv("NINFER_CPU_SPLIT_FAST") != nullptr &&
            profile.ffn.gate_up_type == QType::Q4_G64_FP16 &&
            profile.ffn.down_type == QType::Q5_G64_FP16 && profile.ffn.hidden == 2048 &&
            profile.ffn.intermediate == 512 && profile.experts == 256 && profile.top_k == 8 &&
            profile.ffn.gate_up_layout == QuantLayout::RowSplit &&
            profile.ffn.down_layout == QuantLayout::RowSplit;
        if (fast_split) {
            detail::moe_cpu::groupwise_int::Plan plan{};
            plan.token_block = 8;
            plan.down_bits    = 5;
            plan.gate_bits    = 4;
            if (std::getenv("NINFER_CPU_SPLIT_AVX2") != nullptr) {
                plan.kernel      = &detail::moe_cpu::groupwise_int::avx2;
                plan.max_columns = 2;
            } else
            switch (impl::select_isa(execution.features())) {
            case impl::Isa::Avx512Bf16:
                plan.kernel      = &detail::moe_cpu::groupwise_int::avx512_bf16;
                plan.max_columns = 4;
                break;
            case impl::Isa::Avx512:
                plan.kernel      = &detail::moe_cpu::groupwise_int::avx512;
                plan.max_columns = 4;
                break;
            case impl::Isa::Avx2:
                plan.kernel      = &detail::moe_cpu::groupwise_int::avx2;
                plan.max_columns = 2;
                break;
            }
            detail::moe_cpu::Invocation args{
                .input        = static_cast<const std::uint16_t*>(x.data),
                .ids          = ids,
                .coefficients = coefficients,
                .experts      = experts,
                .subset       = subset.kind,
                .mask         = mask,
                .output       = static_cast<float*>(destination.data),
                .tokens       = tokens};
            detail::moe_cpu::groupwise_int::launch(args, plan, scratch, execution);
        } else {
            impl::split_launch(x, experts, routes, subset, destination, scratch, execution,
                               profile.ffn.hidden, profile.ffn.intermediate, profile.experts,
                               profile.top_k, allows_a8(profile.ffn.gate_up_policy));
        }
        if (timing) {
            const auto launch_ms = std::chrono::duration<double, std::milli>(
                                       std::chrono::steady_clock::now() - started).count();
            static double accumulated = 0.0;
            static std::uint64_t calls = 0;
            accumulated += launch_ms;
            if (++calls % 40 == 0) {
                std::fprintf(stderr, "[cpu] split form %.3fms per layer\n", accumulated / 40.0);
                accumulated = 0.0;
            }
        }
        return;
    }
    const auto& shape = impl::shape_dispatch(profile);
    // GGML banks are split (three objects) but have no bit-packed split kernel: they go through the
    // shape policy, whose launch reads the stored blocks. The fused form below stays as it was.
    if (split_form && core::is_ggml_block(profile.ffn.gate_up_type)) {
        require(experts.gate_up.parent == nullptr,
                "routed_swiglu CPU: a split gate/up bank cannot carry a fused gate_up view");
        require(experts.up.parent != nullptr, "routed_swiglu CPU: split gate without an up bank");
        require(experts.down.parent != nullptr,
                "routed_swiglu CPU: split form without a down bank");
        operands.bank(experts.gate, profile.ffn.gate_up_type, profile.ffn.gate_up_layout,
                      profile.ffn.intermediate, profile.ffn.hidden, profile.experts, selected);
        operands.bank(experts.up, profile.ffn.gate_up_type, profile.ffn.gate_up_layout,
                      profile.ffn.intermediate, profile.ffn.hidden, profile.experts, selected);
        operands.bank(experts.down, profile.ffn.down_type, profile.ffn.down_layout,
                      profile.ffn.hidden, profile.ffn.intermediate, profile.experts, selected);
        auto scope = scratch.scope();
        const kernel::Invocation ggml_args{.input        = static_cast<const std::uint16_t*>(x.data),
                                           .ids          = ids,
                                           .coefficients = coefficients,
                                           .experts      = experts,
                                           .subset       = subset.kind,
                                           .mask         = mask,
                                           .output       = static_cast<float*>(destination.data),
                                           .tokens       = tokens};
        shape.launch(ggml_args, scratch, execution);
        return;
    }
    operands.bank(experts.gate_up, profile.ffn.gate_up_type, profile.ffn.gate_up_layout,
                  2 * profile.ffn.intermediate, profile.ffn.hidden, profile.experts, selected);
    operands.bank(experts.down, profile.ffn.down_type, profile.ffn.down_layout, profile.ffn.hidden,
                  profile.ffn.intermediate, profile.experts, selected);
    auto scope = scratch.scope();
    const kernel::Invocation args{.input        = static_cast<const std::uint16_t*>(x.data),
                                  .ids          = ids,
                                  .coefficients = coefficients,
                                  .experts      = experts,
                                  .subset       = subset.kind,
                                  .mask         = mask,
                                  .output       = static_cast<float*>(destination.data),
                                  .tokens       = tokens};
    const auto setup_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started)
            .count();
    const auto launch_begin = std::chrono::steady_clock::now();
    shape.launch(args, scratch, execution);
    if (timing) {
        const auto launch_ms = std::chrono::duration<double, std::milli>(
                                   std::chrono::steady_clock::now() - launch_begin).count();
        static std::uint64_t calls = 0;
        static double acc[2]       = {0.0, 0.0};
        acc[0] += setup_ms;
        acc[1] += launch_ms;
        if (++calls % 40 == 0) {
            std::fprintf(stderr, "[cpu] setup=%.3fms kernel=%.3fms per layer\n", acc[0] / 40.0,
                         acc[1] / 40.0);
            for (double& value : acc) { value = 0.0; }
        }
    }
}

} // namespace ninfer::ops
