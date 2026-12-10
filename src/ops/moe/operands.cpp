#include "ops/moe/operands.h"

#include "core/ggml_types.h"

#include <array>
#include <cmath>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {
namespace operand = common::operand;

void require(bool condition, const char* message) {
    if (!condition) { throw std::invalid_argument(message); }
}

struct MatrixBytes {
    std::size_t codes, high, scales;
};

MatrixBytes matrix_bytes(QType type, QuantLayout layout, int rows, int columns) {
    // port (sm_89) T116: one source of truth. The table this replaced had to be taught every new
    // block size by hand, and the 64x64 FP8 form would have needed a fourth spelling of the same
    // arithmetic; weight_geometry already owns the plane layout, so ask it.
    const auto geometry = weight_geometry(
        type, layout, std::array<std::uint64_t, 2>{std::uint64_t(rows), std::uint64_t(columns)});
    return {static_cast<std::size_t>(geometry.code_bytes),
            static_cast<std::size_t>(geometry.high_bytes),
            static_cast<std::size_t>(geometry.scale_bytes)};
}
} // namespace

void validate_route_profile(const RouteProfile& p) {
    require((p.hidden == 2048 && p.experts == 256 && p.top_k == 8) ||
                (p.hidden == 2560 && p.experts == 512 && p.top_k == 10),
            "topk softmax route: unsupported geometry");
}

void validate_expert_profile(const RoutedSwiGLUProfile& p) {
    validate_route_profile({p.ffn.hidden, p.experts, p.top_k});
    const auto& f = p.ffn;
    // GGML block streams: the container carries the experts exactly as the GGUF source encoded them,
    // so gate/up and down name one of the block types and the row geometry is the bank's own. The
    // decode happens in the kernel (ops/moe/ggml/ggml_experts.cu), which walks each row at runtime,
    // so the only arithmetic requirement is that every dot row is a whole number of 32-value groups:
    // 2048 / 32 = 64 and 512 / 32 = 16. Two rows are admitted - Qwen4Exp H=2560/I=640/E=512/K=10 and
    // Qwen4-35B-A3B H=2048/I=512/E=256/K=8. The 35B row keeps the scalar per-route kernels: the
    // blocked form is gated on E=512/K=10 and the int8 gate/up form on the int8-capable types, both
    // off this geometry, so it runs the arithmetic K-quant banks already took and no supported shape's
    // schedule moves.
    if (core::is_ggml_block(f.gate_up_type)) {
        require((f.hidden == 2560 && f.intermediate == 640 && p.experts == 512 &&
                 p.top_k == 10) ||
                    (f.hidden == 2048 && f.intermediate == 512 && p.experts == 256 &&
                     p.top_k == 8),
                "routed SwiGLU: unsupported GGML expert geometry");
        require(core::is_ggml_block(f.down_type) &&
                    f.gate_up_layout == QuantLayout::GgmlBlock &&
                    f.down_layout == QuantLayout::GgmlBlock &&
                    valid_linear_policy(f.gate_up_policy) && valid_linear_policy(f.down_policy),
                "routed SwiGLU: unsupported GGML expert profile");
        return;
    }
    if (f.hidden == 2560) {
        const bool nvfp4 = f.gate_up_type == QType::NVFP4 &&
                           f.gate_up_layout == QuantLayout::BlockScaleK16M128x4 &&
                           f.gate_up_policy == LinearPolicy::AllowA4;
        const bool fp8 = f.gate_up_type == QType::FP8_E4M3FN_BLOCK128X128_BF16 &&
                         f.gate_up_layout == QuantLayout::BlockScaleM128K128 &&
                         f.gate_up_policy == LinearPolicy::AllowA8;
        if (nvfp4 || fp8) {
            require(f.intermediate == 640 && f.down_type == f.gate_up_type &&
                        f.down_layout == f.gate_up_layout && f.down_policy == f.gate_up_policy,
                    "routed SwiGLU: unsupported block-scaled profile");
            return;
        }
        // port (sm_89): the Qwen4Exp expert shape in the groupwise-int family - a q4 gate/up
        // object and a q5 or q6 down object, all RowSplit. Decode state only; the artifact keeps
        // its own quantisation.
        require(f.intermediate == 640 && f.gate_up_type == QType::Q4_G64_FP16 &&
                    (f.down_type == QType::Q5_G64_FP16 || f.down_type == QType::Q6_G64_FP16) &&
                    f.gate_up_layout == QuantLayout::RowSplit &&
                    f.down_layout == QuantLayout::RowSplit && valid_linear_policy(f.gate_up_policy) &&
                    valid_linear_policy(f.down_policy),
                "routed SwiGLU: unsupported Qwen4Exp weight profile");
        return;
    }
    require(f.intermediate == 512 && f.gate_up_layout == QuantLayout::RowSplit &&
                f.down_layout == QuantLayout::RowSplit && valid_linear_policy(f.gate_up_policy) &&
                valid_linear_policy(f.down_policy),
            "routed SwiGLU: unsupported matrix geometry, layout or policy");
    // Mixed precision keeps each layer's bit width: a q4 or q5 gate/up bank may pair with a
    // q5 or q6 down bank (the artifact's own quantisation is decoded, never re-quantised).
    const bool gate_ok = f.gate_up_type == QType::Q4_G64_FP16 ||
                         f.gate_up_type == QType::Q5_G64_FP16;
    const bool down_ok = f.down_type == QType::Q5_G64_FP16 ||
                         f.down_type == QType::Q6_G64_FP16;
    require((gate_ok && down_ok) ||
                (f.gate_up_type == QType::Q8_G32_FP16 && f.down_type == QType::Q8_G32_FP16),
            "routed SwiGLU: unsupported weight profile");
}

void validate_shared_profile(const SwiGLUProfile& p, int hidden) {
    if (hidden == 2560) {
        require(p.hidden == hidden && p.intermediate == 640 && p.gate_up_type == QType::BF16 &&
                    p.down_type == QType::BF16 && p.gate_up_layout == QuantLayout::Contiguous &&
                    p.down_layout == QuantLayout::Contiguous &&
                    p.gate_up_policy == LinearPolicy::A16Only &&
                    p.down_policy == LinearPolicy::A16Only,
                "shared SwiGLU: unsupported BF16 profile");
        return;
    }
    require(p.hidden == hidden && p.intermediate == 512 && p.gate_up_type == QType::Q8_G32_FP16 &&
                p.down_type == QType::Q8_G32_FP16 && p.gate_up_layout == QuantLayout::RowSplit &&
                p.down_layout == QuantLayout::RowSplit && valid_linear_policy(p.gate_up_policy) &&
                valid_linear_policy(p.down_policy),
            "shared SwiGLU: unsupported matrix geometry, format or policy");
}

void validate_moe_profile(const MoeProfile& p) {
    validate_expert_profile(p.routed);
    validate_shared_profile(p.shared, p.routed.ffn.hidden);
}

void validate_interval(int first, int last) {
    require(first > 0 && last >= first, "MoE workspace: invalid token interval");
}

void validate_subset_kind(ExpertSubsetKind kind) {
    require(kind == ExpertSubsetKind::All || kind == ExpertSubsetKind::None ||
                kind == ExpertSubsetKind::MaskOnes || kind == ExpertSubsetKind::MaskZeros,
            "routed SwiGLU: invalid expert subset");
}

void validate_output(DType type, MoeEpilogue mode) {
    require((type == DType::BF16 || type == DType::FP32) &&
                (mode == MoeEpilogue::Write || mode == MoeEpilogue::AddResidual) &&
                (type == DType::BF16 || mode == MoeEpilogue::Write),
            "MoE: output requires FP32 Write, BF16 Write or BF16 AddResidual");
}

MoeOperands::MoeOperands(const char* operation, CudaExecutionView execution)
    : op_(operation), device_(execution.device()) {
    require(device_.type() == DeviceType::CUDA && execution.multiprocessor_count > 0,
            "MoE: invalid CUDA execution view");
}

void MoeOperands::read(const void* pointer, std::size_t bytes) {
    if (bytes) { reads_.at(read_count_++) = operand::range(pointer, bytes, op_); }
}

void MoeOperands::write(const Tensor& tensor) {
    writes_.at(write_count_++) = operand::range(tensor, op_);
}

int MoeOperands::input(const Tensor& x, int hidden) {
    require(x.ne[1] > 0, "MoE: T must be positive");
    operand::tensor(x, DType::BF16, {hidden, x.ne[1]}, 16, op_, "x", device_);
    read(x.data, x.bytes());
    return x.ne[1];
}

void MoeOperands::output(const Tensor& y, int hidden, int tokens, MoeEpilogue mode) {
    validate_output(y.dtype, mode);
    operand::tensor(y, y.dtype, {hidden, tokens}, 16, op_, "destination", device_);
    write(y);
}

void MoeOperands::control(const Weight& w, const RouteProfile& p) {
    operand::device(w.device, device_, op_, "control");
    require(w.qtype == QType::BF16 && w.layout == QuantLayout::Contiguous && w.n == p.experts + 1 &&
                w.k == p.hidden && w.ndim == 2 && w.shape[0] == w.n && w.shape[1] == w.k &&
                w.shape[2] == 1 && w.shape[3] == 1 && w.padded_shape[0] == w.n &&
                w.padded_shape[1] == w.k && operand::aligned(w.qdata, 16) && !w.qhigh && !w.scales,
            "MoE: invalid control weight");
    const auto bytes = std::size_t(w.n) * w.k * 2;
    require(w.payload_bytes >= bytes, "MoE: truncated control weight");
    read(w.qdata, bytes);
}

void MoeOperands::routes(const ExpertRoutes& r, int top_k, int tokens, bool writing) {
    operand::tensor(r.ids, DType::I32, {top_k, tokens}, 16, op_, "route IDs", device_);
    operand::tensor(r.coefficients, DType::FP32, {top_k, tokens}, 16, op_, "route coefficients",
                    device_);
    if (writing) {
        write(r.ids);
        write(r.coefficients);
    } else {
        read(r.ids.data, r.ids.bytes());
        read(r.coefficients.data, r.coefficients.bytes());
    }
}

void MoeOperands::coefficient(const Tensor& value, int tokens, bool writing) {
    operand::tensor(value, DType::FP32, {tokens}, 4, op_, "shared coefficients", device_);
    if (writing) {
        write(value);
    } else {
        read(value.data, value.bytes());
    }
}

void MoeOperands::subset(ExpertSubset subset, int experts) {
    validate_subset_kind(subset.kind);
    if (subset.kind == ExpertSubsetKind::MaskOnes || subset.kind == ExpertSubsetKind::MaskZeros) {
        operand::tensor(subset.mask, DType::I32, {experts}, 4, op_, "expert mask", device_);
        read(subset.mask.data, subset.mask.bytes());
    }
}

void MoeOperands::experts(const CudaSwiGLUExperts& w, const RoutedSwiGLUProfile& p) {
    operand::device(w.bank.device, device_, op_, "expert bank");
    // A split bank names the gate and the up object separately; a fused bank names one parent.
    // Supplying both forms is refused instead of resolved by precedence: the two row maps are
    // different, and picking one silently would read whatever happened to be at the address.
    const bool split = w.gate.codes != nullptr || w.up.codes != nullptr;
    require(w.bank.count == std::uint32_t(p.experts),
            "MoE: expert bank count or addressing differs");
    if (split) {
        require(w.gate.codes && w.up.codes && w.bank.gate_up.codes == nullptr &&
                    w.bank.gate_up.high == nullptr && w.bank.gate_up.scales == nullptr &&
                    w.bank.gate_up.offsets == nullptr && !w.bank.gate_up.indexed_storage.data,
                "MoE: split gate/up banks cannot be combined with a fused gate_up view");
        require(bool(w.gate.offsets) == bool(w.up.offsets) &&
                    bool(w.gate.offsets) == bool(w.bank.down.offsets),
                "MoE: split gate/up addressing differs");
    } else {
        require(bool(w.bank.gate_up.offsets) == bool(w.bank.down.offsets),
                "MoE: expert bank count or addressing differs");
    }
    for (const auto divisor : {w.activation_divisors.gate_up, w.activation_divisors.down}) {
        require(!divisor || (std::isfinite(*divisor) && *divisor > 0),
                "MoE: activation divisor must be finite and positive");
    }
    if (p.ffn.gate_up_type == QType::NVFP4) {
        require(w.activation_divisors.gate_up && w.activation_divisors.down,
                "MoE: NVFP4 A4 requires both activation divisors");
    } else if (p.ffn.gate_up_type == QType::FP8_E4M3FN_BLOCK128X128_BF16 ||
               p.ffn.gate_up_type == QType::FP8_E4M3FN_BLOCK64X64_BF16) {
        require(!w.activation_divisors.gate_up && !w.activation_divisors.down,
                "MoE: block FP8 has no activation divisors");
    }
    const auto matrix = [&](const ExpertMatrixDeviceView& view, QType type, QuantLayout layout,
                            int n, int k) {
        const auto bytes = matrix_bytes(type, layout, n, k);
        if (type == QType::NVFP4) {
            require(operand::aligned(view.divisors, alignof(float)) &&
                        view.divisor_stride <= (SIZE_MAX / sizeof(float) - 1) / (p.experts - 1),
                    "MoE: invalid NVFP4 matrix divisors");
            read(view.divisors, ((p.experts - 1) * view.divisor_stride + 1) * sizeof(float));
        } else {
            require(!view.divisors && view.divisor_stride == 0,
                    "MoE: this weight format has no matrix divisors");
        }
        if (view.offsets) {
            require(operand::aligned(view.offsets, 8), "MoE: unaligned expert offsets");
            read(view.offsets, std::size_t(p.experts) * 8);
            operand::device(view.indexed_storage.device, device_, op_, "indexed expert storage");
            require(view.indexed_storage.data && view.indexed_storage.bytes,
                    "MoE: missing indexed expert storage");
            read(view.indexed_storage.data, view.indexed_storage.bytes);
        }
        // port (sm_89), ledger 294: the ring leg. `ring.offsets` alone is its switch, so a view
        // that names part of it without the table is refused instead of being read as "no ring".
        // It addresses experts the way the pool does - one base plus a byte offset per expert - so
        // it needs the indexed form; an affine or packed bank has no per-expert table to put a ring
        // offset in, and mixing the two would be the 128 KiB-pitch confusion this leg exists to
        // avoid. Nothing here reads the ring unless a caller has described one.
        if (view.ring.present()) {
            require(view.offsets != nullptr, "MoE: the ring leg requires indexed expert addressing");
            require(view.ring.codes != nullptr, "MoE: the ring leg has no code plane");
            require(bool(view.ring.high) == bool(bytes.high) &&
                        bool(view.ring.scales) == bool(bytes.scales),
                    "MoE: the ring leg does not carry the bank's planes");
            require(operand::aligned(view.ring.offsets, 8), "MoE: unaligned ring offsets");
            read(view.ring.offsets, std::size_t(p.experts) * 8);
            operand::device(view.ring.storage.device, device_, op_, "ring storage");
            require(view.ring.storage.data && view.ring.storage.bytes, "MoE: missing ring storage");
            read(view.ring.storage.data, view.ring.storage.bytes);
        } else {
            require(!view.ring.codes && !view.ring.high && !view.ring.scales && !view.ring.storage.data &&
                        view.ring.storage.bytes == 0 && view.ring.pitch == 0,
                    "MoE: ring leg described without its offset table");
        }
        const auto plane = [&](const std::byte* base, std::size_t size, std::uint64_t stride,
                               std::size_t alignment = 16) {
            if (!size) {
                require(!base && !stride, "MoE: unexpected encoded plane");
                return;
            }
            require(operand::aligned(base, alignment), "MoE: missing or unaligned encoded plane");
            if (view.offsets) {
                const auto begin   = reinterpret_cast<std::uintptr_t>(view.indexed_storage.data);
                const auto address = reinterpret_cast<std::uintptr_t>(base);
                require(address >= begin && address - begin <= view.indexed_storage.bytes &&
                            size <= view.indexed_storage.bytes - (address - begin),
                        "MoE: indexed plane lies outside its storage");
            } else {
                if (!(stride >= size && stride % alignment == 0 &&
                      stride <= (SIZE_MAX - size) / std::size_t(p.experts - 1))) {
                    throw std::invalid_argument("MoE: invalid expert stride size=" +
                                                std::to_string(size) + " stride=" +
                                                std::to_string(stride) + " align=" +
                                                std::to_string(alignment));
                }
                read(base, (p.experts - 1) * stride + size);
            }
        };
        plane(view.codes, bytes.codes, view.code_stride);
        plane(view.high, bytes.high, view.high_stride);
        plane(view.scales, bytes.scales, view.scale_stride,
              type == QType::FP8_E4M3FN_BLOCK128X128_BF16 ||
                      type == QType::FP8_E4M3FN_BLOCK64X64_BF16
                  ? 2
                  : 16);
    };
    if (split) {
        // Each half holds one image of `intermediate` rows per expert. A bank whose stride spans
        // two images is a fused gate_up parent wearing the wrong name, and reading it as one half
        // would visit every other expert's gate rows; refuse it here rather than in a comment.
        const auto bytes = matrix_bytes(p.ffn.gate_up_type, p.ffn.gate_up_layout,
                                        p.ffn.intermediate, p.ffn.hidden);
        for (const auto* view : {&w.gate, &w.up}) {
            if (view->offsets) { continue; }
            require(view->code_stride >= bytes.codes && view->code_stride < 2 * bytes.codes,
                    "MoE: a split gate/up bank must stride exactly one expert image");
        }
        require(w.gate.codes != w.up.codes || w.gate.offsets != w.up.offsets,
                "MoE: split gate and up banks are the same object");
        matrix(w.gate, p.ffn.gate_up_type, p.ffn.gate_up_layout, p.ffn.intermediate, p.ffn.hidden);
        matrix(w.up, p.ffn.gate_up_type, p.ffn.gate_up_layout, p.ffn.intermediate, p.ffn.hidden);
    } else {
        matrix(w.bank.gate_up, p.ffn.gate_up_type, p.ffn.gate_up_layout, 2 * p.ffn.intermediate,
               p.ffn.hidden);
    }
    matrix(w.bank.down, p.ffn.down_type, p.ffn.down_layout, p.ffn.hidden, p.ffn.intermediate);
}

void MoeOperands::matrix(const Weight& w, int rows, int columns, QType type) {
    operand::device(w.device, device_, op_, "shared weight");
    require(w.qtype == type && w.n == rows && w.k == columns && w.ndim == 2 && w.shape[0] == rows &&
                w.shape[1] == columns && w.shape[2] == 1 && w.shape[3] == 1 &&
                w.padded_shape[0] == rows && w.padded_shape[1] == columns && !w.qhigh &&
                operand::aligned(w.qdata, 16),
            "MoE: invalid shared matrix");
    require(type == QType::BF16
                ? w.layout == QuantLayout::Contiguous && !w.scales
                : w.layout == QuantLayout::RowSplit && w.group_size == 32 && w.group == 32 &&
                      w.scale_dtype == DType::FP16 && operand::aligned(w.scales, 16),
            "MoE: invalid shared matrix encoding");
    const auto bytes = matrix_bytes(type, w.layout, rows, columns);
    require(w.payload_bytes >= bytes.codes + bytes.scales, "MoE: truncated shared matrix");
    read(w.qdata, bytes.codes);
    read(w.scales, bytes.scales);
}

void MoeOperands::shared(const SwiGLUWeights& weights, int hidden) {
    const auto profile = swiglu_profile(weights);
    validate_shared_profile(profile, hidden);
    matrix(weights.gate_up.weight, 2 * profile.intermediate, hidden, profile.gate_up_type);
    matrix(weights.down.weight, hidden, profile.intermediate, profile.down_type);
}

void MoeOperands::workspace(MemorySpan scratch) {
    operand::device(scratch.device, device_, op_, "workspace");
    require(scratch.bytes == 0 || scratch.data != nullptr, "MoE: workspace has no backing");
    if (scratch.bytes) {
        writes_.at(write_count_++) = operand::range(scratch.data, scratch.bytes, op_);
    }
}

void MoeOperands::finish() const {
    const auto writes = std::span(writes_).first(write_count_);
    operand::disjoint(writes, op_);
    for (const auto w : writes) {
        for (const auto r : std::span(reads_).first(read_count_)) { operand::disjoint(w, r, op_); }
    }
}
} // namespace ninfer::ops::detail
