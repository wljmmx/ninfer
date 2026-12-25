#include "ninfer/ops/gated_delta_net.h"

#include "core/device.h"
#include "ops/linear_attention/gated_delta_net/chunked/launch.h"
#include "ops/linear_attention/gated_delta_net/common.h"
#include "ops/linear_attention/gated_delta_net/launch.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

struct Geometry {
    std::int32_t qk_heads;
    std::int32_t value_heads;
    std::int32_t tokens;
};

void require_dtype(const Tensor& t, DType dtype, const char* name) {
    if (t.dtype != dtype) { throw std::invalid_argument(std::string("gated_delta_net: ") + name); }
}

void require_shape(const Tensor& t, std::int32_t n0, std::int32_t n1, std::int32_t n2,
                   std::int32_t n3, const char* name) {
    if (t.ne[0] != n0 || t.ne[1] != n1 || t.ne[2] != n2 || t.ne[3] != n3) {
        throw std::invalid_argument(std::string("gated_delta_net: invalid shape for ") + name);
    }
}

void require_contiguous_nonnull(const Tensor& t, const char* name) {
    if (!t.is_contiguous()) {
        throw std::invalid_argument(std::string("gated_delta_net: ") + name +
                                    " must be contiguous");
    }
    if (t.data == nullptr) {
        throw std::invalid_argument(std::string("gated_delta_net: ") + name +
                                    " data must be non-null");
    }
}

Geometry require_geometry(const Tensor& q, const Tensor& v) {
    const Geometry geometry{q.ne[1], v.ne[1], q.ne[2]};
    if (q.ne[0] != detail::gated_delta_net::kStateDim) {
        throw std::invalid_argument("gated_delta_net: state/head dimension must be 128");
    }
    if (!detail::gated_delta_net::are_head_counts_valid(geometry.qk_heads, geometry.value_heads)) {
        throw std::invalid_argument(
            "gated_delta_net: value heads must be at least q/k heads and divisible by them");
    }
    if (geometry.tokens <= 0) {
        throw std::invalid_argument("gated_delta_net: T must be positive");
    }
    return geometry;
}

void require_scale(float scale) {
    const float expected_scale =
        1.0f / std::sqrt(static_cast<float>(detail::gated_delta_net::kStateDim));
    if (!std::isfinite(scale) || scale <= 0.0f || std::abs(scale - expected_scale) > 1.0e-6f) {
        throw std::invalid_argument("gated_delta_net: scale must be 1/sqrt(128)");
    }
}

// `state_slot_stride` is in elements of the FP32 state pool (0 = derive the legacy contiguous
// stride from ssm_states.ne[2]). A slot-major StateImage descriptor passes its padded block stride
// divided by sizeof(float); it must not be smaller than one natural state record.
std::int64_t accept_state_slot_stride(std::int64_t value, std::int32_t value_heads) {
    const std::int64_t natural =
        static_cast<std::int64_t>(detail::gated_delta_net::kStateDim) *
        detail::gated_delta_net::kStateDim * value_heads;
    if (value < 0 || (value != 0 && value < natural)) {
        throw std::invalid_argument(
            "gated_delta_net: state_slot_stride must be 0 or at least one natural FP32 state record");
    }
    return value != 0 ? value : natural;
}

Geometry validate_recurrent(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                            const Tensor& beta, float scale, const Tensor& ssm_state,
                            const Tensor& out) {
    require_dtype(q, DType::BF16, "q must be BF16");
    require_dtype(k, DType::BF16, "k must be BF16");
    require_dtype(v, DType::BF16, "v must be BF16");
    require_dtype(out, DType::BF16, "out must be BF16");
    require_dtype(g, DType::FP32, "g must be FP32");
    require_dtype(beta, DType::FP32, "beta must be FP32");
    require_dtype(ssm_state, DType::FP32, "ssm_state must be FP32");

    const Geometry geometry = require_geometry(q, v);
    require_shape(q, detail::gated_delta_net::kStateDim, geometry.qk_heads, geometry.tokens, 1,
                  "q");
    require_shape(k, detail::gated_delta_net::kStateDim, geometry.qk_heads, geometry.tokens, 1,
                  "k");
    require_shape(v, detail::gated_delta_net::kStateDim, geometry.value_heads, geometry.tokens, 1,
                  "v");
    require_shape(out, detail::gated_delta_net::kStateDim, geometry.value_heads, geometry.tokens, 1,
                  "out");
    require_shape(g, geometry.value_heads, geometry.tokens, 1, 1, "g");
    require_shape(beta, geometry.value_heads, geometry.tokens, 1, 1, "beta");
    require_shape(ssm_state, detail::gated_delta_net::kStateDim, detail::gated_delta_net::kStateDim,
                  geometry.value_heads, 1, "ssm_state");

    require_contiguous_nonnull(q, "q");
    require_contiguous_nonnull(k, "k");
    require_contiguous_nonnull(v, "v");
    require_contiguous_nonnull(g, "g");
    require_contiguous_nonnull(beta, "beta");
    require_contiguous_nonnull(ssm_state, "ssm_state");
    require_contiguous_nonnull(out, "out");

    require_scale(scale);
    return geometry;
}

Geometry validate_recurrent_batch_update(const Tensor& q, const Tensor& k, const Tensor& v,
                                         const Tensor& g, const Tensor& beta, float scale,
                                         const Tensor& ssm_states, const Tensor& source_state_slots,
                                         const Tensor& destination_state_slots, const Tensor& out) {
    constexpr std::int32_t kMaximumBatch = 8;
    require_dtype(q, DType::BF16, "q must be BF16");
    require_dtype(k, DType::BF16, "k must be BF16");
    require_dtype(v, DType::BF16, "v must be BF16");
    require_dtype(out, DType::BF16, "out must be BF16");
    require_dtype(g, DType::FP32, "g must be FP32");
    require_dtype(beta, DType::FP32, "beta must be FP32");
    require_dtype(ssm_states, DType::FP32, "ssm_states must be FP32");
    require_dtype(source_state_slots, DType::I32, "source_state_slots must be I32");
    require_dtype(destination_state_slots, DType::I32, "destination_state_slots must be I32");

    const Geometry geometry  = require_geometry(q, v);
    const std::int32_t batch = q.ne[3];
    if (batch <= 0 || batch > kMaximumBatch || geometry.tokens != 1) {
        throw std::invalid_argument("gated_delta_net: batch update requires B=1..8 and W=1");
    }
    require_shape(q, detail::gated_delta_net::kStateDim, geometry.qk_heads, geometry.tokens, batch,
                  "q");
    require_shape(k, detail::gated_delta_net::kStateDim, geometry.qk_heads, geometry.tokens, batch,
                  "k");
    require_shape(v, detail::gated_delta_net::kStateDim, geometry.value_heads, geometry.tokens,
                  batch, "v");
    require_shape(out, detail::gated_delta_net::kStateDim, geometry.value_heads, geometry.tokens,
                  batch, "out");
    require_shape(g, geometry.value_heads, geometry.tokens, batch, 1, "g");
    require_shape(beta, geometry.value_heads, geometry.tokens, batch, 1, "beta");
    if (ssm_states.ne[0] != detail::gated_delta_net::kStateDim ||
        ssm_states.ne[1] != detail::gated_delta_net::kStateDim ||
        ssm_states.ne[2] != geometry.value_heads || ssm_states.ne[3] <= 0) {
        throw std::invalid_argument("gated_delta_net: invalid shape for pooled ssm_states");
    }
    require_shape(source_state_slots, batch, 1, 1, 1, "source_state_slots");
    require_shape(destination_state_slots, batch, 1, 1, 1, "destination_state_slots");

    require_contiguous_nonnull(q, "q");
    require_contiguous_nonnull(k, "k");
    require_contiguous_nonnull(v, "v");
    require_contiguous_nonnull(g, "g");
    require_contiguous_nonnull(beta, "beta");
    require_contiguous_nonnull(ssm_states, "ssm_states");
    require_contiguous_nonnull(source_state_slots, "source_state_slots");
    require_contiguous_nonnull(destination_state_slots, "destination_state_slots");
    require_contiguous_nonnull(out, "out");

    require_scale(scale);
    return geometry;
}

// The multi-token batch form: same operand contract as the one-token update, but the token axis
// carries W >= 1 columns per row and `valid_columns` may end a row early. A row whose live prefix
// reaches the chunked route's minimum runs the chunked kernel; a shorter row runs the sequential
// one - each row executes the same arithmetic the single-lane form runs at that token count.
Geometry validate_batch(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                        const Tensor& beta, float scale, const Tensor& ssm_states,
                        const Tensor& valid_columns, const Tensor& source_state_slots,
                        const Tensor& destination_state_slots, const Tensor& out) {
    constexpr std::int32_t kMaximumBatch = 8;
    require_dtype(q, DType::BF16, "q must be BF16");
    require_dtype(k, DType::BF16, "k must be BF16");
    require_dtype(v, DType::BF16, "v must be BF16");
    require_dtype(out, DType::BF16, "out must be BF16");
    require_dtype(g, DType::FP32, "g must be FP32");
    require_dtype(beta, DType::FP32, "beta must be FP32");
    require_dtype(ssm_states, DType::FP32, "ssm_states must be FP32");
    if (valid_columns.data != nullptr) {
        require_dtype(valid_columns, DType::I32, "valid_columns must be I32");
    }
    require_dtype(source_state_slots, DType::I32, "source_state_slots must be I32");
    require_dtype(destination_state_slots, DType::I32, "destination_state_slots must be I32");

    const Geometry geometry  = require_geometry(q, v);
    const std::int32_t batch = q.ne[3];
    const std::int32_t width = geometry.tokens;
    if (batch <= 0 || batch > kMaximumBatch || width <= 0) {
        throw std::invalid_argument("gated_delta_net: batch requires B=1..8 and a positive W");
    }
    require_shape(q, detail::gated_delta_net::kStateDim, geometry.qk_heads, width, batch, "q");
    require_shape(k, detail::gated_delta_net::kStateDim, geometry.qk_heads, width, batch, "k");
    require_shape(v, detail::gated_delta_net::kStateDim, geometry.value_heads, width, batch, "v");
    require_shape(out, detail::gated_delta_net::kStateDim, geometry.value_heads, width, batch,
                  "out");
    require_shape(g, geometry.value_heads, width, batch, 1, "g");
    require_shape(beta, geometry.value_heads, width, batch, 1, "beta");
    if (ssm_states.ne[0] != detail::gated_delta_net::kStateDim ||
        ssm_states.ne[1] != detail::gated_delta_net::kStateDim ||
        ssm_states.ne[2] != geometry.value_heads || ssm_states.ne[3] <= 0) {
        throw std::invalid_argument("gated_delta_net: invalid shape for pooled ssm_states");
    }
    require_shape(source_state_slots, batch, 1, 1, 1, "source_state_slots");
    require_shape(destination_state_slots, batch, 1, 1, 1, "destination_state_slots");
    if (valid_columns.data != nullptr) {
        require_shape(valid_columns, batch, 1, 1, 1, "valid_columns");
    }

    require_contiguous_nonnull(q, "q");
    require_contiguous_nonnull(k, "k");
    require_contiguous_nonnull(v, "v");
    require_contiguous_nonnull(g, "g");
    require_contiguous_nonnull(beta, "beta");
    require_contiguous_nonnull(ssm_states, "ssm_states");
    if (valid_columns.data != nullptr) { require_contiguous_nonnull(valid_columns, "valid_columns"); }
    require_contiguous_nonnull(source_state_slots, "source_state_slots");
    require_contiguous_nonnull(destination_state_slots, "destination_state_slots");
    require_contiguous_nonnull(out, "out");

    require_scale(scale);
    return geometry;
}

void validate_chunked(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                      const Tensor& beta, float scale, const Tensor& ssm_state_in,
                      const Tensor& ssm_state_out, const Tensor& out) {
    // ssm_state_out carries the running-state contract validated by validate_recurrent;
    // ssm_state_in is an equally-shaped read view (may alias ssm_state_out for in-place).
    const Geometry geometry = validate_recurrent(q, k, v, g, beta, scale, ssm_state_out, out);
    require_dtype(ssm_state_in, DType::FP32, "ssm_state_in must be FP32");
    require_shape(ssm_state_in, detail::gated_delta_net::kStateDim,
                  detail::gated_delta_net::kStateDim, geometry.value_heads, 1, "ssm_state_in");
    require_contiguous_nonnull(ssm_state_in, "ssm_state_in");
}

} // namespace

std::size_t gated_delta_net_workspace_capacity_bytes(std::int32_t qk_heads,
                                                     std::int32_t value_heads,
                                                     std::int32_t min_tokens,
                                                     std::int32_t max_tokens) {
    if (!detail::gated_delta_net::are_head_counts_valid(qk_heads, value_heads) || min_tokens <= 0 ||
        max_tokens < min_tokens) {
        throw std::invalid_argument("gated_delta_net workspace: invalid profile or interval");
    }
    namespace chunked = detail::gated_delta_net::chunked;
    return max_tokens < chunked::kMinTokens
               ? 0
               : chunked::workspace_layout(chunked::choose_chunk(max_tokens), qk_heads, value_heads,
                                           max_tokens).total_bytes;
}

std::size_t gated_delta_net_batch_workspace_capacity_bytes(std::int32_t qk_heads,
                                                          std::int32_t value_heads,
                                                          std::int32_t width, std::int32_t batch) {
    if (!detail::gated_delta_net::are_head_counts_valid(qk_heads, value_heads) || width <= 0 ||
        batch <= 0) {
        throw std::invalid_argument("gated_delta_net batch workspace: invalid rectangle");
    }
    namespace chunked = detail::gated_delta_net::chunked;
    return width < chunked::kMinTokens
               ? 0
               : chunked::workspace_layout(chunked::choose_chunk(width), qk_heads, value_heads, width,
                                           batch).total_bytes;
}

void gated_delta_net(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                     const Tensor& beta, float scale, bool normalize_qk, WorkspaceArena& ws,
                     Tensor& ssm_state, Tensor& out, DeviceExecutionView execution) {
    gated_delta_net(q, k, v, g, beta, scale, normalize_qk, ws, ssm_state, ssm_state, out,
                    execution);
}

void gated_delta_net_batch_update(const Tensor& q, const Tensor& k, const Tensor& v,
                                  const Tensor& g, const Tensor& beta, float scale,
                                  bool normalize_qk, Tensor& ssm_states,
                                  const Tensor& source_state_slots,
                                  const Tensor& destination_state_slots, Tensor& out,
                                  cudaStream_t stream, std::int64_t state_slot_stride) {
    const Geometry geometry = validate_recurrent_batch_update(
        q, k, v, g, beta, scale, ssm_states, source_state_slots, destination_state_slots, out);
    const std::int64_t slot_stride =
        accept_state_slot_stride(state_slot_stride, geometry.value_heads);

    detail::gated_delta_net::launch_recurrent_batch_update(
        q, k, v, g, beta, scale, normalize_qk, ssm_states, source_state_slots,
        destination_state_slots, Tensor{}, out, stream, slot_stride);
}

void gated_delta_net_batch(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                          const Tensor& beta, float scale, bool normalize_qk, WorkspaceArena& ws,
                          Tensor& ssm_states, const Tensor& valid_columns,
                          const Tensor& source_state_slots, const Tensor& destination_state_slots,
                          Tensor& out, DeviceExecutionView execution,
                          std::int64_t state_slot_stride) {
    const Geometry geometry = validate_batch(q, k, v, g, beta, scale, ssm_states, valid_columns,
                                             source_state_slots, destination_state_slots, out);
    if (execution.multiprocessor_count <= 0) {
        throw std::invalid_argument("gated_delta_net: invalid SM count");
    }
    const std::int32_t width = geometry.tokens;
    const std::int32_t batch = q.ne[3];
    const std::int64_t slot_stride =
        accept_state_slot_stride(state_slot_stride, geometry.value_heads);
    namespace chunked        = detail::gated_delta_net::chunked;
    // The physical width declares the rectangle; each row's live prefix comes out of the mask (or
    // is the whole width when the call is dense). Both kernels launch over every row and each
    // skips the other's rows inside the kernel, so no host read-back of the mask is needed and a
    // row always runs the same kernel its single-lane counterpart would.
    const chunked::Arguments args{
        static_cast<const __nv_bfloat16*>(q.data),
        static_cast<const __nv_bfloat16*>(k.data),
        static_cast<const __nv_bfloat16*>(v.data),
        static_cast<const float*>(g.data),
        static_cast<const float*>(beta.data),
        static_cast<const float*>(ssm_states.data),
        static_cast<float*>(ssm_states.data),
        static_cast<__nv_bfloat16*>(out.data),
        geometry.qk_heads,
        geometry.value_heads,
        width,
        width,
        batch,
        valid_columns.data == nullptr
            ? nullptr
            : static_cast<const std::int32_t*>(valid_columns.data),
        static_cast<const std::int32_t*>(source_state_slots.data),
        static_cast<const std::int32_t*>(destination_state_slots.data),
        slot_stride,
        scale,
    };
    // The chunked packets and scan only exist when the physical width can reach the chunked
    // minimum; below it the capacity query reports zero and the sequential kernel owns every row.
    if (width >= chunked::kMinTokens) {
        auto scope        = ws.scope();
        const int chunk_width = chunked::choose_chunk(width);
        const auto layout = chunked::workspace_layout(chunk_width, geometry.qk_heads,
                                                      geometry.value_heads, width, batch);
        const auto backing = ws.alloc_bytes(layout.total_bytes);
        auto* qk = static_cast<char*>(layout.qk.bind(backing).data);
        auto* control = static_cast<char*>(layout.control.bind(backing).data);
        chunked::launch_prepare(chunk_width, args, qk, control, normalize_qk, execution.stream);
        chunked::launch_recurrence(chunk_width, args, qk, control, execution);
    }
    detail::gated_delta_net::launch_recurrent_batch_update(
        q, k, v, g, beta, scale, normalize_qk, ssm_states, source_state_slots,
        destination_state_slots, valid_columns, out, execution.stream, slot_stride);
}

void gated_delta_net(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                     const Tensor& beta, float scale, bool normalize_qk, WorkspaceArena& ws,
                     const Tensor& ssm_state_in, Tensor& ssm_state_out, Tensor& out,
                     DeviceExecutionView execution) {
    validate_chunked(q, k, v, g, beta, scale, ssm_state_in, ssm_state_out, out);
    if (execution.multiprocessor_count <= 0) {
        throw std::invalid_argument("gated_delta_net: invalid SM count");
    }
    namespace chunked = detail::gated_delta_net::chunked;
    if (q.ne[2] < chunked::kMinTokens) {
        detail::gated_delta_net::launch_recurrent_inout(q, k, v, g, beta, scale, normalize_qk,
                                                        ssm_state_in, ssm_state_out, out,
                                                        execution.stream);
        return;
    }
    auto scope         = ws.scope();
    const int chunk_width = chunked::choose_chunk(q.ne[2]);
    const auto layout  = chunked::workspace_layout(chunk_width, q.ne[1], v.ne[1], q.ne[2]);
    const auto backing = ws.alloc_bytes(layout.total_bytes);
    auto* qk           = static_cast<char*>(layout.qk.bind(backing).data);
    auto* control      = static_cast<char*>(layout.control.bind(backing).data);
    // Ledger 199: the arena must hand back at least the layout it was asked for. GDN's own input,
    // output and state are all independent of the chunk width, so a short allocation here is the one
    // mechanism that can corrupt hidden while every GDN-side probe reads clean.
    if (backing.bytes < layout.total_bytes) {
        std::fprintf(stderr, "[gdn-ws] SHORT ch=%d need=%zu got=%zu\n", chunk_width,
                     layout.total_bytes, backing.bytes);
        std::fflush(stderr);
        throw std::runtime_error("gated delta net: workspace shorter than its layout");
    }
    if (std::getenv("NINFER_GDN_STATE_CHECK") != nullptr) {
        const auto ws_lo = reinterpret_cast<std::uintptr_t>(backing.data);
        const auto ws_hi = ws_lo + backing.bytes;
        const auto out_lo = reinterpret_cast<std::uintptr_t>(out.data);
        const auto out_bytes = std::size_t(out.ne[0]) * std::size_t(out.ne[1]) *
                               std::size_t(out.ne[2]) * sizeof(__nv_bfloat16);
        const auto out_hi = out_lo + out_bytes;
        const bool overlap = ws_lo < out_hi && out_lo < ws_hi;
        // Ledger 201: q/k/v are views into the same work_ arena, so they must be checked too - if the
        // (larger, on CH=32) GDN workspace were laid over them, GDN itself would read clean on its own
        // buffers while the next layer sees a corrupted hidden.
        const auto q_lo = reinterpret_cast<std::uintptr_t>(q.data);
        const auto q_hi = q_lo + std::size_t(q.ne[0]) * std::size_t(q.ne[1]) *
                                    std::size_t(q.ne[2]) * sizeof(__nv_bfloat16);
        const auto v_lo = reinterpret_cast<std::uintptr_t>(v.data);
        const auto v_hi = v_lo + std::size_t(v.ne[0]) * std::size_t(v.ne[1]) *
                                    std::size_t(v.ne[2]) * sizeof(__nv_bfloat16);
        std::fprintf(stderr,
                     "[gdn-ov] ch=%d ws=[%llx,%llx) out=[%llx,%llx) q=[%llx,%llx) v=[%llx,%llx) "
                     "ov_out=%d ov_q=%d ov_v=%d\n",
                     chunk_width, static_cast<unsigned long long>(ws_lo),
                     static_cast<unsigned long long>(ws_hi), static_cast<unsigned long long>(out_lo),
                     static_cast<unsigned long long>(out_hi), static_cast<unsigned long long>(q_lo),
                     static_cast<unsigned long long>(q_hi), static_cast<unsigned long long>(v_lo),
                     static_cast<unsigned long long>(v_hi), int(overlap),
                     int(ws_lo < q_hi && q_lo < ws_hi), int(ws_lo < v_hi && v_lo < ws_hi));
        std::fflush(stderr);
    }
    // The single-lane form is the batch form's B=1 dense case: width == tokens, no mask, and the
    // state views are the caller's own tensors, so every row offset in resolve_row_arguments is
    // zero and the kernel sequence is byte-for-byte the previous single-lane launch.
    // Ledger 203: this layer's own input. GDN writes nothing here, so a nan count here means hidden
    // was already corrupt before the op - which pins the failing layer without touching text.cpp.
    if (std::getenv("NINFER_GDN_Q_CHECK") != nullptr) {
        const std::size_t qn = std::size_t(q.ne[0]) * std::size_t(q.ne[1]) * std::size_t(q.ne[2]);
        std::vector<__nv_bfloat16> hq(qn);
        cudaMemcpy(hq.data(), q.data, qn * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);
        std::size_t q_bad = 0;
        float q_max = 0.0f;
        for (const auto value : hq) {
            const float f = __bfloat162float(value);
            if (!std::isfinite(f)) {
                ++q_bad;
            } else if (std::fabs(f) > q_max) {
                q_max = std::fabs(f);
            }
        }
        std::fprintf(stderr, "[gdn-q] ch=%d n=%zu bad=%zu max_abs=%.6g\n", chunk_width, qn, q_bad,
                     double(q_max));
        std::fflush(stderr);
    }
    const chunked::Arguments args{static_cast<const __nv_bfloat16*>(q.data),
                                  static_cast<const __nv_bfloat16*>(k.data),
                                  static_cast<const __nv_bfloat16*>(v.data),
                                  static_cast<const float*>(g.data),
                                  static_cast<const float*>(beta.data),
                                  static_cast<const float*>(ssm_state_in.data),
                                  static_cast<float*>(ssm_state_out.data),
                                  static_cast<__nv_bfloat16*>(out.data),
                                  q.ne[1],
                                  v.ne[1],
                                  q.ne[2],
                                  q.ne[2],
                                  1,
                                  nullptr,
                                  nullptr,
                                  nullptr,
                                  0,
                                  scale};
    chunked::launch_prepare(chunk_width, args, qk, control, normalize_qk, execution.stream);
    chunked::launch_recurrence(chunk_width, args, qk, control, execution);
    // Ledger 195: host-side finite check on the state this layer wrote. It needs no device printf (the
    // probe build hit an nvcc internal error) and answers whether the nan is written here or read by
    // the next layer.
    if (std::getenv("NINFER_GDN_STATE_CHECK") != nullptr) {
        const std::size_t n = std::size_t(ssm_state_out.ne[0]) * std::size_t(ssm_state_out.ne[1]) *
                              std::size_t(ssm_state_out.ne[2]);
        std::vector<float> host(n);
        cudaMemcpy(host.data(), ssm_state_out.data, n * sizeof(float), cudaMemcpyDeviceToHost);
        std::size_t bad = 0;
        float state_max = 0.0f;
        for (const float value : host) {
            if (!std::isfinite(value)) {
                ++bad;
            } else if (std::fabs(value) > state_max) {
                state_max = std::fabs(value);
            }
        }
        std::fprintf(stderr, "[gdn-state] ch=%d n=%zu bad=%zu max_abs=%.6g\n", chunk_width, n, bad,
                     double(state_max));
        // Ledger 196: the layer's own output, same idea. bf16 is converted with __bfloat162float;
        // float() on __nv_bfloat16 produced wrong values earlier (ledger 188).
        const std::size_t m = std::size_t(out.ne[0]) * std::size_t(out.ne[1]) *
                              std::size_t(out.ne[2]);
        std::vector<__nv_bfloat16> hb(m);
        cudaMemcpy(hb.data(), out.data, m * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);
        std::size_t bad_out = 0;
        float max_abs = 0.0f;
        for (const auto value : hb) {
            const float f = __bfloat162float(value);
            if (!std::isfinite(f)) {
                ++bad_out;
            } else if (std::fabs(f) > max_abs) {
                max_abs = std::fabs(f);
            }
        }
        // Ledger 195: max-abs separates "nan written" from "value exploded before the next layer".
        std::fprintf(stderr, "[gdn-out-state] ch=%d n=%zu bad=%zu max_abs=%.6g\n", chunk_width, m,
                     bad_out, double(max_abs));
        std::fflush(stderr);
    }
}

} // namespace ninfer::ops
