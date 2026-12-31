#include "core/weight.h"
#include "ninfer/ops/linear.h"

#include "ops/linear/bf16/bf16_dispatch.h"
#include "ops/linear/fp8/fp8_dispatch.h"
#include "ops/linear/ggml/ggml_linear.h"
#include "ops/linear/linear_group.h"
#include "ops/linear/nvfp4/nvfp4_dispatch.h"
#include "ops/linear/q4/q4_dispatch.h"
#include "ops/linear/q5/q5_dispatch.h"
#include "ops/linear/q6/q6_dispatch.h"
#include "ops/linear/q8/q8_dispatch.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

std::int64_t checked_numel(const Tensor& tensor, const char* label) {
    std::int64_t total = 1;
    for (const std::int32_t extent : tensor.ne) {
        if (extent <= 0) {
            throw std::invalid_argument(std::string("linear: ") + label +
                                        " dimensions must be positive");
        }
        if (total > std::numeric_limits<std::int64_t>::max() / extent) {
            throw std::overflow_error("linear: tensor size overflows int64");
        }
        total *= extent;
    }
    return total;
}

bool aligned_to(const void* pointer, std::uintptr_t alignment) {
    return pointer != nullptr && (reinterpret_cast<std::uintptr_t>(pointer) & (alignment - 1)) == 0;
}

void validate_linear_policy(LinearPolicy policy) {
    switch (policy) {
    case LinearPolicy::A16Only:
    case LinearPolicy::AllowA8:
    case LinearPolicy::AllowA4:
        return;
    }
    throw std::invalid_argument("linear: invalid compute policy");
}

void validate_linear_semantics(const Tensor& x, const Weight& w, const Tensor& out,
                               LinearPolicy policy) {
    if (x.dtype != DType::BF16 || out.dtype != DType::BF16) {
        throw std::invalid_argument("linear: x/out must be BF16");
    }
    (void)checked_numel(x, "x");
    (void)checked_numel(out, "out");
    if (x.ne[2] != 1 || x.ne[3] != 1) {
        throw std::invalid_argument("linear: x must have shape [K,T]");
    }
    if (out.ne[2] != 1 || out.ne[3] != 1) {
        throw std::invalid_argument("linear: out must have shape [N,T]");
    }
    if (w.n <= 0 || w.k <= 0) {
        // Named in full: the caller's expectation is in x/out, so a bare "n/k must be positive"
        // leaves the reader to guess which projection produced an empty weight view.
        throw std::invalid_argument(
            "linear: weight n/k must be positive (n=" + std::to_string(w.n) +
            " k=" + std::to_string(w.k) + " qtype=" + std::to_string(static_cast<int>(w.qtype)) +
            " payload_bytes=" + std::to_string(w.payload_bytes) +
            " x=[K=" + std::to_string(x.ne[0]) + ",T=" + std::to_string(x.ne[1]) + "] out=[N=" +
            std::to_string(out.ne[0]) + ",T=" + std::to_string(out.ne[1]) + "])");
    }
    if (x.ne[0] != w.k || out.ne[0] != w.n || out.ne[1] != x.ne[1]) {
        throw std::invalid_argument("linear: expected [K,T] x [N,K] -> [N,T]");
    }
    if (!x.is_contiguous() || !out.is_contiguous()) {
        throw std::invalid_argument("linear: x/out must be contiguous");
    }
    if (!aligned_to(x.data, 16) || !aligned_to(out.data, 16)) {
        throw std::invalid_argument("linear: x/out must be non-null and 16-byte aligned");
    }
    validate_linear_policy(policy);
}

void dispatch_linear(const Tensor& x, const Weight& w, Tensor& out, LinearPolicy policy,
                     WorkspaceArena* workspace, cudaStream_t stream) {
    if (std::getenv("NINFER_NAN_PROBE") != nullptr) {
        std::fprintf(stderr, "[linear] qtype=%d n=%d k=%d T=%d policy=%d\n",
                     static_cast<int>(w.qtype), w.n, w.k, x.ne[1],
                     static_cast<int>(policy));
        std::fflush(stderr);
    }
    // NINFER_VERIFY_DECODE_ARITH=1 (task-54) or NINFER_MTP_EXACT_VERIFY=1 (task-59): run every
    // column of a narrow (T<=16) dense projection through the same T=1 dispatch a single-row
    // decode uses, so the verify rectangle's dense projections and output head match the
    // single-row decode arithmetic per column. T<=16 covers the MTP k7 verify width (T=8), the
    // adaptive low frame (T=4) and the DFlash k12 C1 rectangle (T=13). This does NOT make
    // speculative greedy output bit-identical to --spec none on its own: the GDN input projection
    // (unified separately in execution/gdn.cpp under NINFER_MTP_EXACT_VERIFY), the MoE router and
    // routed kernels, the hyper-connection mix and the QSA indexer are outside ops::linear, and
    // the fused residual projections go through ops::linear_add, which this arm does not cover.
    // When enabled it costs T launches and re-reads the weights per column (diagnostic only; never
    // a default).
    static const bool verify_decode_arith = [] {
        const char* value = std::getenv("NINFER_VERIFY_DECODE_ARITH");
        const char* exact = std::getenv("NINFER_MTP_EXACT_VERIFY");
        return (value != nullptr && value[0] == '1') || (exact != nullptr && exact[0] == '1');
    }();
    const bool dense_quant =
        w.qtype == QType::Q4_G64_FP16 || w.qtype == QType::Q5_G64_FP16 ||
        w.qtype == QType::Q6_G64_FP16 || w.qtype == QType::Q8_G32_FP16 || w.qtype == QType::BF16;
    if (verify_decode_arith && dense_quant && x.ne[1] > 1 && x.ne[1] <= 16 &&
        x.nb[1] % 16 == 0 && out.nb[1] % 16 == 0) {
        const std::int32_t tokens = x.ne[1];
        for (std::int32_t column = 0; column < tokens; ++column) {
            const Tensor x_col   = x.slice(1, column, 1);
            Tensor       out_col = out.slice(1, column, 1);
            dispatch_linear(x_col, w, out_col, policy, workspace, stream);
        }
        return;
    }
    switch (w.qtype) {
    case QType::Q4_G64_FP16:
        detail::q4_dispatch(x, w, out, policy, stream);
        return;
    case QType::Q5_G64_FP16:
        detail::q5_dispatch(x, w, out, policy, stream);
        return;
    case QType::Q6_G64_FP16:
        detail::q6_dispatch(x, w, out, policy, stream);
        return;
    case QType::Q8_G32_FP16:
        detail::q8_dispatch(x, w, out, policy, stream);
        return;
    case QType::BF16:
        detail::bf16_dispatch(x, w, out, policy, stream);
        return;
    case QType::NVFP4:
        detail::nvfp4_dispatch(x, w, out, policy, workspace, stream);
        return;
    case QType::FP8_E4M3FN_ROW_BF16:
        detail::fp8_dispatch(x, w, out, policy, workspace, stream);
        return;
    // GGML block encodings read their stored blocks in the kernel; see ops/linear/ggml/ggml_gemv.cuh.
    case QType::GGML_Q4_K:
    case QType::GGML_Q5_K:
    case QType::GGML_Q6_K:
    case QType::GGML_Q2_0:
    case QType::GGML_Q8_0:
    case QType::GGML_IQ4_NL:
    case QType::GGML_IQ4_XS:
    case QType::GGML_IQ2_XXS:
    case QType::GGML_IQ2_XS:
    case QType::GGML_IQ2_S:
    case QType::GGML_IQ3_XXS:
    case QType::GGML_IQ3_S:
    case QType::GGML_F16:
        detail::ggml::launch_linear(x, w, out, stream);
        return;
    case QType::FP32:
    case QType::INT32:
        break;
    }
    throw std::invalid_argument("linear: unsupported weight qtype");
}

} // namespace

std::size_t linear_workspace_capacity_bytes(QType qtype, std::int32_t output_rows,
                                            std::int32_t input_rows, LinearPolicy policy,
                                            std::int32_t min_tokens, std::int32_t max_tokens) {
    validate_linear_policy(policy);
    if (min_tokens <= 0 || max_tokens < min_tokens) {
        throw std::invalid_argument("linear workspace: invalid token interval");
    }

    switch (qtype) {
    case QType::Q4_G64_FP16:
        (void)detail::select_q4_launch(output_rows, input_rows, min_tokens, policy);
        (void)detail::select_q4_launch(output_rows, input_rows, max_tokens, policy);
        return 0;
    case QType::Q5_G64_FP16:
        (void)detail::select_q5_launch(output_rows, input_rows, min_tokens, policy);
        (void)detail::select_q5_launch(output_rows, input_rows, max_tokens, policy);
        return 0;
    case QType::Q6_G64_FP16:
        (void)detail::select_q6_launch(output_rows, input_rows, min_tokens, policy);
        (void)detail::select_q6_launch(output_rows, input_rows, max_tokens, policy);
        return 0;
    case QType::Q8_G32_FP16:
        (void)detail::select_q8_launch(output_rows, input_rows, min_tokens, policy);
        (void)detail::select_q8_launch(output_rows, input_rows, max_tokens, policy);
        return 0;
    case QType::BF16:
        (void)detail::select_bf16_launch(output_rows, input_rows, min_tokens, policy);
        (void)detail::select_bf16_launch(output_rows, input_rows, max_tokens, policy);
        return 0;
    case QType::NVFP4:
        return detail::nvfp4_linear_workspace_capacity_bytes(output_rows, input_rows, policy,
                                                             min_tokens, max_tokens);
    case QType::FP8_E4M3FN_ROW_BF16:
        return detail::fp8_linear_workspace_capacity_bytes(output_rows, input_rows, policy,
                                                           min_tokens, max_tokens);
    // GGML: the decode streams the blocks in registers, so a launch needs no scratch.
    case QType::GGML_Q4_K:
    case QType::GGML_Q5_K:
    case QType::GGML_Q6_K:
    case QType::GGML_Q2_0:
    case QType::GGML_Q8_0:
    case QType::GGML_IQ4_NL:
    case QType::GGML_IQ4_XS:
    case QType::GGML_IQ2_XXS:
    case QType::GGML_IQ2_XS:
    case QType::GGML_IQ2_S:
    case QType::GGML_IQ3_XXS:
    case QType::GGML_IQ3_S:
    case QType::GGML_F16:
        return 0;
    case QType::FP32:
    case QType::INT32:
        break;
    }
    throw std::invalid_argument("linear workspace: unsupported weight qtype");
}

void linear(const Tensor& x, const Weight& w, Tensor& out, LinearPolicy policy,
            WorkspaceArena& workspace, cudaStream_t stream) {
    validate_linear_semantics(x, w, out, policy);
    dispatch_linear(x, w, out, policy, &workspace, stream);
}

void linear(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    validate_linear_semantics(x, w, out, LinearPolicy::A16Only);
    dispatch_linear(x, w, out, LinearPolicy::A16Only, nullptr, stream);
}

bool linear_group(const Tensor& x, const Weight* const* weights, Tensor* const* outs, int count,
                  LinearPolicy policy, cudaStream_t stream) {
    validate_linear_policy(policy);
    if (count <= 0 || count > 4 || weights == nullptr || outs == nullptr) {
        throw std::invalid_argument("linear_group: a group is one to four matrices");
    }
    // Prefill keeps the individual launches: the group kernel is the decode form.
    if (x.dtype != DType::BF16 || x.ne[1] != 1) { return false; }
    static const bool enabled =
        std::getenv("NINFER_LINEAR_GROUP") == nullptr || std::getenv("NINFER_LINEAR_GROUP")[0] != '0';
    if (!enabled) { return false; }
    for (int i = 0; i < count; ++i) {
        if (weights[i] == nullptr || outs[i] == nullptr) {
            throw std::invalid_argument("linear_group: null group member");
        }
        const Weight& w    = *weights[i];
        const Tensor& out  = *outs[i];
        if (w.n <= 0 || w.k <= 0 || out.dtype != DType::BF16 || out.ne[0] != w.n ||
            out.ne[1] != 1 || out.ne[2] != 1 || out.ne[3] != 1 || x.ne[0] != w.k) {
            throw std::invalid_argument("linear_group: a member is not [N,1] = [N,K] x [K,1]");
        }
    }
    return detail::ggml::launch_linear_group(x, weights, outs, count, stream);
}

} // namespace ninfer::ops
