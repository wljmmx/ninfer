// Bitwise batch-shape invariance of the Q4-35B (H=2048, E=256, K=8) router and the single-token
// two-phase logits path. T=1 stays the independent fast Vector plan, T=2..32 share the TokenTile
// reduction order, and T=33 stays the Mma plan.

#include "core/arena.h"
#include "core/device.h"
#include "core/memory.h"
#include "ninfer/ops/moe.h"
#include "ops/moe/topk_softmax_route/dispatch.h"
#include "ops/op_tester.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

namespace route = ninfer::ops::detail::moe_route;

constexpr int kHidden       = 2048;
constexpr int kExperts      = 256;
constexpr int kTopK         = 8;
constexpr int kControlRows  = kExperts + 1;
constexpr int kScoreRows    = (kExperts + 4) / 4 * 4; // 260: the shared-gate row E is included
constexpr int kFirstMma     = 33;
constexpr int kMaxTokens    = 32;

int cuda_ordinal() {
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    return device;
}

CudaExecutionView execution_view() {
    cudaDeviceProp props{};
    CUDA_CHECK(cudaGetDeviceProperties(&props, cuda_ordinal()));
    return {nullptr, props.multiProcessorCount, Device::cuda(cuda_ordinal())};
}

Weight control_weight(void* data) {
    Weight result{};
    result.payload         = data;
    result.payload_bytes   = static_cast<std::uint64_t>(kControlRows) * kHidden * sizeof(std::uint16_t);
    result.qtype           = QType::BF16;
    result.qdata           = data;
    result.n               = kControlRows;
    result.k               = kHidden;
    result.layout          = QuantLayout::Contiguous;
    result.ndim            = 2;
    result.shape[0]        = kControlRows;
    result.shape[1]        = kHidden;
    result.padded_shape[0] = kControlRows;
    result.padded_shape[1] = kHidden;
    result.device          = Device::cuda(cuda_ordinal());
    return result;
}

std::uint16_t hashed_bf16(std::uint32_t hash) {
    hash ^= hash >> 16;
    hash *= 0x7feb352du;
    hash ^= hash >> 15;
    hash *= 0x846ca68bu;
    hash ^= hash >> 16;
    return static_cast<std::uint16_t>(((hash >> 23) & 1u) << 15 |
                                      ((120u + ((hash >> 24) & 7u)) << 7) |
                                      ((hash >> 16) & 0x7fu));
}

std::vector<std::uint16_t> make_control() {
    std::vector<std::uint16_t> result(static_cast<std::size_t>(kControlRows) * kHidden);
    for (int row = 0; row < kControlRows; ++row) {
        for (int column = 0; column < kHidden; ++column) {
            result[static_cast<std::size_t>(row) * kHidden + column] =
                hashed_bf16(static_cast<std::uint32_t>(row) * 0x9e3779b1u +
                            static_cast<std::uint32_t>(column) * 0x85ebca6bu);
        }
    }
    return result;
}

std::vector<std::uint16_t> make_input() {
    std::vector<std::uint16_t> result(static_cast<std::size_t>(kMaxTokens) * kHidden);
    for (int token = 0; token < kMaxTokens; ++token) {
        for (int column = 0; column < kHidden; ++column) {
            // Every token carries the same row so batch-shape invariance can be compared
            // position-by-position against the T=1 reference.
            result[static_cast<std::size_t>(token) * kHidden + column] =
                hashed_bf16(0x27d4eb2du +
                            static_cast<std::uint32_t>(column) * 0x165667b1u);
        }
    }
    return result;
}

float bf16_word(const std::vector<std::uint16_t>& values, std::size_t index) {
    return bf16_to_f32(values[index]);
}

// Host replay of router_token_tile<S, 1> followed by select_routes<S, true>: a four-element fmaf
// chain per thread, the lane-0 result of the shfl_down warp sum, four warp partials per partition
// added in order, then four partitions added in order. std::fmaf is the same single-rounded FP32
// operation as CUDA fmaf.
float token_tile_score(const std::vector<std::uint16_t>& control,
                       const std::vector<std::uint16_t>& input, int row, int token) {
    float total = 0.0F;
    for (int partition = 0; partition < 4; ++partition) {
        float warp_partials[4];
        for (int warp = 0; warp < 4; ++warp) {
            float lane_value[32];
            for (int lane = 0; lane < 32; ++lane) {
                const int tid = warp * 32 + lane;
                const int k   = partition * (kHidden / 4) + tid * 4;
                const std::size_t wb =
                    static_cast<std::size_t>(row) * kHidden + static_cast<std::size_t>(k);
                const std::size_t xb =
                    static_cast<std::size_t>(token) * kHidden + static_cast<std::size_t>(k);
                float sum = std::fmaf(bf16_word(control, wb), bf16_word(input, xb), 0.0F);
                sum       = std::fmaf(bf16_word(control, wb + 1), bf16_word(input, xb + 1), sum);
                sum       = std::fmaf(bf16_word(control, wb + 2), bf16_word(input, xb + 2), sum);
                sum       = std::fmaf(bf16_word(control, wb + 3), bf16_word(input, xb + 3), sum);
                lane_value[lane] = sum;
            }
            for (int offset = 16; offset > 0; offset >>= 1) {
                float next[32];
                for (int lane = 0; lane < 32; ++lane) {
                    next[lane] = lane_value[lane] +
                                 (lane + offset < 32 ? lane_value[lane + offset] : lane_value[lane]);
                }
                std::copy(std::begin(next), std::end(next), std::begin(lane_value));
            }
            warp_partials[warp] = lane_value[0];
        }
        float partition_sum = 0.0F;
        for (float value : warp_partials) { partition_sum += value; }
        total += partition_sum;
    }
    return total;
}

// Host replay of router_vector<S> at T=1: an eight-element fmaf chain per thread over 256 threads,
// the lane-0 shfl_down warp sum over eight warps, then warp_reduce_sum<8> (offsets 4, 2, 1).
float vector_score(const std::vector<std::uint16_t>& control,
                   const std::vector<std::uint16_t>& input, int row, int token) {
    float partials[8];
    for (int warp = 0; warp < 8; ++warp) {
        float lane_value[32];
        for (int lane = 0; lane < 32; ++lane) {
            const int tid = warp * 32 + lane;
            const int k   = tid * 8;
            const std::size_t wb =
                static_cast<std::size_t>(row) * kHidden + static_cast<std::size_t>(k);
            const std::size_t xb =
                static_cast<std::size_t>(token) * kHidden + static_cast<std::size_t>(k);
            float sum = std::fmaf(bf16_word(control, wb), bf16_word(input, xb), 0.0F);
            for (int j = 1; j < 8; ++j) {
                sum = std::fmaf(bf16_word(control, wb + j), bf16_word(input, xb + j), sum);
            }
            lane_value[lane] = sum;
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            float next[32];
            for (int lane = 0; lane < 32; ++lane) {
                next[lane] = lane_value[lane] +
                             (lane + offset < 32 ? lane_value[lane + offset] : lane_value[lane]);
            }
            std::copy(std::begin(next), std::end(next), std::begin(lane_value));
        }
        partials[warp] = lane_value[0];
    }
    for (int offset = 4; offset > 0; offset >>= 1) {
        float next[8];
        for (int lane = 0; lane < 8; ++lane) {
            next[lane] =
                partials[lane] + (lane + offset < 8 ? partials[lane + offset] : partials[lane]);
        }
        std::copy(std::begin(next), std::end(next), std::begin(partials));
    }
    return partials[0];
}

struct RouteResult {
    std::vector<std::uint8_t> ids;
    std::vector<std::uint8_t> coefficients;
    std::vector<std::uint8_t> shared;
};

std::vector<std::uint8_t> payload_bytes(const GuardedDeviceBuffer& buffer, std::size_t count) {
    std::vector<std::uint8_t> result(count);
    buffer.copy_to_host(result.data(), count);
    return result;
}

RouteResult run_fused(const Tensor& input, const Weight& control, const ops::RouteProfile& profile,
                      int tokens, void* workspace_data, std::size_t workspace_bytes) {
    GuardedDeviceBuffer ids(static_cast<std::size_t>(kTopK) * tokens * sizeof(std::int32_t));
    GuardedDeviceBuffer coefficients(static_cast<std::size_t>(kTopK) * tokens * sizeof(float));
    GuardedDeviceBuffer shared(static_cast<std::size_t>(tokens) * sizeof(float));
    ids.fill(0);
    coefficients.fill(0);
    shared.fill(0);
    Tensor route_ids(ids.data(), DType::I32, {kTopK, tokens});
    Tensor route_coefficients(coefficients.data(), DType::FP32, {kTopK, tokens});
    Tensor shared_coefficients(shared.data(), DType::FP32, {tokens});
    MemoryArena arena(MemorySpan{workspace_data, workspace_bytes, Device::cuda(cuda_ordinal())});
    ops::ExpertRoutes routes{route_ids, route_coefficients};
    ops::topk_softmax_route(input, profile, control, routes, shared_coefficients, arena,
                            execution_view());
    cuda_synchronize();
    return {payload_bytes(ids, ids.bytes()), payload_bytes(coefficients, coefficients.bytes()),
            payload_bytes(shared, shared.bytes())};
}

bool same_bits(const std::vector<std::uint8_t>& lhs, const std::vector<std::uint8_t>& rhs) {
    return lhs.size() == rhs.size() && std::memcmp(lhs.data(), rhs.data(), lhs.size()) == 0;
}

int run_router_bitwise() {
    if (route::select_h2048_e256_k8(1).algorithm != route::RouterAlgorithm::Vector) {
        std::cerr << "router plan: T=1 is not Vector\n";
        return 1;
    }
    for (int tokens = 2; tokens <= kMaxTokens; ++tokens) {
        if (route::select_h2048_e256_k8(tokens).algorithm != route::RouterAlgorithm::TokenTile) {
            std::cerr << "router plan: T=" << tokens << " is not TokenTile\n";
            return 1;
        }
    }
    if (route::select_h2048_e256_k8(kFirstMma).algorithm != route::RouterAlgorithm::Mma) {
        std::cerr << "router plan: T=" << kFirstMma << " is not Mma\n";
        return 1;
    }

    const std::vector<std::uint16_t> control_host = make_control();
    const std::vector<std::uint16_t> input_host   = make_input();
    GuardedDeviceBuffer control_device(control_host.size() * sizeof(std::uint16_t));
    control_device.copy_from_host(control_host.data(), control_device.bytes());
    GuardedDeviceBuffer input_device(input_host.size() * sizeof(std::uint16_t));
    input_device.copy_from_host(input_host.data(), input_device.bytes());
    const Weight control =
        control_weight(control_device.data());
    const ops::RouteProfile profile{kHidden, kExperts, kTopK};

    const std::size_t workspace_max =
        ops::topk_softmax_route_workspace_capacity_bytes(profile, 1, kMaxTokens);
    GuardedDeviceBuffer workspace(workspace_max);
    workspace.fill(0);
    int failures        = 0;
    RouteResult reference;
    for (int tokens = 1; tokens <= kMaxTokens; ++tokens) {
        Tensor input(input_device.data(), DType::BF16, {kHidden, tokens});
        const std::size_t workspace_bytes =
            ops::topk_softmax_route_workspace_capacity_bytes(profile, tokens, tokens);
        const RouteResult actual = run_fused(input, control, profile, tokens, workspace.data(),
                                             workspace_bytes);
        if (tokens == 1) { continue; } // T=1 Vector is an independent width contract.
        if (tokens == 2) {
            reference = actual;
            continue;
        }
        for (int token = 0; token < tokens; ++token) {
            const std::size_t id_offset =
                static_cast<std::size_t>(token) * kTopK * sizeof(std::int32_t);
            const std::size_t coef_offset =
                static_cast<std::size_t>(token) * kTopK * sizeof(float);
            if (std::memcmp(actual.ids.data() + id_offset, reference.ids.data(),
                            static_cast<std::size_t>(kTopK) * sizeof(std::int32_t)) != 0 ||
                std::memcmp(actual.coefficients.data() + coef_offset,
                            reference.coefficients.data(),
                            static_cast<std::size_t>(kTopK) * sizeof(float)) != 0 ||
                std::memcmp(actual.shared.data() + static_cast<std::size_t>(token) * sizeof(float),
                            reference.shared.data(), sizeof(float)) != 0) {
                std::cerr << "router bitwise: T=" << tokens << " token=" << token
                          << " differs from the T=2 TokenTile result\n";
                ++failures;
                break;
            }
        }
    }

    // Two-phase logits at T=1 must hold the same Vector score values and select the same routes.
    for (const int two_phase_tokens : {1}) {
        Tensor input(input_device.data(), DType::BF16, {kHidden, two_phase_tokens});
        const std::size_t logits_words =
            static_cast<std::size_t>(kScoreRows) * two_phase_tokens;
        GuardedDeviceBuffer logits(logits_words * sizeof(float));
        logits.fill(0);
        Tensor logits_tensor(logits.data(), DType::FP32, {kScoreRows, two_phase_tokens});
        ops::moe_router_logits(input, profile, control, logits_tensor, execution_view());
        cuda_synchronize();
        std::vector<float> logits_host(logits_words);
        logits.copy_to_host(logits_host.data(), logits.bytes());
        for (int token = 0; token < two_phase_tokens; ++token) {
            for (int row = 0; row < kControlRows; ++row) {
                const float expected = vector_score(control_host, input_host, row, token);
                std::uint32_t actual_bits = 0, expected_bits = 0;
                const float actual_value =
                    logits_host[static_cast<std::size_t>(token) * kScoreRows + row];
                std::memcpy(&actual_bits, &actual_value, sizeof(float));
                std::memcpy(&expected_bits, &expected, sizeof(float));
                if (actual_bits != expected_bits) {
                    std::cerr << "two-phase logits: T=" << two_phase_tokens
                              << " token=" << token << " row=" << row << " bits=0x"
                              << std::hex << actual_bits << " expected=0x" << expected_bits
                              << std::dec << '\n';
                    ++failures;
                    break;
                }
            }
        }

        GuardedDeviceBuffer ids2(
            static_cast<std::size_t>(kTopK) * two_phase_tokens * sizeof(std::int32_t));
        GuardedDeviceBuffer coefficients2(
            static_cast<std::size_t>(kTopK) * two_phase_tokens * sizeof(float));
        GuardedDeviceBuffer shared2(static_cast<std::size_t>(two_phase_tokens) * sizeof(float));
        ids2.fill(0);
        coefficients2.fill(0);
        shared2.fill(0);
        Tensor ids2_tensor(ids2.data(), DType::I32, {kTopK, two_phase_tokens});
        Tensor coefficients2_tensor(coefficients2.data(), DType::FP32,
                                    {kTopK, two_phase_tokens});
        Tensor shared2_tensor(shared2.data(), DType::FP32, {two_phase_tokens});
        ops::ExpertRoutes routes2{ids2_tensor, coefficients2_tensor};
        ops::moe_route_select_from_logits(logits_tensor, profile, routes2, shared2_tensor,
                                          execution_view());
        cuda_synchronize();
        const std::size_t workspace_bytes =
            ops::topk_softmax_route_workspace_capacity_bytes(profile, two_phase_tokens,
                                                            two_phase_tokens);
        const RouteResult fused = run_fused(input, control, profile, two_phase_tokens,
                                            workspace.data(), workspace_bytes);
        if (!same_bits(payload_bytes(ids2, ids2.bytes()), fused.ids) ||
            !same_bits(payload_bytes(coefficients2, coefficients2.bytes()),
                       fused.coefficients) ||
            !same_bits(payload_bytes(shared2, shared2.bytes()), fused.shared)) {
            std::cerr << "two-phase logits: T=" << two_phase_tokens
                      << " selection differs from the fused Vector route\n";
            ++failures;
        }
    }
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    try {
        const int failures = run_router_bitwise();
        std::cout << (failures == 0 ? "OK" : "FAIL") << " topk_softmax_route bitwise\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "topk_softmax_route bitwise: " << error.what() << '\n';
        return 1;
    }
}
