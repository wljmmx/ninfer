#include "core/weight.h"
#include "ninfer/ops/attn_input_proj.h"
#include "ninfer/ops/w4a8.h"
#include "ninfer/ops/weight_input.h"

#include "core/device.h"
#include "core/decode_graph.h"
#include "ops/attn_input_proj/q8/q8_attn_input_kernels.h"
#include "ops/direct_bf16_weight.h"
#include "ops/input_projection_test_common.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <optional>
#include <iostream>
#include <span>
#include <string>
#include <thread>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;
using namespace ninfer::test::direct_bf16_weight;
using namespace ninfer::test::input_projection;

// The test executable links ninfer_ops/ninfer_core without the text-architecture library that owns
// this diagnostic probe; provide the core-only link stub so unrelated decode_graph symbols resolve.
extern "C" void ninfer_layer_gpu_report() {}

namespace {

// This criterion belongs to the complete A16 attention-input-projection Op.
constexpr ReductionCriterion kAttnInputProjA16Tolerance{2.9e-3, 4.0e-3, 4.5e-3};
// FP8 A16 reuses the qualified Linear decode arithmetic profile rather than the other A16
// attention-input implementations' reduction profile.
constexpr ReductionCriterion kFp8AttnInputProjA16Tolerance{1.0 / 256.0, 1.0 / 256.0, 2.0 / 256.0};
constexpr ReductionCriterion kAttnInputProjA8Tolerance{0.04, 1.0 / 256.0, 0.06};
constexpr ReductionCriterion kAttnInputProjA4Tolerance{0.16, 1.0 / 256.0, 0.16};
// Retain the original seven grid points while stabilizing the distribution-level A4 criterion.
constexpr std::int32_t kA4SampleRows = 31;

int verify_output(std::string_view label, const GuardedBf16Tensor& output,
                  const quantized_weight::PackedWeight& weight, std::int32_t weight_row_offset,
                  std::int32_t output_rows, const std::vector<float>& activation,
                  std::int32_t hidden, std::int32_t tokens,
                  const ReductionCriterion& criterion = kAttnInputProjA16Tolerance,
                  std::int32_t sample_count           = 7) {
    int failures = output.verify_guards(label);
    failures += output.verify_fully_written(label);
    const std::vector<double> actual =
        gather_rows(output.values(), output_rows, 0, output_rows, tokens, sample_count);
    const std::vector<double> expected = projection_oracle(
        weight, weight_row_offset, output_rows, activation, hidden, tokens, sample_count);
    failures += compare(label, actual, expected, criterion);
    return failures;
}

WeightParent physical_parent(const Weight& weight) {
    const std::array<std::uint64_t, 2> shape{static_cast<std::uint64_t>(weight.n),
                                             static_cast<std::uint64_t>(weight.k)};
    return {weight_geometry(weight.qtype, weight.layout, shape),
            static_cast<const std::byte*>(weight.payload), weight.weight_scale_divisor};
}

WeightView rows(const WeightParent& parent, std::uint64_t begin, std::uint64_t count) {
    const auto k = parent.geometry.shape[1];
    return {{count, k}, {{&parent, begin * k, (begin + count) * k}}};
}

int run_target_projection_case(DevicePackedWeight& parent, DevicePackedWeight* gate_value,
                               int tokens, ops::LinearPolicy policy, bool replay = false) {
    constexpr int hidden = 5120, qrows = 6144, kvrows = 1024;
    const bool dual      = gate_value != nullptr;
    auto activation      = make_bf16_activation(hidden, tokens, 101U + tokens);
    auto activation_bits = bf16_bits(activation);
    DeviceBuffer input   = to_device(activation_bits);
    GuardedBf16Tensor query(qrows, tokens), gate(qrows, tokens), key(kvrows, tokens),
        value(kvrows, tokens);
    Tensor x(input.p, DType::BF16, {hidden, tokens}), q = query.tensor(), g = gate.tensor(),
                                                      k = key.tensor(), v = value.tensor();
    DeviceContext device;
    const auto first    = physical_parent(parent.view());
    const auto second   = gate_value ? physical_parent(gate_value->view()) : first;
    const auto q_weight = rows(first, 0, qrows), k_weight = rows(first, qrows, kvrows);
    const auto g_weight = rows(dual ? second : first, dual ? 0 : 7168, qrows);
    const auto v_weight = rows(dual ? second : first, dual ? 6144 : 13312, kvrows);
    const auto prepared = ops::prepare_attn_input_proj_weights(
        {q_weight, policy}, {k_weight, policy}, {g_weight, policy}, {v_weight, policy});
    // The paired route takes its transient scratch from the caller workspace; the single-parent
    // route still resolves its own. Both sizes come from the same resolvers production uses.
    const auto capacity = [&] {
        if (const auto* pair = std::get_if<ops::PairedProjectionWeights>(&prepared)) {
            return ops::w4a8_attn_input_workspace_capacity_bytes(pair->first.n, pair->second.n,
                                                                 pair->first.k, tokens, tokens);
        }
        return ops::attn_input_proj_workspace_capacity_bytes(QType::FP8_E4M3FN_ROW_BF16, 14336,
                                                             hidden, policy, tokens, tokens);
    }();
    GuardedDeviceBuffer scratch(std::max<std::size_t>(capacity, 1));
    DeviceArena workspace(DeviceSpan{scratch.data(), std::max<std::size_t>(capacity, 1)});
    const auto launch = [&] {
        if (const auto* pair = std::get_if<ops::PairedProjectionWeights>(&prepared)) {
            ops::attn_input_proj(x, pair->first, pair->second, q, g, k, v, policy, workspace,
                                 device.stream);
        } else {
            const auto& single = std::get<ops::SingleProjectionWeight>(prepared);
            ops::attn_input_proj(x, single.weight, q, g, k, v, single.policy, workspace,
                                 device.stream);
        }
    };
    DecodeGraphDefinition definition;
    DecodeGraphExecutable graph;
    cuda_synchronize();
    if (replay) {
        definition.capture(device.stream, launch);
        graph.instantiate(definition);
    }
    int failures = 0;
    for (int phase = 0; phase < (replay ? 2 : 1); ++phase) {
        if (phase) {
            for (auto& v : activation) v = -v;
            activation_bits = bf16_bits(activation);
            input.copy_from_host(activation_bits.data(), input.bytes);
        }
        scratch.fill(phase ? 0xa5 : 0x5a);
        cuda_synchronize();
        for (Tensor* out : {&q, &g, &k, &v})
            CUDA_CHECK(cudaMemsetAsync(out->data, 0xff, std::size_t(out->ne[0]) * tokens * 2,
                                       device.stream));
        if (replay)
            graph.launch(device.stream);
        else
            launch();
        cuda_synchronize(device.stream);
        const bool a8 =
            policy == ops::LinearPolicy::AllowA8 || policy == ops::LinearPolicy::AllowA4;
        const auto criterion     = dual ? kAttnInputProjA16Tolerance
                                   : a8 ? kAttnInputProjA8Tolerance
                                        : kFp8AttnInputProjA16Tolerance;
        const int sample_count   = (a8 || replay) ? 31 : 7;
        const std::string suffix = std::string(dual ? " Q4/Q5" : " FP8") +
                                   (a8 ? " allow-a8" : " a16") + " T=" + std::to_string(tokens) +
                                   " phase=" + std::to_string(phase);
        failures += verify_output("attn q" + suffix, query, parent.host, 0, qrows, activation,
                                  hidden, tokens, criterion, sample_count);
        failures += verify_output("attn k" + suffix, key, parent.host, qrows, kvrows, activation,
                                  hidden, tokens, criterion, sample_count);
        failures += verify_output("attn gate" + suffix, gate, dual ? gate_value->host : parent.host,
                                  dual ? 0 : 7168, qrows, activation, hidden, tokens, criterion,
                                  sample_count);
        failures += verify_output("attn value" + suffix, value,
                                  dual ? gate_value->host : parent.host, dual ? 6144 : 13312,
                                  kvrows, activation, hidden, tokens, criterion, sample_count);
        failures += verify_preserved("attn input" + suffix, input, activation_bits);
        failures += scratch.verify_guards(suffix);
        if (workspace.used() != 0 || workspace.peak_used() > capacity) {
            std::cerr << "attention projection workspace exceeds query or leaks a scope\n";
            ++failures;
        }
    }
    failures += parent.verify_preserved("attn parent");
    if (dual) failures += gate_value->verify_preserved("attn gate/value");
    return failures;
}

int run_q4_q5() {
    constexpr std::int32_t kHidden = 5120;
    constexpr std::int32_t kParent = 7168;
    DevicePackedWeight query_key(
        quantized_weight::make_patterned_weight(QType::Q4_G64_FP16, kParent, kHidden, 103U));
    DevicePackedWeight gate_value(
        quantized_weight::make_patterned_weight(QType::Q5_G64_FP16, kParent, kHidden, 107U));

    int failures = 0;
    for (int t = 1; t <= 128; ++t)
        failures +=
            run_target_projection_case(query_key, &gate_value, t, ops::LinearPolicy::A16Only);
    for (int t : {129, 191, 192, 193, 256, 257, 287, 288, 289, 383, 384, 385, 512, 513, 1024, 1025})
        failures +=
            run_target_projection_case(query_key, &gate_value, t, ops::LinearPolicy::A16Only);
    // The replayed set covers the Q5 split4 band's new counts (7 and 9) next to the ones already
    // there, so the instances this change re-routes are replayed with a re-poisoned output and a
    // changed activation at the captured address.
    for (int t : {1, 7, 8, 9, 12, 13, 16, 32, 63, 64, 65, 96, 104, 105, 127, 128, 129, 192, 193})
        failures +=
            run_target_projection_case(query_key, &gate_value, t, ops::LinearPolicy::A16Only, true);
    return failures;
}

std::vector<double> bf16_attention_oracle(const HostWeight& weight,
                                          std::span<const float> activation) {
    std::vector<double> result(static_cast<std::size_t>(weight.n));
    const unsigned available   = std::max(1U, std::thread::hardware_concurrency());
    const std::int32_t threads = std::min(weight.n, static_cast<std::int32_t>(available));
    std::vector<std::thread> workers;
    workers.reserve(static_cast<std::size_t>(threads));
    for (std::int32_t thread = 0; thread < threads; ++thread) {
        const std::int32_t begin =
            static_cast<std::int32_t>((static_cast<std::int64_t>(weight.n) * thread) / threads);
        const std::int32_t end = static_cast<std::int32_t>(
            (static_cast<std::int64_t>(weight.n) * (thread + 1)) / threads);
        workers.emplace_back([&, begin, end] {
            for (std::int32_t row = begin; row < end; ++row) {
                result[static_cast<std::size_t>(row)] = dot_fp64(weight, row, activation);
            }
        });
    }
    for (std::thread& worker : workers) { worker.join(); }
    return result;
}

int verify_direct_output(std::string_view label, const GuardedBf16Tensor& output,
                         std::span<const double> expected) {
    int failures = output.verify_guards(label);
    failures += output.verify_fully_written(label);
    failures +=
        compare(label, output.values(), std::vector<double>(expected.begin(), expected.end()),
                kAttnInputProjA16Tolerance);
    return failures;
}

std::vector<std::int32_t> sampled_tokens(std::int32_t tokens) {
    if (tokens <= 32) {
        std::vector<std::int32_t> result(static_cast<std::size_t>(tokens));
        for (std::int32_t token = 0; token < tokens; ++token) {
            result[static_cast<std::size_t>(token)] = token;
        }
        return result;
    }
    std::vector<std::int32_t> result{0, 1, tokens / 2, tokens - 2, tokens - 1};
    std::sort(result.begin(), result.end());
    result.erase(std::unique(result.begin(), result.end()), result.end());
    return result;
}

int verify_direct_output_sampled(std::string_view label, const GuardedBf16Tensor& output,
                                 const HostWeight& weight, std::int32_t parent_row_offset,
                                 std::int32_t output_rows, const std::vector<float>& activation,
                                 std::int32_t hidden, std::int32_t tokens) {
    int failures = output.verify_guards(label);
    failures += output.verify_fully_written(label);
    const std::vector<std::int32_t> rows          = sampled_rows(output_rows);
    const std::vector<std::int32_t> token_samples = sampled_tokens(tokens);
    const std::vector<double> values              = output.values();
    std::vector<double> actual;
    std::vector<double> expected;
    actual.reserve(rows.size() * token_samples.size());
    expected.reserve(actual.capacity());
    for (const std::int32_t local_row : rows) {
        for (const std::int32_t token : token_samples) {
            actual.push_back(values[static_cast<std::size_t>(token) * output_rows + local_row]);
            expected.push_back(dot_fp64(
                weight, parent_row_offset + local_row,
                std::span<const float>(activation.data() + static_cast<std::size_t>(token) * hidden,
                                       hidden)));
        }
    }
    failures += compare(label, actual, expected, kAttnInputProjA16Tolerance);
    return failures;
}

int run_bf16_target_case(DeviceWeight& parent, std::int32_t tokens, bool replay = false) {
    constexpr std::int32_t kHidden     = 5120;
    constexpr std::int32_t kQRows      = 6144;
    constexpr std::int32_t kKvRows     = 1024;
    constexpr std::int32_t kParentRows = 14336;
    std::vector<float> activation      = make_bf16_activation(kHidden, tokens, 317U + tokens);
    std::vector<std::uint16_t> activation_bits = bf16_bits(activation);
    DeviceBuffer device_activation             = to_device(activation_bits);

    GuardedBf16Tensor query(kQRows, tokens);
    GuardedBf16Tensor gate(kQRows, tokens);
    GuardedBf16Tensor key(kKvRows, tokens);
    GuardedBf16Tensor value(kKvRows, tokens);
    Tensor x(device_activation.p, DType::BF16, {kHidden, tokens});
    Tensor q = query.tensor();
    Tensor g = gate.tensor();
    Tensor k = key.tensor();
    Tensor v = value.tensor();
    DeviceContext context;
    // The fixture poisons outputs on the default stream; order it before the nonblocking stream.
    cuda_synchronize();
    const auto launch = [&] { ops::attn_input_proj(x, parent.view(), q, g, k, v, context.stream); };
    DecodeGraphDefinition definition;
    DecodeGraphExecutable graph;
    if (replay) {
        definition.capture(context.stream, launch);
        graph.instantiate(definition);
        graph.launch(context.stream);
        cuda_synchronize(context.stream);
        for (auto& value : activation) value = -value;
        activation_bits = bf16_bits(activation);
        device_activation.copy_from_host(activation_bits.data(), device_activation.bytes);
        query.repaint(context.stream);
        gate.repaint(context.stream);
        key.repaint(context.stream);
        value.repaint(context.stream);
        graph.launch(context.stream);
    } else {
        launch();
    }
    cuda_synchronize(context.stream);

    constexpr std::int32_t kKeyBegin   = kQRows;
    constexpr std::int32_t kGateBegin  = kKeyBegin + kKvRows;
    constexpr std::int32_t kValueBegin = kGateBegin + kQRows;
    const std::string suffix =
        " BF16 A16 T=" + std::to_string(tokens) + (replay ? " graph" : " eager");
    int failures = 0;
    if (tokens == 1) {
        const std::vector<double> expected = bf16_attention_oracle(parent.host, activation);
        failures += verify_direct_output(
            "attn q" + suffix, query,
            std::span<const double>(expected.data(), static_cast<std::size_t>(kQRows)));
        failures +=
            verify_direct_output("attn k" + suffix, key,
                                 std::span<const double>(expected.data() + kKeyBegin,
                                                         static_cast<std::size_t>(kKvRows)));
        failures += verify_direct_output("attn gate" + suffix, gate,
                                         std::span<const double>(expected.data() + kGateBegin,
                                                                 static_cast<std::size_t>(kQRows)));
        failures +=
            verify_direct_output("attn value" + suffix, value,
                                 std::span<const double>(expected.data() + kValueBegin,
                                                         static_cast<std::size_t>(kKvRows)));
    } else {
        failures += verify_direct_output_sampled("attn q" + suffix, query, parent.host, 0, kQRows,
                                                 activation, kHidden, tokens);
        failures += verify_direct_output_sampled("attn k" + suffix, key, parent.host, kKeyBegin,
                                                 kKvRows, activation, kHidden, tokens);
        failures += verify_direct_output_sampled("attn gate" + suffix, gate, parent.host,
                                                 kGateBegin, kQRows, activation, kHidden, tokens);
        failures += verify_direct_output_sampled("attn value" + suffix, value, parent.host,
                                                 kValueBegin, kKvRows, activation, kHidden, tokens);
    }
    failures += verify_preserved("attn x" + suffix, device_activation, activation_bits);
    failures += parent.verify_preserved("attn parent" + suffix);
    return failures;
}

int run_bf16_target() {
    constexpr std::int32_t kHidden     = 5120;
    constexpr std::int32_t kParentRows = 14336;
    DeviceWeight parent(make_patterned(kParentRows, kHidden, 313U));
    int failures = 0;
    if (ops::attn_input_proj_workspace_capacity_bytes(QType::BF16, kParentRows, kHidden,
                                                      ops::LinearPolicy::A16Only, 1, 1024) != 0) {
        std::cerr << "BF16 attention input workspace interval is not zero-capacity\n";
        ++failures;
    }
    for (const std::int32_t tokens :
         {1,  2,  3,  4,  5,  6,  7,  8,  9,  10,  11,  12,  13,  15,  16,  17,  31,  32,  33,
          34, 63, 64, 65, 66, 95, 96, 97, 98, 127, 128, 129, 130, 191, 192, 193, 194, 1024}) {
        failures += run_bf16_target_case(parent, tokens);
    }
    for (const std::int32_t tokens : {4, 5, 16, 17, 32, 33, 64, 65, 96, 97, 128, 129, 192, 193})
        failures += run_bf16_target_case(parent, tokens, true);
    return failures;
}

int run_nvfp4_target_case(DevicePackedWeight& parent, std::int32_t tokens,
                          ops::LinearPolicy policy = ops::LinearPolicy::A16Only,
                          bool omit_divisors       = false) {
    constexpr std::int32_t kHidden = 5120;
    constexpr std::int32_t kQRows  = 6144;
    constexpr std::int32_t kKvRows = 1024;
    const std::vector<float> activation =
        make_bf16_activation(kHidden, tokens, 337U + static_cast<std::uint32_t>(tokens));
    const std::vector<std::uint16_t> activation_bits = bf16_bits(activation);
    DeviceBuffer device_activation                   = to_device(activation_bits);

    GuardedBf16Tensor query(kQRows, tokens);
    GuardedBf16Tensor gate(kQRows, tokens);
    GuardedBf16Tensor key(kKvRows, tokens);
    GuardedBf16Tensor value(kKvRows, tokens);
    Tensor x(device_activation.p, DType::BF16, {kHidden, tokens});
    Tensor q                   = query.tensor();
    Tensor g                   = gate.tensor();
    Tensor k                   = key.tensor();
    Tensor v                   = value.tensor();
    const std::size_t capacity = ops::attn_input_proj_workspace_capacity_bytes(
        QType::NVFP4, 14336, kHidden, policy, tokens, tokens);
    DeviceArena workspace(std::max<std::size_t>(capacity, 256));
    const auto physical = physical_parent(parent.view());
    const auto qw = rows(physical, 0, 6144), kw = rows(physical, 6144, 1024);
    const auto gw = rows(physical, 7168, 6144), vw = rows(physical, 13312, 1024);
    const auto divisor      = parent.view().input_scale_divisor;
    const float unused_step = ops::allows_a4(policy) ? 0.0F : 1.0F;
    const auto auxiliary    = [&](int index) -> std::optional<float> {
        return omit_divisors ? std::nullopt : std::optional(divisor + index * unused_step);
    };
    const auto prepared =
        std::get<ops::SingleProjectionWeight>(ops::prepare_attn_input_proj_weights(
            {qw, policy, auxiliary(0)}, {kw, policy, auxiliary(1)}, {gw, policy, auxiliary(2)},
            {vw, policy, auxiliary(3)}));
    if (policy == ops::LinearPolicy::AllowA8) {
        const auto mixed =
            std::get<ops::SingleProjectionWeight>(ops::prepare_attn_input_proj_weights(
                {qw, ops::LinearPolicy::AllowA4, divisor}, {kw, policy, divisor + 1},
                {gw, policy, divisor + 2}, {vw, policy, divisor + 3}));
        if (mixed.policy != ops::LinearPolicy::AllowA8) {
            throw std::runtime_error(
                "NVFP4 combined Use lost its activation permission intersection");
        }
    }
    ops::attn_input_proj(x, prepared.weight, q, g, k, v, prepared.policy, workspace, nullptr);
    cuda_synchronize();

    constexpr std::int32_t kKeyBegin   = kQRows;
    constexpr std::int32_t kGateBegin  = kKeyBegin + kKvRows;
    constexpr std::int32_t kValueBegin = kGateBegin + kQRows;
    int failures                       = 0;
    const bool a4                      = policy == ops::LinearPolicy::AllowA4;
    const ReductionCriterion& criterion =
        a4 ? kAttnInputProjA4Tolerance : kAttnInputProjA16Tolerance;
    const std::int32_t sample_count = a4 ? kA4SampleRows : 7;
    const std::string suffix =
        std::string(" NVFP4 ") + (a4 ? "A4" : "A16") + " T=" + std::to_string(tokens);
    failures += verify_output("attn q" + suffix, query, parent.host, 0, kQRows, activation, kHidden,
                              tokens, criterion, sample_count);
    failures += verify_output("attn k" + suffix, key, parent.host, kKeyBegin, kKvRows, activation,
                              kHidden, tokens, criterion, sample_count);
    failures += verify_output("attn gate" + suffix, gate, parent.host, kGateBegin, kQRows,
                              activation, kHidden, tokens, criterion, sample_count);
    failures += verify_output("attn value" + suffix, value, parent.host, kValueBegin, kKvRows,
                              activation, kHidden, tokens, criterion, sample_count);
    failures += verify_preserved("attn x" + suffix, device_activation, activation_bits);
    failures += parent.verify_preserved("attn parent" + suffix);
    return failures;
}

int run_nvfp4_target() {
#if !defined(NINFER_ENABLE_NVFP4)
    // NVFP4 kernels exist only in Blackwell (sm_120a) builds; the sm_89 dispatch rejects
    // NVFP4 weights, so skip the case instead of letting it throw out of main().
    std::cout << "SKIP: nvfp4 attention target (sm_89 build)\n";
    return 0;
#endif
    constexpr std::int32_t kHidden     = 5120;
    constexpr std::int32_t kParentRows = 14336;
    quantized_weight::PatternedWeightOptions options;
    options.weight_scale_divisor = 0.125F;
    options.input_scale_divisor  = 3.5F;
    DevicePackedWeight parent(
        quantized_weight::make_patterned_weight(QType::NVFP4, kParentRows, kHidden, 331U, options));

    int failures = 0;
    for (const std::int32_t tokens : {1, 2, 4, 8, 16, 20, 32, 33}) {
        failures += run_nvfp4_target_case(parent, tokens, ops::LinearPolicy::A16Only, tokens == 1);
    }
    failures += run_nvfp4_target_case(parent, 4, ops::LinearPolicy::AllowA8);
    failures += run_nvfp4_target_case(parent, 4, ops::LinearPolicy::AllowA8, true);
    failures += run_nvfp4_target_case(parent, 4, ops::LinearPolicy::AllowA4);
    failures += run_nvfp4_target_case(parent, 17, ops::LinearPolicy::AllowA4);
    // 1023, 1024 and 1025 straddle this route's floor. 1024 was the narrowest width it
    // took before; 1025 is the first ragged one it takes now, and its last M tile holds a
    // single real token, which is the emptiest grid this route ever runs.
    failures += run_nvfp4_target_case(parent, 1023, ops::LinearPolicy::AllowA4);
    failures += run_nvfp4_target_case(parent, 1024, ops::LinearPolicy::AllowA4);
    failures += run_nvfp4_target_case(parent, 1025, ops::LinearPolicy::AllowA4);
    return failures;
}

int run_fp8_target() {
    constexpr std::int32_t kHidden = 5120;
    constexpr std::int32_t kRows   = 14336;
    DevicePackedWeight parent(
        quantized_weight::make_patterned_weight(QType::FP8_E4M3FN_ROW_BF16, kRows, kHidden, 349U));

    int failures = 0;
    for (auto policy : {ops::LinearPolicy::A16Only, ops::LinearPolicy::AllowA8}) {
        std::size_t peak = 0;
        for (int t = 1; t <= 128; ++t) {
            peak = std::max(peak, ops::attn_input_proj_workspace_capacity_bytes(
                                      QType::FP8_E4M3FN_ROW_BF16, kRows, kHidden, policy, t, t));
            failures += run_target_projection_case(parent, nullptr, t, policy);
        }
        const auto interval = ops::attn_input_proj_workspace_capacity_bytes(
            QType::FP8_E4M3FN_ROW_BF16, kRows, kHidden, policy, 1, 128);
        if (interval != peak || (policy == ops::LinearPolicy::A16Only && interval != 0)) {
            std::cerr << "FP8 attention projection workspace interval mismatch\n";
            ++failures;
        }
        for (int t :
             {129, 191, 192, 193, 256, 257, 287, 288, 289, 383, 384, 385, 512, 513, 1024, 1025})
            failures += run_target_projection_case(parent, nullptr, t, policy);
        for (int t : {1,   4,   8,   16,  17,  32,  33,  64,  65,  96,  97,
                      128, 129, 192, 193, 288, 289, 385, 512, 513, 1025})
            failures += run_target_projection_case(parent, nullptr, t, policy, true);
    }
    return failures;
}

int run_q8_target_case(DevicePackedWeight& parent, std::int32_t tokens) {
    constexpr std::int32_t kHidden      = 2048;
    constexpr std::int32_t kQRows       = 4096;
    constexpr std::int32_t kKvRows      = 512;
    const std::vector<float> activation = make_bf16_activation(kHidden, tokens, 201U + tokens);
    const std::vector<std::uint16_t> activation_bits = bf16_bits(activation);
    DeviceBuffer device_activation                   = to_device(activation_bits);

    GuardedBf16Tensor query(kQRows, tokens);
    GuardedBf16Tensor gate(kQRows, tokens);
    GuardedBf16Tensor key(kKvRows, tokens);
    GuardedBf16Tensor value(kKvRows, tokens);
    Tensor x(device_activation.p, DType::BF16, {kHidden, tokens});
    Tensor q = query.tensor();
    Tensor g = gate.tensor();
    Tensor k = key.tensor();
    Tensor v = value.tensor();
    ops::attn_input_proj(x, parent.view(), q, g, k, v, nullptr);
    cuda_synchronize();

    const std::string suffix = " Q8 target A16 T=" + std::to_string(tokens);
    int failures             = 0;
    failures += verify_output("attn q" + suffix, query, parent.host, 0, kQRows, activation, kHidden,
                              tokens);
    failures += verify_output("attn k" + suffix, key, parent.host, kQRows, kKvRows, activation,
                              kHidden, tokens);
    failures += verify_output("attn gate" + suffix, gate, parent.host, kQRows + kKvRows, kQRows,
                              activation, kHidden, tokens);
    failures += verify_output("attn value" + suffix, value, parent.host, 2 * kQRows + kKvRows,
                              kKvRows, activation, kHidden, tokens);
    failures += verify_preserved("attn x" + suffix, device_activation, activation_bits);
    failures += parent.verify_preserved("attn parent weight" + suffix);
    return failures;
}

// T-route invariance (bitwise): the projection of one fixed activation column must be
// bit-identical whether that column is evaluated alone (T=1) or beside other token columns.
// Two routes that only agree within the numerical oracle tolerance still fail this check.
struct Q8TargetRouteMismatch {
    std::array<std::int64_t, 4> count{}; // q, k, gate, v
    std::int32_t first_slot  = -1;
    std::int32_t first_row = -1;
    std::int32_t first_token = -1;
    std::uint16_t actual = 0;
    std::uint16_t expected = 0;
};

Q8TargetRouteMismatch q8_target_route_mismatch(
    DevicePackedWeight& parent, const std::vector<std::uint16_t>& column_bits,
    const std::array<std::vector<std::uint16_t>, 4>& reference, std::int32_t tokens) {
    constexpr std::int32_t kHidden = 2048, kQRows = 4096, kKvRows = 512;
    std::vector<std::uint16_t> activation_bits(static_cast<std::size_t>(tokens) * kHidden);
    for (std::int32_t token = 0; token < tokens; ++token)
        std::copy(column_bits.begin(), column_bits.end(),
                  activation_bits.begin() + static_cast<std::size_t>(token) * kHidden);
    DeviceBuffer device_activation = to_device(activation_bits);
    GuardedBf16Tensor query(kQRows, tokens), gate(kQRows, tokens), key(kKvRows, tokens),
        value(kKvRows, tokens);
    Tensor x(device_activation.p, DType::BF16, {kHidden, tokens});
    Tensor q = query.tensor(), g = gate.tensor(), k = key.tensor(), v = value.tensor();
    ops::attn_input_proj(x, parent.view(), q, g, k, v, nullptr);
    cuda_synchronize();

    const std::vector<std::uint16_t> q_bits = query.bits(), gate_bits = gate.bits(),
                                     k_bits = key.bits(), value_bits = value.bits();
    Q8TargetRouteMismatch result;
    const auto note = [&](int slot, std::int32_t row, std::int32_t token, std::uint16_t actual,
                          std::uint16_t expected) {
        ++result.count[slot];
        if (result.first_slot < 0) {
            result.first_slot  = slot;
            result.first_row   = row;
            result.first_token = token;
            result.actual      = actual;
            result.expected    = expected;
        }
    };
    for (std::int32_t token = 0; token < tokens; ++token) {
        for (std::int32_t row = 0; row < kQRows; ++row) {
            const std::size_t index = static_cast<std::size_t>(token) * kQRows + row;
            if (q_bits[index] != reference[0][row])
                note(0, row, token, q_bits[index], reference[0][row]);
            if (gate_bits[index] != reference[2][row])
                note(2, row, token, gate_bits[index], reference[2][row]);
        }
        for (std::int32_t row = 0; row < kKvRows; ++row) {
            const std::size_t index = static_cast<std::size_t>(token) * kKvRows + row;
            if (k_bits[index] != reference[1][row])
                note(1, row, token, k_bits[index], reference[1][row]);
            if (value_bits[index] != reference[3][row])
                note(3, row, token, value_bits[index], reference[3][row]);
        }
    }
    return result;
}

// Runs the fixed-column route sweep. Only the P0 band T=1..64 is a failure; the wider T
// buckets are reported so a later unification can see its remaining starting point.
std::vector<std::uint16_t> q8_route_stress_column_bits() {
    constexpr std::int32_t kHidden = 2048;
    std::vector<float> values(kHidden);
    fill_uniform(values, 977U, -1.0F, 1.0F);
    // BF16 values whose exponents span 12 binary decades make the FP32 partial-sum rounding of
    // the GEMV and split-K reduction orders differ. With the default tiny activation the two
    // orders round to identical BF16 on the patterned fixture, which hides the route difference.
    for (std::int32_t i = 0; i < kHidden; ++i) values[i] = std::ldexp(values[i], -((i * 7) % 13));
    round_to_bf16(values);
    return bf16_bits(values);
}

std::array<std::vector<std::uint16_t>, 4> q8_gemv_decode_bits(DevicePackedWeight& parent,
                                                              const std::vector<std::uint16_t>& column_bits) {
    constexpr std::int32_t kHidden = 2048;
    DeviceBuffer activation = to_device(column_bits);
    GuardedBf16Tensor query(4096, 1), gate(4096, 1), key(512, 1), value(512, 1);
    Tensor x(activation.p, DType::BF16, {kHidden, 1});
    Tensor q = query.tensor(), g = gate.tensor(), k = key.tensor(), v = value.tensor();
    ninfer::ops::detail::q8_attn_input_decode_launch(x, parent.view(), q, g, k, v, nullptr);
    cuda_synchronize();
    return {query.bits(), key.bits(), gate.bits(), value.bits()};
}

int run_q8_target_t_route_sweep(const std::vector<std::int32_t>& tokens, bool verbose,
                                bool stress = false, std::uint32_t column_seed = 40U) {
    constexpr std::int32_t kHidden = 2048, kRows = 9216;
    DevicePackedWeight parent(
        quantized_weight::make_patterned_weight(QType::Q8_G32_FP16, kRows, kHidden, 211U));
    // Seed 40 is one activation column that separates the legacy T=1 GEMV route from the
    // canonical sliced-K MMA in BF16 (found by --q8-route-seed-search); the default op fixture
    // seed 201 rounds identically under both reduction orders and cannot catch the route switch.
    const std::vector<float> column = make_bf16_activation(kHidden, 1, column_seed);
    const std::vector<std::uint16_t> column_bits =
        stress ? q8_route_stress_column_bits() : bf16_bits(column);
    std::array<std::vector<std::uint16_t>, 4> reference;
    int failures = 0;
    for (const std::int32_t tokens : tokens) {
        if (tokens == 1) {
            GuardedBf16Tensor query(4096, 1), gate(4096, 1), key(512, 1), value(512, 1);
            DeviceBuffer device_activation = to_device(column_bits);
            Tensor x(device_activation.p, DType::BF16, {kHidden, 1});
            Tensor q = query.tensor(), g = gate.tensor(), k = key.tensor(), v = value.tensor();
            ops::attn_input_proj(x, parent.view(), q, g, k, v, nullptr);
            cuda_synchronize();
            reference = {query.bits(), key.bits(), gate.bits(), value.bits()};
            if (verbose) std::cout << "Q8 route T=  1 reference (P0)\n";
            continue;
        }
        const Q8TargetRouteMismatch mismatch =
            q8_target_route_mismatch(parent, column_bits, reference, tokens);
        const bool differs = mismatch.count[0] + mismatch.count[1] + mismatch.count[2] +
                                 mismatch.count[3] !=
                             0;
        const bool p0 = tokens >= 1 && tokens <= 64;
        if (differs && p0) ++failures;
        if (verbose || differs) {
            static const char* const kSlotNames[4] = {"q", "k", "gate", "v"};
            std::cout << "Q8 route T=" << (tokens < 10 ? "  " : tokens < 100 ? " " : "")
                      << tokens << " q=" << mismatch.count[0] << " k=" << mismatch.count[1]
                      << " gate=" << mismatch.count[2] << " v=" << mismatch.count[3]
                      << (differs ? " DIFF" : " same") << (p0 ? " P0" : " P1")
                      << (mismatch.first_slot >= 0
                              ? " first=" + std::string(kSlotNames[mismatch.first_slot]) +
                                    " row=" + std::to_string(mismatch.first_row) +
                                    " token=" + std::to_string(mismatch.first_token) +
                                    " actual=" + std::to_string(mismatch.actual) +
                                    " expected=" + std::to_string(mismatch.expected)
                              : std::string())
                      << "\n";
        }
    }
    return failures;
}

// Direct route A/B: launch the legacy T=1 GEMV (DecodeR8Direct) for one column and compare it
// with the default dispatch for the same column repeated T times (canonical sliced-K MMA).
int run_q8_route_ab(bool stress) {
    constexpr std::int32_t kHidden = 2048, kRows = 9216;
    DevicePackedWeight parent(
        quantized_weight::make_patterned_weight(QType::Q8_G32_FP16, kRows, kHidden, 211U));
    const std::vector<std::uint16_t> column_bits =
        stress ? q8_route_stress_column_bits()
               : bf16_bits(make_bf16_activation(kHidden, 1, 201U));
    const std::array<std::vector<std::uint16_t>, 4> gemv =
        q8_gemv_decode_bits(parent, column_bits);
    for (const std::int32_t tokens : {1, 2, 4, 8, 16, 32, 48}) {
        const Q8TargetRouteMismatch mismatch =
            q8_target_route_mismatch(parent, column_bits, gemv, tokens);
        std::cout << "Q8 GEMV-vs-default " << (stress ? "stress" : "fixture") << " T=" << tokens
                  << " q=" << mismatch.count[0] << " k=" << mismatch.count[1]
                  << " gate=" << mismatch.count[2] << " v=" << mismatch.count[3]
                  << (mismatch.count[0] + mismatch.count[1] + mismatch.count[2] +
                              mismatch.count[3] !=
                          0
                          ? " DIFF"
                          : " same")
                  << "\n";
    }
    return 0;
}

// Searches activation seeds for one where the legacy T=1 GEMV differs from the canonical
// sliced-K MMA on the very same column. The fixture's first seed happens to round identically.
int run_q8_route_seed_search() {
    constexpr std::int32_t kHidden = 2048, kRows = 9216;
    DevicePackedWeight parent(
        quantized_weight::make_patterned_weight(QType::Q8_G32_FP16, kRows, kHidden, 211U));
    for (std::uint32_t seed = 1; seed <= 200; ++seed) {
        const std::vector<float> column = make_bf16_activation(kHidden, 1, seed);
        const std::vector<std::uint16_t> column_bits = bf16_bits(column);
        const std::array<std::vector<std::uint16_t>, 4> gemv =
            q8_gemv_decode_bits(parent, column_bits);
        const Q8TargetRouteMismatch mismatch =
            q8_target_route_mismatch(parent, column_bits, gemv, 2);
        const std::int64_t count = mismatch.count[0] + mismatch.count[1] + mismatch.count[2] +
                                   mismatch.count[3];
        if (count != 0) {
            std::cout << "Q8 route seed " << seed << " GEMV-vs-splitK diff q=" << mismatch.count[0]
                      << " k=" << mismatch.count[1] << " gate=" << mismatch.count[2]
                      << " v=" << mismatch.count[3] << " first=" << mismatch.first_slot
                      << " row=" << mismatch.first_row << " actual=" << mismatch.actual
                      << " expected=" << mismatch.expected << "\n";
            return 0;
        }
    }
    std::cout << "Q8 route seed search: no differing seed in 1..200\n";
    return 1;
}

// Op-level timing of the route unification: legacy decode GEMV vs canonical sliced-K MMA at T=1,
// the unchanged T=2/T=4 batched split-K widths, and the T=52/T=64 verify widths that used to
// take the grouped kernel.
int run_q8_route_timing() {
    constexpr std::int32_t kHidden = 2048, kRows = 9216;
    DevicePackedWeight parent(
        quantized_weight::make_patterned_weight(QType::Q8_G32_FP16, kRows, kHidden, 211U));
    const std::vector<std::uint16_t> column = bf16_bits(make_bf16_activation(kHidden, 1, 40U));
    std::vector<std::uint16_t> act_bits(static_cast<std::size_t>(kHidden) * 128);
    for (int t = 0; t < 128; ++t)
        std::copy(column.begin(), column.end(), act_bits.begin() + t * kHidden);
    DeviceBuffer activation = to_device(act_bits);
    GuardedBf16Tensor q1(4096, 1), g1(4096, 1), k1(512, 1), v1(512, 1);
    GuardedBf16Tensor q2(4096, 2), g2(4096, 2), k2(512, 2), v2(512, 2);
    GuardedBf16Tensor q4(4096, 4), g4(4096, 4), k4(512, 4), v4(512, 4);
    GuardedBf16Tensor q52(4096, 52), g52(4096, 52), k52(512, 52), v52(512, 52);
    GuardedBf16Tensor q64(4096, 64), g64(4096, 64), k64(512, 64), v64(512, 64);
    GuardedBf16Tensor q65(4096, 65), g65(4096, 65), k65(512, 65), v65(512, 65);
    GuardedBf16Tensor q96(4096, 96), g96(4096, 96), k96(512, 96), v96(512, 96);
    GuardedBf16Tensor q104(4096, 104), g104(4096, 104), k104(512, 104), v104(512, 104);
    GuardedBf16Tensor q128(4096, 128), g128(4096, 128), k128(512, 128), v128(512, 128);
    Tensor x1(activation.p, DType::BF16, {kHidden, 1}), x2(activation.p, DType::BF16, {kHidden, 2}),
        x4(activation.p, DType::BF16, {kHidden, 4}), x52(activation.p, DType::BF16, {kHidden, 52}),
        x64(activation.p, DType::BF16, {kHidden, 64}), x65(activation.p, DType::BF16, {kHidden, 65}),
        x96(activation.p, DType::BF16, {kHidden, 96}), x104(activation.p, DType::BF16, {kHidden, 104}),
        x128(activation.p, DType::BF16, {kHidden, 128});
    Tensor tq1 = q1.tensor(), tg1 = g1.tensor(), tk1 = k1.tensor(), tv1 = v1.tensor();
    Tensor tq2 = q2.tensor(), tg2 = g2.tensor(), tk2 = k2.tensor(), tv2 = v2.tensor();
    Tensor tq4 = q4.tensor(), tg4 = g4.tensor(), tk4 = k4.tensor(), tv4 = v4.tensor();
    Tensor tq52 = q52.tensor(), tg52 = g52.tensor(), tk52 = k52.tensor(), tv52 = v52.tensor();
    Tensor tq64 = q64.tensor(), tg64 = g64.tensor(), tk64 = k64.tensor(), tv64 = v64.tensor();
    Tensor tq65 = q65.tensor(), tg65 = g65.tensor(), tk65 = k65.tensor(), tv65 = v65.tensor();
    Tensor tq96 = q96.tensor(), tg96 = g96.tensor(), tk96 = k96.tensor(), tv96 = v96.tensor();
    Tensor tq104 = q104.tensor(), tg104 = g104.tensor(), tk104 = k104.tensor(), tv104 = v104.tensor();
    Tensor tq128 = q128.tensor(), tg128 = g128.tensor(), tk128 = k128.tensor(), tv128 = v128.tensor();
    const auto bench = [&](const char* label, auto&& launch) {
        launch();
        cuda_synchronize();
        constexpr int kIters = 500;
        cudaEvent_t begin, end;
        cuda_check(cudaEventCreate(&begin), "timing begin event");
        cuda_check(cudaEventCreate(&end), "timing end event");
        cuda_check(cudaEventRecord(begin), "timing begin record");
        for (int i = 0; i < kIters; ++i) launch();
        cuda_check(cudaEventRecord(end), "timing end record");
        cuda_check(cudaEventSynchronize(end), "timing end sync");
        float ms = 0.0F;
        cuda_check(cudaEventElapsedTime(&ms, begin, end), "timing elapsed");
        std::cout << "Q8 timing " << label << " us/call=" << (ms * 1000.0F / kIters) << "\n";
        cuda_check(cudaEventDestroy(begin), "timing begin destroy");
        cuda_check(cudaEventDestroy(end), "timing end destroy");
    };
    bench("legacy_gemv_T1", [&] {
        ninfer::ops::detail::q8_attn_input_decode_launch(x1, parent.view(), tq1, tg1, tk1, tv1,
                                                         nullptr);
    });
    bench("default_T1", [&] { ops::attn_input_proj(x1, parent.view(), tq1, tg1, tk1, tv1, nullptr); });
    bench("default_T2", [&] { ops::attn_input_proj(x2, parent.view(), tq2, tg2, tk2, tv2, nullptr); });
    bench("default_T4", [&] { ops::attn_input_proj(x4, parent.view(), tq4, tg4, tk4, tv4, nullptr); });
    bench("default_T52", [&] { ops::attn_input_proj(x52, parent.view(), tq52, tg52, tk52, tv52, nullptr); });
    bench("default_T64", [&] { ops::attn_input_proj(x64, parent.view(), tq64, tg64, tk64, tv64, nullptr); });
    bench("default_T65", [&] { ops::attn_input_proj(x65, parent.view(), tq65, tg65, tk65, tv65, nullptr); });
    bench("default_T96", [&] { ops::attn_input_proj(x96, parent.view(), tq96, tg96, tk96, tv96, nullptr); });
    bench("default_T104", [&] { ops::attn_input_proj(x104, parent.view(), tq104, tg104, tk104, tv104, nullptr); });
    bench("default_T128", [&] { ops::attn_input_proj(x128, parent.view(), tq128, tg128, tk128, tv128, nullptr); });
    // Legacy non-split MmaR32C128 launches for the same inputs: same-process comparison so GPU
    // clock drift cannot favour either route.
    bench("legacy_r32c128_T65", [&] {
        ninfer::ops::detail::q8_attn_input_mma_r32_c128_launch(x65, parent.view(), tq65, tg65, tk65,
                                                               tv65, nullptr);
    });
    bench("legacy_r32c128_T96", [&] {
        ninfer::ops::detail::q8_attn_input_mma_r32_c128_launch(x96, parent.view(), tq96, tg96, tk96,
                                                               tv96, nullptr);
    });
    bench("legacy_r32c128_T104", [&] {
        ninfer::ops::detail::q8_attn_input_mma_r32_c128_launch(x104, parent.view(), tq104, tg104,
                                                               tk104, tv104, nullptr);
    });
    bench("legacy_r32c128_T128", [&] {
        ninfer::ops::detail::q8_attn_input_mma_r32_c128_launch(x128, parent.view(), tq128, tg128,
                                                               tk128, tv128, nullptr);
    });
    // Interleave the two routes once more to catch order/clock bias.
    bench("default_T104_again", [&] {
        ops::attn_input_proj(x104, parent.view(), tq104, tg104, tk104, tv104, nullptr);
    });
    bench("legacy_r32c128_T104_again", [&] {
        ninfer::ops::detail::q8_attn_input_mma_r32_c128_launch(x104, parent.view(), tq104, tg104,
                                                               tk104, tv104, nullptr);
    });
    return 0;
}

int run_q8_target() {
    constexpr std::int32_t kHidden = 2048;
    DevicePackedWeight parent(
        quantized_weight::make_patterned_weight(QType::Q8_G32_FP16, 9216, kHidden, 211U));
    int failures = 0;
    for (const std::int32_t tokens : {1, 2, 17, 48, 49, 52, 63, 64, 65, 129}) {
        failures += run_q8_target_case(parent, tokens);
    }
    // The decode/verify band T=1..64 must project a fixed column to the same BF16 bits.
    failures += run_q8_target_t_route_sweep(
        {1, 2, 3, 4, 5, 8, 9, 16, 17, 32, 33, 48, 49, 52, 63, 64}, false);
    return failures;
}

int run_q8_qkv_case(DevicePackedWeight& parent, std::int32_t hidden, const char* profile,
                    std::int32_t tokens, bool graph_replay = false, int sample_rows = 7) {
    constexpr int kQRows = 4096, kKvRows = 1024;
    std::vector<float> activation  = make_bf16_activation(hidden, tokens, 301U + tokens);
    auto activation_bits           = bf16_bits(activation);
    DeviceBuffer device_activation = to_device(activation_bits);
    GuardedBf16Tensor query(kQRows, tokens), key(kKvRows, tokens), value(kKvRows, tokens);
    Tensor x(device_activation.p, DType::BF16, {hidden, tokens});
    Tensor q = query.tensor(), k = key.tensor(), v = value.tensor();
    std::optional<DeviceContext> context;
    if (graph_replay) context.emplace();
    const cudaStream_t stream = context ? context->stream : nullptr;
    const auto physical       = physical_parent(parent.view());
    const auto qw = rows(physical, 0, 4096), kw = rows(physical, 4096, 1024);
    const auto vw       = rows(physical, 5120, 1024);
    const auto prepared = ops::prepare_attn_input_proj_weights({qw}, {kw}, {vw});
    const auto launch   = [&] { ops::attn_input_proj(x, prepared.weight, q, k, v, stream); };
    DecodeGraphDefinition definition;
    DecodeGraphExecutable graph;
    cuda_synchronize();
    if (graph_replay) {
        definition.capture(stream, launch);
        graph.instantiate(definition);
    }
    int failures = 0;
    for (int phase = 0; phase < (graph_replay ? 2 : 1); ++phase) {
        if (phase) {
            for (auto& element : activation) element = -element;
            activation_bits = bf16_bits(activation);
            device_activation.copy_from_host(activation_bits.data(), device_activation.bytes);
        }
        cuda_check(
            cudaMemsetAsync(q.data, 0xff, static_cast<std::size_t>(kQRows) * tokens * 2, stream),
            "poison Q");
        cuda_check(
            cudaMemsetAsync(k.data, 0xff, static_cast<std::size_t>(kKvRows) * tokens * 2, stream),
            "poison K");
        cuda_check(
            cudaMemsetAsync(v.data, 0xff, static_cast<std::size_t>(kKvRows) * tokens * 2, stream),
            "poison V");
        if (graph_replay)
            graph.launch(stream);
        else
            launch();
        cuda_synchronize(stream);
        const std::string suffix = " Q8 " + std::string(profile) +
                                   " A16 T=" + std::to_string(tokens) +
                                   (graph_replay ? " graph phase=" + std::to_string(phase) : "");
        failures += verify_output("attn q" + suffix, query, parent.host, 0, kQRows, activation,
                                  hidden, tokens, kAttnInputProjA16Tolerance, sample_rows);
        failures += verify_output("attn k" + suffix, key, parent.host, kQRows, kKvRows, activation,
                                  hidden, tokens, kAttnInputProjA16Tolerance, sample_rows);
        failures +=
            verify_output("attn value" + suffix, value, parent.host, kQRows + kKvRows, kKvRows,
                          activation, hidden, tokens, kAttnInputProjA16Tolerance, sample_rows);
        failures += verify_preserved("attn x" + suffix, device_activation, activation_bits);
    }
    failures += parent.verify_preserved("attn parent weight");
    return failures;
}

int run_q8_companion() {
    constexpr std::int32_t kHidden = 2048;
    DevicePackedWeight parent(
        quantized_weight::make_patterned_weight(QType::Q8_G32_FP16, 6144, kHidden, 307U));
    int failures = 0;
    // One public numerical case from every registered companion A16 T region.
    for (const std::int32_t tokens : {1, 2, 97, 193, 289, 321, 385, 449}) {
        failures += run_q8_qkv_case(parent, kHidden, "companion", tokens);
    }
    return failures;
}

int run_q8_dflash2() {
    constexpr int kHidden = 5120;
    DevicePackedWeight parent(
        quantized_weight::make_patterned_weight(QType::Q8_G32_FP16, 6144, kHidden, 313U));
    int failures = 0;
    for (int tokens = 1; tokens <= 128; ++tokens)
        failures += run_q8_qkv_case(parent, kHidden, "DFlash2", tokens);
    for (int tokens : {129, 192, 193, 1024})
        failures += run_q8_qkv_case(parent, kHidden, "DFlash2", tokens);
    for (int tokens : {1, 8, 16, 48, 49, 53, 54, 63, 64, 65, 96, 97, 112, 127, 128, 129})
        failures += run_q8_qkv_case(parent, kHidden, "DFlash2", tokens, true, 31);
    return failures;
}

int run_weight_inputs() {
    int failures = 0;
    {
        DevicePackedWeight qk(
            quantized_weight::make_patterned_weight(QType::Q4_G64_FP16, 7168, 5120, 103U));
        DevicePackedWeight gv(
            quantized_weight::make_patterned_weight(QType::Q5_G64_FP16, 7168, 5120, 107U));
        for (const int t : {1, 17, 129}) {
            failures += run_target_projection_case(qk, &gv, t, ops::LinearPolicy::A16Only, t == 17);
        }
    }
    {
        DevicePackedWeight parent(
            quantized_weight::make_patterned_weight(QType::FP8_E4M3FN_ROW_BF16, 14336, 5120, 349U));
        for (const auto policy : {ops::LinearPolicy::A16Only, ops::LinearPolicy::AllowA4}) {
            for (const int t : {1, 17, 129}) {
                failures += run_target_projection_case(parent, nullptr, t, policy, t == 17);
            }
        }
    }
    failures += run_nvfp4_target();
    failures += run_q8_dflash2();
    return failures;
}

} // namespace

int main(int argc, char** argv) {
    const bool dflash2_only = argc == 2 && std::string(argv[1]) == "--dflash2-only";
    const bool inputs_only  = argc == 2 && std::string(argv[1]) == "--weight-inputs-only";
    const bool q8_t_sweep   = argc == 2 && std::string(argv[1]) == "--q8-t-sweep";
    const bool q8_t_stress  = argc == 2 && std::string(argv[1]) == "--q8-t-sweep-stress";
    const bool q8_route_ab  = argc == 2 && std::string(argv[1]) == "--q8-route-ab";
    const bool q8_seed_search = argc == 2 && std::string(argv[1]) == "--q8-route-seed-search";
    const bool q8_route_timing = argc == 2 && std::string(argv[1]) == "--q8-route-timing";
    if (argc != 1 && !dflash2_only && !inputs_only && !q8_t_sweep && !q8_t_stress &&
        !q8_route_ab && !q8_seed_search && !q8_route_timing) {
        std::cerr << "usage: ninfer_attn_input_proj_test "
                     "[--dflash2-only|--weight-inputs-only|--q8-t-sweep|"
                     "--q8-t-sweep-stress|--q8-route-ab|--q8-route-seed-search|"
                     "--q8-route-timing]\n";
        return 2;
    }
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }

    int failures = 0;
    if (q8_t_sweep) {
        std::vector<std::int32_t> tokens;
        for (std::int32_t t = 1; t <= 64; ++t) tokens.push_back(t);
        for (const std::int32_t t : {65, 96, 128, 129, 192, 256}) tokens.push_back(t);
        failures += run_q8_target_t_route_sweep(tokens, true);
        std::cout << (failures == 0 ? "OK" : "FAIL") << " q8 target T route sweep\n";
        return failures == 0 ? 0 : 1;
    }
    if (q8_t_stress) {
        std::vector<std::int32_t> tokens;
        for (std::int32_t t = 1; t <= 48; ++t) tokens.push_back(t);
        failures += run_q8_target_t_route_sweep(tokens, true, true);
        std::cout << (failures == 0 ? "OK" : "FAIL") << " q8 target stress T route sweep\n";
        return failures == 0 ? 0 : 1;
    }
    if (q8_route_ab) {
        failures += run_q8_route_ab(false);
        failures += run_q8_route_ab(true);
        return failures == 0 ? 0 : 1;
    }
    if (q8_seed_search) { return run_q8_route_seed_search(); }
    if (q8_route_timing) { return run_q8_route_timing(); }
    if (inputs_only) { return run_weight_inputs() == 0 ? 0 : 1; }
    if (!dflash2_only) {
        failures += run_q4_q5();
        failures += run_bf16_target();
        failures += run_nvfp4_target();
        failures += run_fp8_target();
        failures += run_q8_target();
        failures += run_q8_companion();
    }
    failures += run_q8_dflash2();
    std::cout << (failures == 0 ? "OK" : "FAIL") << " attn_input_proj\n";
    return failures == 0 ? 0 : 1;
}
