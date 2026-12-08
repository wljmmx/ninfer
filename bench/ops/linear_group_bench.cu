// Decode-time microbenchmark for the fused mixer projection launch behind the public
// Attention/GDN input-projection Ops: ninfer::ops::linear_group -> ggml_linear_group_kernel
// (src/ops/linear/ggml/ggml_linear.cu).  The public-Op benches (attn_input_proj_bench,
// gdn_input_proj_bench) cover the composite Op; this one isolates the one-launch kernel that
// fused them, which is the largest GPU item in single-stream qwen3.8-flash-next decode.
//
// The two invocation shapes are the real ones of that artifact (hidden 2560, 48 text layers):
//   - 12 full-attention layers: q/k/output_gate/v = 6144/512/6144/512 rows, x 2560 columns;
//     the artifact keeps the output gate in the query parent ([12288,2560] attn_q), so the
//     wrapper passes four contiguous row ranges as four group members.
//   - 36 GDN layers: q/k/v/z = 2048/2048/6144/6144 rows, x 2560 columns; q/k/v are row
//     ranges of the fused [10240,2560] attn_qkv parent, z is the separate attn_gate parent.
// Per-layer encodings differ (IQ4_XS / IQ3_S / Q4_K / Q5_K / Q6_K); the table below mirrors
// each layer's actual mixer bindings, so the encoded bytes read per token match the artifact.
//
// Payloads are synthetic without leaving the encoded domain: every row is made of real
// encoded blocks from the shipped GGUF (tests/core/ggml_dequant_fixture.h, generated from the
// artifact by gguf-py), rotated per row/member so weights differ. x is a single BF16 decode
// row. A host dequant reference qualifies the first and last output row of every member
// (dot of the decoded row with the bf16-rounded x). Timing numbers are launch cost, not the
// composite Op.
//
// build-win: cmake --build build-win --target ninfer_linear_group_bench -j 8

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "core/arena.h"
#include "core/ggml_dequant.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "ninfer/ops/linear.h"
#include "ninfer_bench_common.h"
#include "ops/linear/linear_group.h"

#include "../../tests/core/ggml_dequant_fixture.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using namespace ninfer;

namespace {

constexpr int kHidden      = 2560;
constexpr int kMembers     = 4;
constexpr std::size_t kFlushBytes = std::size_t{256} << 20;

// Rows of one group call, in the order the projection wrappers pass the members:
// attention (query, key, output gate, value) / GDN (query, key, value, z).
constexpr int kAttentionRows[kMembers] = {6144, 512, 6144, 512};
constexpr int kGdnRows[kMembers]       = {2048, 2048, 6144, 6144};

struct Encoding {
    const char* name;
    QType qtype;
    std::uint32_t block;
    std::uint32_t type_bytes;
    void (*decode)(const std::uint8_t*, std::span<float>);
};

constexpr Encoding kEncodings[] = {
    {"Q2_0", QType::GGML_Q2_0, 64, 18, core::decode_ggml_q2_0},
    {"Q4_K", QType::GGML_Q4_K, 256, 144, core::decode_ggml_q4_k},
    {"Q5_K", QType::GGML_Q5_K, 256, 176, core::decode_ggml_q5_k},
    {"Q6_K", QType::GGML_Q6_K, 256, 210, core::decode_ggml_q6_k},
    {"IQ3_S", QType::GGML_IQ3_S, 256, 110, core::decode_ggml_iq3_s},
    {"IQ4_XS", QType::GGML_IQ4_XS, 256, 136, core::decode_ggml_iq4_xs},
};

struct Layer {
    bool indexed_attention;
    const char* encodings[kMembers];
};

// qwen3.8-flash-next iq3_xxs v6 mixer bindings per layer (order: query, key, output gate,
// value for attention; query, key, value, z for GDN). Read from the artifact's binding table.
constexpr Layer kLayers[] = {
    {false, {"IQ4_XS", "IQ4_XS", "IQ4_XS", "IQ3_S"}},   //  0 GDN
    {false, {"IQ4_XS", "IQ4_XS", "IQ4_XS", "Q6_K"}},    //  1 GDN
    {false, {"IQ4_XS", "IQ4_XS", "IQ4_XS", "IQ3_S"}},   //  2 GDN
    {true,  {"IQ4_XS", "IQ4_XS", "IQ4_XS", "Q6_K"}},    //  3 ATTN
    {false, {"Q6_K", "Q6_K", "Q6_K", "IQ3_S"}},         //  4 GDN
    {false, {"Q6_K", "Q6_K", "Q6_K", "IQ3_S"}},         //  5 GDN
    {false, {"IQ4_XS", "IQ4_XS", "IQ4_XS", "IQ4_XS"}},  //  6 GDN
    {true,  {"IQ4_XS", "Q4_K", "IQ4_XS", "Q6_K"}},      //  7 ATTN
    {false, {"IQ4_XS", "IQ4_XS", "IQ4_XS", "IQ4_XS"}},  //  8 GDN
    {false, {"Q6_K", "Q6_K", "Q6_K", "IQ4_XS"}},        //  9 GDN
    {false, {"Q6_K", "Q6_K", "Q6_K", "Q6_K"}},          // 10 GDN
    {true,  {"Q4_K", "Q4_K", "Q4_K", "Q4_K"}},          // 11 ATTN
    {false, {"Q4_K", "Q4_K", "Q4_K", "IQ3_S"}},         // 12 GDN
    {false, {"Q4_K", "Q4_K", "Q4_K", "IQ4_XS"}},        // 13 GDN
    {false, {"Q4_K", "Q4_K", "Q4_K", "Q4_K"}},          // 14 GDN
    {true,  {"IQ4_XS", "Q6_K", "IQ4_XS", "IQ4_XS"}},    // 15 ATTN
    {false, {"Q5_K", "Q5_K", "Q5_K", "IQ4_XS"}},        // 16 GDN
    {false, {"IQ4_XS", "IQ4_XS", "IQ4_XS", "Q4_K"}},    // 17 GDN
    {false, {"Q4_K", "Q4_K", "Q4_K", "IQ4_XS"}},        // 18 GDN
    {true,  {"Q4_K", "IQ4_XS", "Q4_K", "IQ4_XS"}},      // 19 ATTN
    {false, {"IQ4_XS", "IQ4_XS", "IQ4_XS", "IQ4_XS"}},  // 20 GDN
    {false, {"Q4_K", "Q4_K", "Q4_K", "IQ3_S"}},         // 21 GDN
    {false, {"Q6_K", "Q6_K", "Q6_K", "IQ3_S"}},         // 22 GDN
    {true,  {"IQ4_XS", "Q6_K", "IQ4_XS", "Q6_K"}},      // 23 ATTN
    {false, {"Q6_K", "Q6_K", "Q6_K", "Q4_K"}},          // 24 GDN
    {false, {"Q6_K", "Q6_K", "Q6_K", "Q6_K"}},          // 25 GDN
    {false, {"Q4_K", "Q4_K", "Q4_K", "Q4_K"}},          // 26 GDN
    {true,  {"Q6_K", "Q6_K", "Q6_K", "Q6_K"}},          // 27 ATTN
    {false, {"IQ4_XS", "IQ4_XS", "IQ4_XS", "Q6_K"}},    // 28 GDN
    {false, {"Q5_K", "Q5_K", "Q5_K", "Q4_K"}},          // 29 GDN
    {false, {"Q6_K", "Q6_K", "Q6_K", "Q4_K"}},          // 30 GDN
    {true,  {"Q6_K", "Q6_K", "Q6_K", "Q6_K"}},          // 31 ATTN
    {false, {"Q4_K", "Q4_K", "Q4_K", "Q4_K"}},          // 32 GDN
    {false, {"IQ4_XS", "IQ4_XS", "IQ4_XS", "IQ3_S"}},   // 33 GDN
    {false, {"Q6_K", "Q6_K", "Q6_K", "Q5_K"}},          // 34 GDN
    {true,  {"Q4_K", "Q6_K", "Q4_K", "Q6_K"}},          // 35 ATTN
    {false, {"Q6_K", "Q6_K", "Q6_K", "IQ4_XS"}},        // 36 GDN
    {false, {"Q4_K", "Q4_K", "Q4_K", "IQ4_XS"}},        // 37 GDN
    {false, {"Q6_K", "Q6_K", "Q6_K", "Q5_K"}},          // 38 GDN
    {true,  {"Q6_K", "Q6_K", "Q6_K", "Q6_K"}},          // 39 ATTN
    {false, {"Q6_K", "Q6_K", "Q6_K", "IQ3_S"}},         // 40 GDN
    {false, {"IQ4_XS", "IQ4_XS", "IQ4_XS", "IQ3_S"}},   // 41 GDN
    {false, {"Q6_K", "Q6_K", "Q6_K", "IQ4_XS"}},        // 42 GDN
    {true,  {"Q6_K", "Q5_K", "Q6_K", "Q6_K"}},          // 43 ATTN
    {false, {"Q6_K", "Q6_K", "Q6_K", "IQ4_XS"}},        // 44 GDN
    {false, {"IQ4_XS", "IQ4_XS", "IQ4_XS", "Q6_K"}},    // 45 GDN
    {false, {"Q5_K", "Q5_K", "Q5_K", "Q5_K"}},          // 46 GDN
    {true,  {"IQ3_S", "IQ3_S", "IQ3_S", "Q6_K"}},       // 47 ATTN
};

constexpr int kLayerCount = static_cast<int>(sizeof(kLayers) / sizeof(kLayers[0]));

struct LayerTiming {
    int layer              = -1;
    bool indexed_attention = false;
    std::uint64_t encoded_bytes = 0;
    std::string encodings;
    bench::Result hot{};
    bench::ColdTiming cold{};
    double max_abs_error      = 0.0;
    double max_relative_error = 0.0;
    int reference_checks      = 0;
    bool reference_ok         = true;
};

struct Options {
    int warmup       = 10;
    int repeat       = 30;
    int min_time_ms  = 50;
    int cold_warmup  = 3;
    int cold_repeat  = 15;
    bool cold        = true;
    bool attention   = true;
    bool gdn         = true;
    std::string csv_out;
};

const Encoding& encoding_for(std::string_view name) {
    for (const Encoding& encoding : kEncodings) {
        if (std::string_view(encoding.name) == name) { return encoding; }
    }
    throw std::runtime_error("linear_group_bench: unknown GGML encoding " + std::string(name));
}

const test::GgmlFixture& fixture_for(const Encoding& encoding) {
    for (const test::GgmlFixture& fixture : test::kGgmlFixtures) {
        if (std::string_view(fixture.encoding) != encoding.name) { continue; }
        if (fixture.block != encoding.block || fixture.type_bytes != encoding.type_bytes) {
            throw std::runtime_error("linear_group_bench: fixture geometry disagrees for " + std::string(encoding.name));
        }
        return fixture;
    }
    throw std::runtime_error("linear_group_bench: no encoded fixture for " + std::string(encoding.name));
}

std::size_t row_bytes_of(const Encoding& encoding) {
    if (std::size_t(kHidden) % encoding.block != 0) {
        throw std::runtime_error("linear_group_bench: hidden width is not a whole number of blocks");
    }
    return std::size_t(kHidden) / encoding.block * encoding.type_bytes;
}

// One encoded row built from whole fixture blocks: rotation slides the fixture's block window
// so different rows/members read different (but still validly encoded) weights.
void fill_row(std::vector<std::uint8_t>& row, const Encoding& encoding, const test::GgmlFixture& fixture,
              std::size_t rotation) {
    for (std::size_t i = 0; i < row.size(); ++i) {
        row[i] = fixture.data[(rotation * encoding.type_bytes + i) % fixture.bytes];
    }
}

// core::ggml_half_to_float is IEEE fp16; the activations and outputs here are bf16.
float bf16_to_float(std::uint16_t bits) noexcept {
    return std::bit_cast<float>(std::uint32_t(bits) << 16);
}

std::vector<std::uint16_t> make_x_host() {
    std::vector<std::uint16_t> x(static_cast<std::size_t>(kHidden));
    for (int i = 0; i < kHidden; ++i) {
        x[std::size_t(i)] = core::ggml_float_to_bf16(0.5F * std::sin(0.037F * static_cast<float>(i + 1)));
    }
    return x;
}

// Single output element of the launch, computed on the host: decode the encoded row, dot it
// with the bf16-rounded activations. The kernel accumulates in fp32 and stores bf16 lane 0.
float reference_dot(const Encoding& encoding, const test::GgmlFixture& fixture, std::size_t rotation,
                    const std::vector<std::uint16_t>& x) {
    std::vector<std::uint8_t> row(row_bytes_of(encoding));
    fill_row(row, encoding, fixture, rotation);
    std::vector<float> decoded(static_cast<std::size_t>(kHidden));
    core::decode_ggml(row.data(), std::uint64_t(kHidden), encoding.block, encoding.type_bytes, encoding.decode,
                      std::span<float>(decoded));
    float acc = 0.0F;
    for (int i = 0; i < kHidden; ++i) {
        acc += decoded[std::size_t(i)] * bf16_to_float(x[std::size_t(i)]);
    }
    return acc;
}

LayerTiming run_layer(int layer_index, const Tensor& x, const std::vector<std::uint16_t>& x_host,
                      const Options& options, bench::L2FlushBuffer& flush, cudaStream_t stream) {
    const Layer& layer = kLayers[layer_index];
    const int* rows    = layer.indexed_attention ? kAttentionRows : kGdnRows;

    std::array<DeviceBuffer, kMembers> weight_store;
    std::array<DeviceBuffer, kMembers> output_store;
    std::array<Weight, kMembers> weights{};
    std::array<Tensor, kMembers> outputs{};
    std::array<const Weight*, kMembers> weight_ptrs{};
    std::array<Tensor*, kMembers> output_ptrs{};

    LayerTiming result;
    result.layer             = layer_index;
    result.indexed_attention = layer.indexed_attention;

    for (int member = 0; member < kMembers; ++member) {
        const Encoding& encoding         = encoding_for(layer.encodings[member]);
        const test::GgmlFixture& fixture = fixture_for(encoding);
        const std::size_t row_bytes      = row_bytes_of(encoding);
        const std::size_t fixture_blocks = fixture.bytes / encoding.type_bytes;

        std::vector<std::vector<std::uint8_t>> patterns(fixture_blocks);
        for (std::size_t rotation = 0; rotation < fixture_blocks; ++rotation) {
            patterns[rotation].resize(row_bytes);
            fill_row(patterns[rotation], encoding, fixture, rotation);
        }

        std::vector<std::uint8_t> payload(std::size_t(rows[member]) * row_bytes);
        for (int row = 0; row < rows[member]; ++row) {
            const std::size_t rotation = (std::size_t(row) + std::size_t(member)) % fixture_blocks;
            std::memcpy(payload.data() + std::size_t(row) * row_bytes, patterns[rotation].data(), row_bytes);
        }

        weight_store[member] = DeviceBuffer(payload.size());
        weight_store[member].copy_from_host(payload.data(), payload.size());

        weights[member].payload        = weight_store[member].p;
        weights[member].payload_bytes  = payload.size();
        weights[member].qdata          = weight_store[member].p;
        weights[member].qtype          = encoding.qtype;
        weights[member].layout         = QuantLayout::GgmlBlock;
        weights[member].n              = rows[member];
        weights[member].k              = kHidden;
        weights[member].shape[0]       = rows[member];
        weights[member].shape[1]       = kHidden;
        weights[member].padded_shape[0] = rows[member];
        weights[member].padded_shape[1] = kHidden;
        weights[member].ndim           = 2;
        weight_ptrs[member]            = &weights[member];

        output_store[member] = DeviceBuffer(std::size_t(rows[member]) * sizeof(std::uint16_t));
        output_store[member].fill(0);
        outputs[member].data  = output_store[member].p;
        outputs[member].dtype = DType::BF16;
        outputs[member].ne[0] = rows[member];
        outputs[member].ne[1] = 1;
        outputs[member].ne[2] = 1;
        outputs[member].ne[3] = 1;
        outputs[member].nb[0] = std::int64_t(sizeof(std::uint16_t));
        outputs[member].nb[1] = std::int64_t(rows[member]) * std::int64_t(sizeof(std::uint16_t));
        outputs[member].nb[2] = outputs[member].nb[1];
        outputs[member].nb[3] = outputs[member].nb[1];
        output_ptrs[member]   = &outputs[member];

        result.encoded_bytes += std::uint64_t(rows[member]) * std::uint64_t(row_bytes);
        if (member != 0) { result.encodings += "/"; }
        result.encodings += encoding.name;
    }

    const auto launch = [&](cudaStream_t active) {
        const bool fused = ops::linear_group(x, weight_ptrs.data(), output_ptrs.data(), kMembers,
                                             ops::LinearPolicy::A16Only, active);
        if (!fused) {
            throw std::runtime_error("linear_group declined the group (unsupported encoding, non-1-row input, "
                                     "or NINFER_LINEAR_GROUP=0)");
        }
    };

    // Qualification: run once, then check the first and last row of every member against the
    // host dequant reference. One bf16 store of an fp32 dot must match within rounding slop.
    launch(stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    for (int member = 0; member < kMembers; ++member) {
        const Encoding& encoding         = encoding_for(layer.encodings[member]);
        const test::GgmlFixture& fixture = fixture_for(encoding);
        const std::size_t fixture_blocks = fixture.bytes / encoding.type_bytes;
        std::vector<std::uint16_t> got(static_cast<std::size_t>(rows[member]));
        output_store[member].copy_to_host(got.data(), got.size() * sizeof(std::uint16_t));
        const int check_rows[2] = {0, rows[member] - 1};
        for (const int row : check_rows) {
            if (row < 0) { continue; }
            const std::size_t rotation = (std::size_t(row) + std::size_t(member)) % fixture_blocks;
            const float want_f32        = reference_dot(encoding, fixture, rotation, x_host);
            const std::uint16_t want_bits = core::ggml_float_to_bf16(want_f32);
            const float want            = bf16_to_float(want_bits);
            const float got_f32         = bf16_to_float(got[std::size_t(row)]);
            const double diff           = std::fabs(double(got_f32) - double(want));
            const double bound          = std::max(4.0 * std::fabs(double(want)) / 256.0, 1e-6);
            const double relative       = diff / std::max(std::fabs(double(want)), 1e-3);
            result.max_abs_error        = std::max(result.max_abs_error, diff);
            result.max_relative_error   = std::max(result.max_relative_error, relative);
            result.reference_checks    += 1;
            if (!(diff <= bound)) { result.reference_ok = false; }
        }
    }

    CUDA_CHECK(cudaDeviceSynchronize());
    result.hot = bench::bench_loop(launch, double(result.encoded_bytes), options.warmup, options.repeat,
                                   options.min_time_ms);
    if (options.cold) {
        result.cold = bench::measure_cold_launch(launch, flush, stream, options.cold_warmup, options.cold_repeat);
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    return result;
}

double gbs_of(std::uint64_t encoded_bytes, double us) {
    return us > 0.0 ? double(encoded_bytes) / (us * 1e-6) / 1e9 : 0.0;
}

void print_layer(const LayerTiming& timing) {
    std::printf("layer=%02d kind=%s encodings=%s encoded_MB=%8.3f hot_median_us=%8.2f hot_mean_us=%8.2f "
                "hot_min_us=%8.2f hot_p95_us=%8.2f",
                timing.layer, timing.indexed_attention ? "ATTN" : "GDN", timing.encodings.c_str(),
                double(timing.encoded_bytes) / (1024.0 * 1024.0), timing.hot.median_us, timing.hot.mean_us,
                timing.hot.min_us, timing.hot.p95_us);
    if (timing.cold.median_us > 0.0) {
        std::printf(" cold_median_us=%8.2f cold_min_us=%8.2f cold_p95_us=%8.2f", timing.cold.median_us,
                    timing.cold.min_us, timing.cold.p95_us);
    }
    std::printf(" gbs=%8.2f\n", gbs_of(timing.encoded_bytes, timing.hot.median_us));
}

struct Aggregate {
    int calls = 0;
    double bytes = 0.0;
    double hot_median = 0.0;
    double hot_mean = 0.0;
    double hot_min = 0.0;
    double cold_median = 0.0;
};

Aggregate aggregate_for(const std::vector<LayerTiming>& results, bool indexed_attention) {
    Aggregate aggregate;
    for (const LayerTiming& result : results) {
        if (result.indexed_attention != indexed_attention) { continue; }
        aggregate.calls += 1;
        aggregate.bytes += double(result.encoded_bytes);
        aggregate.hot_median += result.hot.median_us;
        aggregate.hot_mean += result.hot.mean_us;
        aggregate.hot_min += result.hot.min_us;
        aggregate.cold_median += result.cold.median_us;
    }
    return aggregate;
}

void print_aggregate(const char* label, const Aggregate& aggregate, double peak_gbs) {
    if (aggregate.calls == 0) { return; }
    const double mb      = aggregate.bytes / (1024.0 * 1024.0);
    const double gbs     = gbs_of(std::uint64_t(aggregate.bytes), aggregate.hot_median);
    const double share   = peak_gbs > 0.0 ? 100.0 * gbs / peak_gbs : 0.0;
    std::printf("shape=%s calls_per_token=%d encoded_MB_per_token=%.3f per_call_median_us=%.2f "
                "per_call_mean_us=%.2f per_token_sum_median_us=%.2f per_token_sum_mean_us=%.2f "
                "per_token_sum_min_us=%.2f per_token_sum_cold_median_us=%.2f gbs_at_median=%.2f "
                "roofline_share=%.1f%%\n",
                label, aggregate.calls, mb, aggregate.hot_median / aggregate.calls,
                aggregate.hot_mean / aggregate.calls, aggregate.hot_median, aggregate.hot_mean,
                aggregate.hot_min, aggregate.cold_median, gbs, share);
}

void write_csv(const std::string& path, const std::vector<LayerTiming>& results) {
    std::ofstream out(path);
    if (!out) { throw std::runtime_error("linear_group_bench: cannot open " + path); }
    out << "layer,kind,encodings,encoded_bytes,hot_median_us,hot_mean_us,hot_min_us,hot_p95_us,"
           "cold_median_us,cold_min_us,cold_p95_us,gbs\n";
    for (const LayerTiming& timing : results) {
        out << timing.layer << ',' << (timing.indexed_attention ? "attn" : "gdn") << ',' << timing.encodings
            << ',' << timing.encoded_bytes << ',' << timing.hot.median_us << ',' << timing.hot.mean_us << ','
            << timing.hot.min_us << ',' << timing.hot.p95_us << ',' << timing.cold.median_us << ','
            << timing.cold.min_us << ',' << timing.cold.p95_us << ','
            << gbs_of(timing.encoded_bytes, timing.hot.median_us) << '\n';
    }
}

void print_usage(const char* program) {
    std::printf("usage: %s [--warmup N] [--repeat N] [--min-ms N] [--cold-repeat N] [--no-cold]\n"
                "          [--shape all|attn|gdn] [--csv-out PATH]\n",
                program);
}

Options parse_options(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        const auto value           = [&]() -> std::string_view {
            if (i + 1 >= argc) { throw std::runtime_error("linear_group_bench: missing value for " + std::string(arg)); }
            return argv[++i];
        };
        const auto number = [&]() {
            const std::string_view text = value();
            char* end                   = nullptr;
            errno                       = 0;
            const long parsed           = std::strtol(std::string(text).c_str(), &end, 10);
            if (errno != 0 || end == nullptr || *end != '\0' || parsed < 0) {
                throw std::runtime_error("linear_group_bench: bad number for " + std::string(arg));
            }
            return static_cast<int>(parsed);
        };
        if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            std::exit(0);
        } else if (arg == "--warmup") {
            options.warmup = number();
        } else if (arg == "--repeat") {
            options.repeat = number();
        } else if (arg == "--min-ms") {
            options.min_time_ms = number();
        } else if (arg == "--cold-repeat") {
            options.cold_repeat = number();
        } else if (arg == "--no-cold") {
            options.cold = false;
        } else if (arg == "--shape") {
            const std::string_view shape = value();
            if (shape == "all") {
                options.attention = true;
                options.gdn       = true;
            } else if (shape == "attn") {
                options.attention = true;
                options.gdn       = false;
            } else if (shape == "gdn") {
                options.attention = false;
                options.gdn       = true;
            } else {
                throw std::runtime_error("linear_group_bench: bad --shape " + std::string(shape));
            }
        } else if (arg == "--csv-out") {
            options.csv_out = std::string(value());
        } else {
            throw std::runtime_error("linear_group_bench: unknown option " + std::string(arg));
        }
    }
    return options;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        int devices = 0;
        if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
            std::fprintf(stderr, "ninfer_linear_group_bench: no CUDA device\n");
            return 1;
        }
        const Options options = parse_options(argc, argv);

        int device = 0;
        CUDA_CHECK(cudaGetDevice(&device));
        cudaDeviceProp properties{};
        CUDA_CHECK(cudaGetDeviceProperties(&properties, device));
        const double peak_gbs = bench::device_peak_bw_gbs(device);

        std::printf("# gpu=%s sm=%d%d cuda_runtime=%d\n", properties.name, properties.major, properties.minor,
                    CUDART_VERSION);
        std::printf("# linear_group: fused mixer projection of qwen3.8-flash-next, hidden=%d, decode x.ne[1]=1\n",
                    kHidden);
        std::printf("# shapes: 12 full-attention q/key/output_gate/v=%d/%d/%d/%d; 36 GDN q/key/v/z=%d/%d/%d/%d\n",
                    kAttentionRows[0], kAttentionRows[1], kAttentionRows[2], kAttentionRows[3], kGdnRows[0],
                    kGdnRows[1], kGdnRows[2], kGdnRows[3]);
        std::printf("# payload: real IQ3_S/IQ4_XS/Q4_K/Q5_K/Q6_K GGML blocks of the shipped artifact "
                    "(tests/core/ggml_dequant_fixture.h)\n");
        std::printf("# timing: hot = back-to-back launches, cold = %zu MiB L2 eviction before every sample; "
                    "bytes = encoded weight bytes only\n",
                    std::size_t(kFlushBytes) >> 20);
        std::printf("# roofline: %.1f GB/s\n", peak_gbs);

        cudaStream_t stream = nullptr;
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        bench::L2FlushBuffer flush(kFlushBytes);

        const std::vector<std::uint16_t> x_host = make_x_host();
        DeviceBuffer x_device(std::size_t(kHidden) * sizeof(std::uint16_t));
        x_device.copy_from_host(x_host.data(), x_device.bytes);
        Tensor x{};
        x.data   = x_device.p;
        x.dtype  = DType::BF16;
        x.ne[0]  = kHidden;
        x.ne[1]  = 1;
        x.ne[2]  = 1;
        x.ne[3]  = 1;
        x.nb[0]  = std::int64_t(sizeof(std::uint16_t));
        x.nb[1]  = std::int64_t(kHidden) * std::int64_t(sizeof(std::uint16_t));
        x.nb[2]  = x.nb[1];
        x.nb[3]  = x.nb[1];

        std::vector<LayerTiming> results;
        results.reserve(kLayerCount);
        int reference_failures = 0;
        int reference_checks   = 0;
        double max_abs_error   = 0.0;
        double max_rel_error   = 0.0;
        for (int layer_index = 0; layer_index < kLayerCount; ++layer_index) {
            const bool attention = kLayers[layer_index].indexed_attention;
            if (attention ? !options.attention : !options.gdn) { continue; }
            LayerTiming timing = run_layer(layer_index, x, x_host, options, flush, stream);
            print_layer(timing);
            reference_checks += timing.reference_checks;
            max_abs_error     = std::max(max_abs_error, timing.max_abs_error);
            max_rel_error     = std::max(max_rel_error, timing.max_relative_error);
            if (!timing.reference_ok) { reference_failures += 1; }
            results.push_back(std::move(timing));
        }

        const Aggregate attention_aggregate = aggregate_for(results, true);
        const Aggregate gdn_aggregate       = aggregate_for(results, false);
        print_aggregate("indexed_attention", attention_aggregate, peak_gbs);
        print_aggregate("gdn", gdn_aggregate, peak_gbs);

        Aggregate token;
        for (const LayerTiming& timing : results) {
            token.calls += 1;
            token.bytes += double(timing.encoded_bytes);
            token.hot_median += timing.hot.median_us;
            token.hot_mean += timing.hot.mean_us;
            token.hot_min += timing.hot.min_us;
            token.cold_median += timing.cold.median_us;
        }
        if (token.calls > 0) {
            std::printf("token calls=%d encoded_MB=%.2f hot_median_us=%.2f hot_mean_us=%.2f hot_min_us=%.2f "
                        "cold_median_us=%.2f gbs_at_median=%.2f\n",
                        token.calls, token.bytes / (1024.0 * 1024.0), token.hot_median, token.hot_mean,
                        token.hot_min, token.cold_median,
                        gbs_of(std::uint64_t(token.bytes), token.hot_median));
            std::printf("# census reference (docs/maintainer/qwen4exp-decode-p4-capture-design.md 6.7): "
                        "48 lin_group launches ~3.68e3 us/token eager, ~3.86e3 us/token wg\n");
        }
        std::printf("qualification=host_reference checks=%d max_abs_error=%.6g max_relative_error=%.6g "
                    "tolerance=4 bf16 ulp result=%s\n",
                    reference_checks, max_abs_error, max_rel_error,
                    reference_failures == 0 ? "PASS" : "FAIL");

        if (!options.csv_out.empty()) { write_csv(options.csv_out, results); }

        CUDA_CHECK(cudaStreamDestroy(stream));
        return reference_failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "ninfer_linear_group_bench: %s\n", error.what());
        return 1;
    }
}
