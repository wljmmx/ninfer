#include "ops/linear/linear_test_common.h"

#include <array>
#include <exception>
#include <iostream>

namespace {

using namespace ninfer::test::linear;

constexpr Invocation a16(std::int32_t t) { return {t}; }

constexpr Invocation convenience(std::int32_t t) { return {t, CallForm::A16Convenience}; }

// Same public Op, replayed through a captured CUDA graph and verified twice against the FP64
// oracle (the second replay negates the activation), so the route is checked in the mode the
// engine actually runs it in. Used here for the routes this batch introduced or re-bounded.
constexpr Invocation graph(std::int32_t t) {
    return {t, CallForm::Policy, ninfer::ops::LinearPolicy::A16Only, true};
}

int q5_a16_conformance() {
    int failures = 0;

    constexpr std::array kN1024K5120Full{convenience(1), graph(1),   graph(2),  graph(7),
                                         graph(13),      graph(23),  graph(40), graph(75),
                                         graph(100),     graph(128), graph(176)};
    failures += run_shape("Q5_A16", ActivationCompute::A16, make_q5_g64_fp16_weight,
                          {1024, 5120, 151U, Comparison::Full, true, kN1024K5120Full});

    constexpr std::array kN1024K5120{
        a16(8),    a16(9),    a16(15),   a16(16),   a16(17),   a16(31),  a16(32),   a16(33),
        a16(63),   a16(64),   a16(65),   a16(79),   a16(80),   a16(81),  a16(111),  a16(112),
        a16(113),  a16(159),  a16(160),  a16(161),  a16(479),  a16(480), a16(481),  a16(512),
        a16(639),  a16(640),  a16(641),  a16(767),  a16(768),  a16(769), a16(1024), a16(1279),
        a16(1280), a16(1281), a16(1343), a16(1344), a16(1345), a16(2048)};
    failures += run_shape("Q5_A16", ActivationCompute::A16, make_q5_g64_fp16_weight,
                          {1024, 5120, 151U, Comparison::Sampled, false, kN1024K5120});

    constexpr std::array kN6144K5120Full{graph(1),   graph(4),   graph(7),  graph(13),
                                         graph(19),  graph(27),  graph(48), graph(96),
                                         graph(161), graph(193), graph(480)};
    failures += run_shape("Q5_A16", ActivationCompute::A16, make_q5_g64_fp16_weight,
                          {6144, 5120, 157U, Comparison::Full, true, kN6144K5120Full});

    constexpr std::array kN6144K5120{a16(2),   a16(3),   a16(5),   a16(8),   a16(9),    a16(15),
                                     a16(16),  a16(17),  a16(23),  a16(24),  a16(25),   a16(31),
                                     a16(32),  a16(33),  a16(159), a16(160), a16(191),  a16(192),
                                     a16(383), a16(384), a16(385), a16(447), a16(448),  a16(449),
                                     a16(512), a16(671), a16(672), a16(673), a16(1024), a16(2048)};
    failures += run_shape("Q5_A16", ActivationCompute::A16, make_q5_g64_fp16_weight,
                          {6144, 5120, 157U, Comparison::Sampled, false, kN6144K5120});

    constexpr std::array kN7168K5120Full{graph(1),   graph(3),   graph(7),  graph(13),
                                         graph(19),  graph(27),  graph(48), graph(113),
                                         graph(144), graph(193), graph(480)};
    failures += run_shape("Q5_A16", ActivationCompute::A16, make_q5_g64_fp16_weight,
                          {7168, 5120, 163U, Comparison::Full, true, kN7168K5120Full});

    constexpr std::array kN7168K5120{
        a16(2),   a16(4),   a16(5),   a16(8),   a16(9),   a16(15),   a16(16),  a16(17),
        a16(23),  a16(24),  a16(25),  a16(31),  a16(32),  a16(33),   a16(95),  a16(96),
        a16(97),  a16(127), a16(128), a16(129), a16(191), a16(192),  a16(383), a16(384),
        a16(385), a16(512), a16(575), a16(576), a16(577), a16(1024), a16(2048)};
    failures += run_shape("Q5_A16", ActivationCompute::A16, make_q5_g64_fp16_weight,
                          {7168, 5120, 163U, Comparison::Sampled, false, kN7168K5120});

    constexpr std::array kN5120K6144Full{graph(1),  graph(4),  graph(7),  graph(13),  graph(24),
                                         graph(40), graph(56), graph(80), graph(144), graph(193)};
    failures += run_shape("Q5_A16", ActivationCompute::A16, make_q5_g64_fp16_weight,
                          {5120, 6144, 169U, Comparison::Full, true, kN5120K6144Full});

    constexpr std::array kN5120K6144{a16(2),   a16(3),   a16(5),   a16(8),    a16(9),   a16(15),
                                     a16(16),  a16(17),  a16(31),  a16(32),   a16(33),  a16(47),
                                     a16(48),  a16(49),  a16(63),  a16(64),   a16(65),  a16(127),
                                     a16(128), a16(129), a16(159), a16(160),  a16(161), a16(255),
                                     a16(256), a16(257), a16(512), a16(1024), a16(2048)};
    failures += run_shape("Q5_A16", ActivationCompute::A16, make_q5_g64_fp16_weight,
                          {5120, 6144, 169U, Comparison::Sampled, false, kN5120K6144});

    constexpr std::array kN5120K17408Full{graph(1),  graph(4),  graph(7),  graph(13),  graph(20),
                                          graph(28), graph(40), graph(80), graph(144), graph(193)};
    failures += run_shape("Q5_A16", ActivationCompute::A16, make_q5_g64_fp16_weight,
                          {5120, 17408, 175U, Comparison::Full, true, kN5120K17408Full});

    constexpr std::array kN5120K17408{a16(2),   a16(3),   a16(5),   a16(8),    a16(9),   a16(15),
                                      a16(16),  a16(17),  a16(23),  a16(24),   a16(25),  a16(31),
                                      a16(32),  a16(33),  a16(47),  a16(48),   a16(49),  a16(127),
                                      a16(128), a16(129), a16(159), a16(160),  a16(161), a16(255),
                                      a16(256), a16(257), a16(512), a16(1024), a16(2048)};
    failures += run_shape("Q5_A16", ActivationCompute::A16, make_q5_g64_fp16_weight,
                          {5120, 17408, 175U, Comparison::Sampled, false, kN5120K17408});

    constexpr std::array kN1152K1152Full{graph(4),   graph(12),  graph(40),  graph(100),
                                         graph(160), graph(640), graph(1156)};
    failures += run_shape("Q5_A16", ActivationCompute::A16, make_q5_g64_fp16_weight,
                          {1152, 1152, 181U, Comparison::Full, true, kN1152K1152Full});

    constexpr std::array kN1152K1152{
        a16(8),   a16(60),  a16(64),  a16(68),   a16(124),  a16(128),  a16(132),  a16(512),
        a16(572), a16(576), a16(580), a16(1024), a16(1148), a16(1152), a16(2048), a16(131072)};
    failures += run_shape("Q5_A16", ActivationCompute::A16, make_q5_g64_fp16_weight,
                          {1152, 1152, 181U, Comparison::Sampled, false, kN1152K1152});

    constexpr std::array kN1152K4304Full{graph(4),   graph(12),  graph(40),  graph(56),
                                         graph(80),  graph(116), graph(320), graph(512),
                                         graph(704), graph(1280)};
    failures += run_shape("Q5_A16", ActivationCompute::A16, make_q5_g64_fp16_weight,
                          {1152, 4304, 187U, Comparison::Full, true, kN1152K4304Full});

    constexpr std::array kN1152K4304{
        a16(8),    a16(28),   a16(32),   a16(36),   a16(44),   a16(48),    a16(52),
        a16(60),   a16(64),   a16(68),   a16(92),   a16(96),   a16(100),   a16(284),
        a16(288),  a16(292),  a16(444),  a16(448),  a16(452),  a16(572),   a16(576),
        a16(580),  a16(668),  a16(672),  a16(676),  a16(1024), a16(1148),  a16(1152),
        a16(1156), a16(1532), a16(1536), a16(1540), a16(2048), a16(131072)};
    failures += run_shape("Q5_A16", ActivationCompute::A16, make_q5_g64_fp16_weight,
                          {1152, 4304, 187U, Comparison::Sampled, false, kN1152K4304});

    // Qwen4Exp (hidden 2560): the GDN value [6144,2560] and output [2560,6144] Q5 projections.
    // Both take the shape-generic Q5 routes this file already covers at K=5120/6144, so the checks
    // pin the shape admission and the small-T/large-T hand-off at K=2560.
    constexpr std::array kN6144K2560Full{graph(1),  graph(2),  graph(3),  graph(4),  graph(5),
                                         graph(8),  graph(9),  graph(16), graph(17), graph(32),
                                         graph(64), graph(128)};
    failures += run_shape("Q5_A16", ActivationCompute::A16, make_q5_g64_fp16_weight,
                          {6144, 2560, 197U, Comparison::Full, true, kN6144K2560Full});

    constexpr std::array kN6144K2560{a16(192), a16(256), a16(320), a16(384),
                                     a16(512), a16(1024), a16(2048)};
    failures += run_shape("Q5_A16", ActivationCompute::A16, make_q5_g64_fp16_weight,
                          {6144, 2560, 197U, Comparison::Sampled, false, kN6144K2560});

    constexpr std::array kN2560K6144Full{graph(1),  graph(2),  graph(3),  graph(4),  graph(5),
                                         graph(8),  graph(9),  graph(16), graph(17), graph(32),
                                         graph(64), graph(128)};
    failures += run_shape("Q5_A16", ActivationCompute::A16, make_q5_g64_fp16_weight,
                          {2560, 6144, 199U, Comparison::Full, true, kN2560K6144Full});

    constexpr std::array kN2560K6144{a16(192), a16(256), a16(320), a16(384),
                                     a16(512), a16(1024), a16(2048)};
    failures += run_shape("Q5_A16", ActivationCompute::A16, make_q5_g64_fp16_weight,
                          {2560, 6144, 199U, Comparison::Sampled, false, kN2560K6144});

    // Qwen4Exp (hidden 2560) QSA: the artifact stores this layer's value projection in Q5, not Q4,
    // as [512,2560]. N = 512 is a whole number of 64-row tiles, so the two shape-generic routes
    // the sibling GDN value [6144,2560] uses admit it unchanged.
    constexpr std::array kN512K2560Full{graph(1),  graph(2),  graph(3),  graph(4),  graph(5),
                                        graph(8),  graph(9),  graph(16), graph(17), graph(32),
                                        graph(64), graph(128)};
    failures += run_shape("Q5_A16", ActivationCompute::A16, make_q5_g64_fp16_weight,
                          {512, 2560, 227U, Comparison::Full, true, kN512K2560Full});

    constexpr std::array kN512K2560{a16(192), a16(256), a16(320), a16(384),
                                    a16(512), a16(1024), a16(2048)};
    failures += run_shape("Q5_A16", ActivationCompute::A16, make_q5_g64_fp16_weight,
                          {512, 2560, 227U, Comparison::Sampled, false, kN512K2560});

    // Qwen4Exp vocabulary head [248320,2560]: the artifact's largest Q5 matrix (398 MiB of codes
    // and high bits) and the one projection that runs on every decoded token. 248320 = 64 * 3880 =
    // 8 * 31040, so neither shape-generic route has a partial row tile to mask, and K = 2560 is 40
    // whole 64-wide K groups equal to the stored padded K. The token counts walk the SIMT/MMA
    // hand-off (8 then 9), both 128-column rungs of the row-tiled MMA, and the 512-column wave with
    // its one-column tail; every case replays through a captured graph, which is how decode runs
    // the head. Sampling keeps the FP64 oracle to 32 rows x 32 columns, but the sample is inclusive
    // of row n-1, i.e. the last row of the final 64-row tile.
    constexpr std::array kN248320K2560{graph(1),   graph(2),   graph(7),   graph(8),   graph(9),
                                       graph(16),  graph(17),  graph(64),  graph(127), graph(128),
                                       graph(129), graph(511), graph(512), graph(513)};
    failures += run_shape("Q5_A16", ActivationCompute::A16, make_q5_g64_fp16_weight,
                          {248320, 2560, 233U, Comparison::Sampled, true, kN248320K2560});

    // Qwen4-35B vocabulary head [248320,2048]: the mirror of the 2560 head above at the 35B
    // hidden size. 248320 = 64 * 3880 has no partial row tile and K = 2048 = 32 whole 64-wide
    // groups equals the stored padded K, so the same two shape-generic routes admit it; the
    // token counts walk the SIMT/MMA hand-off (8 then 9), both 128-column rungs of the
    // row-tiled MMA, and the 512-column wave with its one-column tail, every case replaying
    // through a captured graph (how decode runs the head). This is the only full-vocabulary
    // projection in the 35B artifact, so a route that is wrong only for K = 2048 shows up here
    // against the FP64 oracle. Sampling keeps the oracle to 32 rows x 32 columns, inclusive of
    // row n-1 (last row of the final 64-row tile).
    constexpr std::array kN248320K2048{graph(1),   graph(2),   graph(7),   graph(8),   graph(9),
                                       graph(16),  graph(17),  graph(64),  graph(127), graph(128),
                                       graph(129), graph(511), graph(512), graph(513)};
    failures += run_shape("Q5_A16", ActivationCompute::A16, make_q5_g64_fp16_weight,
                          {248320, 2048, 251U, Comparison::Sampled, true, kN248320K2048});

    // Qwen4Exp PLE: the n-gram projection is one [12800,2560] parent - the four key streams in
    // rows [0,10240) and the shared value in [10240,12800) - so the gate reads both Op views from a
    // single Linear. 12800 = 64 * 200 and K = 2560 is 40 whole 64-wide groups, so the shape-generic
    // SIMT/MMA pair admits it with no partial row tile. The token counts pin the SIMT/MMA hand-off
    // (8 then 9), both 128-column rungs, and the 512-column wave; sampling keeps the FP64 oracle to
    // 32 rows x 32 columns, inclusive of row n-1.
    constexpr std::array kN12800K2560{graph(1),   graph(2),   graph(7),   graph(8),   graph(9),
                                      graph(16),  graph(17),  graph(64),  graph(128), graph(129),
                                      graph(192), graph(512)};
    failures += run_shape("Q5_A16", ActivationCompute::A16, make_q5_g64_fp16_weight,
                          {12800, 2560, 241U, Comparison::Sampled, true, kN12800K2560});

    return failures;
}

} // namespace

int main() {
    if (!ninfer::test::linear::cuda_available()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }

    try {
        const int failures = q5_a16_conformance();
        std::cout << (failures == 0 ? "OK" : "FAIL") << " Q5_A16 Linear\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "Q5_A16 Linear: " << error.what() << '\n';
        return 1;
    }
}
