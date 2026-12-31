// Host-only unit test for the wide BF16-TC fused HC pair policy (no CUDA device needed).
// task-62: covers the default-ON switches, explicit 0/false opt-outs, the T=9..24 / NG4
// T=25..32 domain, geometry tiling constraints and the workspace layout shared with the kernel
// launcher.

#include "ops/gated_residual/wide_pair_policy.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <utility>

#if defined(_WIN32)
static void set_env(const char* name, const char* value) {
    (void)_putenv_s(name, value == nullptr ? "" : value);
}
#else
static void set_env(const char* name, const char* value) {
    if (value == nullptr) {
        (void)unsetenv(name);
    } else {
        (void)setenv(name, value, 1);
    }
}
#endif

namespace wp = ninfer::ops::detail::hc::wide_policy;

static int failures = 0;
#define CHECK(condition)                                                       \
    do {                                                                       \
        if (!(condition)) {                                                    \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #condition);   \
            ++failures;                                                        \
        }                                                                      \
    } while (0)

int main() {
    set_env("NINFER_HC_BF16TC", nullptr);
    set_env("NINFER_HC_BF16TC_NG4", nullptr);
    set_env("NINFER_HC_BF16TC_FUSE_RED", nullptr);

    // task-62 default ON: wide, NG4 and FUSE_RED are enabled with no environment set.
    CHECK(wp::enabled());
    CHECK(wp::ng4_enabled());
    CHECK(wp::fuse_red_enabled());
    CHECK(wp::max_tokens() == 32);
    CHECK(wp::max_tokens(false) == 24);
    CHECK(wp::max_tokens(true) == 32);
    CHECK(!wp::eligible(8, 2048, 256));
    CHECK(wp::eligible(9, 2048, 256));
    CHECK(wp::eligible(16, 2048, 256));
    CHECK(wp::eligible(24, 2048, 256));
    CHECK(wp::eligible(25, 2048, 256));
    CHECK(wp::eligible(32, 2048, 256));
    CHECK(!wp::eligible(33, 2048, 256));

    // Explicit opt-out spellings on the base switch turn the whole wide route off.
    for (const char* off : {"0", "false", "FALSE", "Off", "off", "no", "NO"}) {
        set_env("NINFER_HC_BF16TC", off);
        CHECK(!wp::enabled());
        CHECK(!wp::ng4_enabled());
        CHECK(!wp::fuse_red_enabled());
        CHECK(wp::max_tokens() == 0);
        CHECK(!wp::eligible(16, 2048, 256));
    }
    // Other non-empty values keep the switch on.
    set_env("NINFER_HC_BF16TC", "true");
    CHECK(wp::enabled());
    CHECK(wp::ng4_enabled());
    CHECK(wp::fuse_red_enabled());
    set_env("NINFER_HC_BF16TC", "1");
    CHECK(wp::enabled());

    // NG4 explicit off keeps the base T=9..24 window; NG4 on extends it to 32.
    set_env("NINFER_HC_BF16TC_NG4", "0");
    CHECK(wp::enabled());
    CHECK(!wp::ng4_enabled());
    CHECK(wp::max_tokens() == 24);
    CHECK(wp::eligible(24, 2048, 256));
    CHECK(!wp::eligible(25, 2048, 256));
    CHECK(!wp::eligible(32, 2048, 256));
    set_env("NINFER_HC_BF16TC_NG4", "false");
    CHECK(!wp::ng4_enabled());
    set_env("NINFER_HC_BF16TC_NG4", "1");
    CHECK(wp::ng4_enabled());
    CHECK(wp::max_tokens() == 32);
    CHECK(wp::eligible(25, 2048, 256));
    CHECK(wp::eligible(32, 2048, 256));
    CHECK(!wp::eligible(33, 2048, 256));

    // FUSE_RED explicit off still runs the wide pair, only without the fused reduce. It cannot
    // be enabled while the base switch is explicitly off.
    set_env("NINFER_HC_BF16TC_FUSE_RED", "0");
    CHECK(wp::enabled());
    CHECK(!wp::fuse_red_enabled());
    CHECK(wp::eligible(16, 2048, 256));
    set_env("NINFER_HC_BF16TC_FUSE_RED", "false");
    CHECK(!wp::fuse_red_enabled());
    set_env("NINFER_HC_BF16TC_FUSE_RED", "1");
    CHECK(wp::fuse_red_enabled());
    set_env("NINFER_HC_BF16TC", "0");
    CHECK(!wp::fuse_red_enabled());
    CHECK(!wp::ng4_enabled());
    CHECK(wp::max_tokens() == 0);
    set_env("NINFER_HC_BF16TC", "1");
    set_env("NINFER_HC_BF16TC_FUSE_RED", nullptr);
    set_env("NINFER_HC_BF16TC_NG4", nullptr);
    CHECK(wp::fuse_red_enabled());
    CHECK(wp::ng4_enabled());

    // Truthiness helper: unset/empty/0/false/off/no are off; other non-empty values are on.
    CHECK(!wp::env_truthy(nullptr));
    CHECK(!wp::env_truthy(""));
    CHECK(!wp::env_truthy("0"));
    CHECK(!wp::env_truthy("false"));
    CHECK(!wp::env_truthy("FALSE"));
    CHECK(!wp::env_truthy("off"));
    CHECK(!wp::env_truthy("no"));
    CHECK(wp::env_truthy("1"));
    CHECK(wp::env_truthy("2"));
    CHECK(wp::env_truthy("true"));

    // Geometry: width multiple of 512 up to 2560, rank multiple of 64 up to 320.
    CHECK(wp::geometry_ok(2048, 256));
    CHECK(wp::geometry_ok(2560, 320));
    CHECK(wp::geometry_ok(512, 64));
    CHECK(wp::geometry_ok(1024, 128));
    CHECK(!wp::geometry_ok(0, 256));
    CHECK(!wp::geometry_ok(1000, 256));
    CHECK(!wp::geometry_ok(3072, 256));
    CHECK(!wp::geometry_ok(2048, 0));
    CHECK(!wp::geometry_ok(2048, 100));
    CHECK(!wp::geometry_ok(2048, 384));
    CHECK(!wp::eligible(16, 1000, 256));
    CHECK(!wp::eligible(16, 2048, 100));

    // Tiling arithmetic shared with the down/reduce kernels.
    CHECK(wp::bf_cps(2048) == 4);
    CHECK(wp::bf_nkc(2048) == 16);
    CHECK(wp::bf_cps(2560) == 5);
    CHECK(wp::bf_nkc(2560) == 20);
    CHECK(wp::part_bytes(16, 2048, 256) == 16u * 16u * 260u * sizeof(float));
    CHECK(wp::lo_bytes(16, 256) == 16u * 256u * sizeof(std::uint16_t));
    CHECK(wp::workspace_bytes(16, 2048, 256) ==
          wp::part_bytes(16, 2048, 256) + wp::lo_bytes(16, 256));
    CHECK(wp::workspace_bytes(16, 2048, 256) % 256 == 0);
    for (int tokens : {9, 16, 17, 24, 25, 32}) {
        for (const auto& [width, rank] :
             {std::pair{2048, 256}, std::pair{2560, 320}, std::pair{512, 64}}) {
            CHECK(wp::workspace_bytes(tokens, width, rank) > 0);
            CHECK(wp::workspace_bytes(tokens, width, rank) % 256 == 0);
        }
    }
    CHECK(wp::workspace_bytes(0, 2048, 256) == 0);
    CHECK(wp::workspace_bytes(16, 1000, 256) == 0);

    set_env("NINFER_HC_BF16TC", nullptr);
    set_env("NINFER_HC_BF16TC_NG4", nullptr);
    set_env("NINFER_HC_BF16TC_FUSE_RED", nullptr);

    if (failures == 0) { std::printf("fused wide policy: ok\n"); }
    return failures == 0 ? 0 : 1;
}
