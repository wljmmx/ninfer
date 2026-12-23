// Task-72: the experimental residency env is parsed as an explicit mode, never as a boolean.
// Only "1" selects the q8_q8 transcode path and only "2" selects raw resident GGML Q8_0.

#include "models/common/text_arch/load/mtp_resident_policy.h"

#include <cstdio>
#include <string_view>

namespace {

using ninfer::models::text_arch::loading::MtpResidentExpertMode;
using ninfer::models::text_arch::loading::parse_mtp_resident_expert_mode;

int failures = 0;

void expect(std::string_view value, MtpResidentExpertMode expected, const char* what) {
    if (parse_mtp_resident_expert_mode(value) == expected) { return; }
    std::fprintf(stderr, "FAIL [mtp_resident_policy] %s\n", what);
    ++failures;
}

} // namespace

int main() {
    expect({}, MtpResidentExpertMode::Off, "empty is default off");
    expect("0", MtpResidentExpertMode::Off, "0 is off");
    expect("1", MtpResidentExpertMode::Q8G32, "1 selects q8_g32 transcode");
    expect("2", MtpResidentExpertMode::RawGgmlQ8, "2 selects raw GGML Q8_0");
    expect("3", MtpResidentExpertMode::Off, "unknown integer is off");
    expect("10", MtpResidentExpertMode::Off, "10 is not boolean-on");
    expect("ggml", MtpResidentExpertMode::Off, "names are not modes");
    if (failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    std::printf("mtp resident policy: off/1=transcode/2=raw GGML Q8_0\n");
    return 0;
}
