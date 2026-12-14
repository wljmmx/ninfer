// The host half of the vendored `strata/kernels/pdl.hpp`. Upstream keeps it in its own translation
// unit next to the verify window's recorder; the pack drafter only uses `launch_pdl` as an ordinary
// launcher, so this is a plain "PDL never engages" implementation. sm_89 (the RTX 4090 this engine
// targets) is below the sm_90 programmatic-dependent-launch floor anyway, so the behavior here is
// the reference's behavior on this device: every launch is ordinary.
#include "strata/kernels/pdl.hpp"

namespace strata::kernels {

bool& pdl_scope() {
    static bool scope = false;
    return scope;
}

bool pdl_supported() { return false; }

bool pdl_launch_ok(const void*, cudaStream_t) { return false; }

} // namespace strata::kernels
