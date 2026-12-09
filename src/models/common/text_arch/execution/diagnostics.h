#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdlib>

namespace ninfer::models::text_arch::execution {

// A decode layer asks the same diagnostic switches ("is the NaN probe on?") twenty-odd times, and
// `std::getenv` is a linear walk of the environment block: on the sm_89 port that walk was
// measurable against a 0.8 ms layer. The environment is fixed before the first round of a process,
// so each name is looked up once and remembered. Literal call sites are matched by pointer, which
// is why a name that is not a literal (none today) simply falls back to a fresh lookup instead of
// being compared by content. Set-then-read within one process is not supported - every caller of
// this helper is a process-lifetime switch.
inline const char* probe_env(const char* name) {
    struct Entry {
        const char* name;
        const char* value;
    };
    static thread_local Entry cache[48];
    static thread_local int count = 0;
    for (int i = 0; i < count; ++i) {
        if (cache[i].name == name) { return cache[i].value; }
    }
    const char* value = std::getenv(name);
    if (count < 48) {
        cache[count].name  = name;
        cache[count].value = value;
        ++count;
    }
    return value;
}

// Diagnosis (NINFER_NAN_PROBE=1): count the BF16 planes of `value` that hold a NaN, per column, and
// print one line for the pass. A run without the variable set does nothing but return, so a probe
// left in a hot path costs a branch. `layer` is only the label the line carries: it names the
// layer the value belongs to, or a code the caller picked for a value outside the layer loop.
void nan_probe_tensor(const char* tag, const Tensor& value, std::size_t layer, cudaStream_t stream);

// NINFER_QSA_DUMP_LAYER selects one indexed layer by its compact index, or every layer with -1.
[[nodiscard]] bool qsa_dump_wants_layer(int layer);

// Diagnosis: write one plane of a layer as raw bytes plus its stream hash. A plane is addressed by
// the pass's column extent, so a prefill chunk and a decode step write different files and a
// comparison can pick the pass it means instead of racing the last write.
void qsa_dump_tensor(const char* variable, const char* name, const Tensor& value, int layer,
                     std::int32_t columns, cudaStream_t stream);

} // namespace ninfer::models::text_arch::execution
