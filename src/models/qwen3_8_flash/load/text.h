#pragma once

#include "models/load_rules.h"
#include "models/common/text_arch/load/bindings.h"

#include <string>

namespace ninfer::models::qwen3_8_flash::loading {

// This family's low-rank correction around one grouped stream norm. `inject` writes the streams back,
// which the final correction does without: it feeds the head instead.
[[nodiscard]] text_arch::HcWeights bind_hc(text_arch::loading::Bindings& bindings,
                                         const text_arch::TextConfig& config,
                                         const std::string& prefix, bool inject);

// The table the shared binder asks for when the artifact belongs to this family. It is one static
// record: the spellings are the artifact's, not a checkpoint's.
[[nodiscard]] const TextBindingRules& binding_rules() noexcept;

} // namespace ninfer::models::qwen3_8_flash::loading
