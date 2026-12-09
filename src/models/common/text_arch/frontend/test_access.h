#pragma once

#include "models/common/text_arch/frontend/frontend.h"
#include "models/common/text_arch/frontend/resources.h"
#include "models/common/text_arch/frontend/prepared_prompt.h"

namespace ninfer::models::text_arch {

class FrontendTestAccess {
public:
    [[nodiscard]] static const PreparedPromptData& inspect(const PreparedPrompt& prompt);
};

} // namespace ninfer::models::text_arch
