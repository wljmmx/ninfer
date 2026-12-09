#pragma once

#include "models/common/text_arch/frontend/tool_contract.h"
#include "text/grammar.h"

namespace ninfer::models::text_arch::frontend {
[[nodiscard]] std::unique_ptr<text::GrammarSession>
compile_tool_grammar(text::GrammarCompiler& compiler, const ToolCallOutputContract& contract,
                     std::string_view reasoning_close, std::string_view continuation,
                     const std::optional<OutputConstraint>& body = {});
} // namespace ninfer::models::text_arch::frontend
