#pragma once

#include "models/common/text_arch/frontend/tokenizer.h"
#include "text/jinja.h"

#include "models/common/text_arch/frontend/prepared_prompt.h"
#include <ninfer/types.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ninfer::models::text_arch::frontend {

inline constexpr std::string_view kCanonicalReasoningCloseSerialization = "\n</think>\n\n";

struct ToolCall {
    std::string id;
    std::string name;
    std::string arguments_json;
};

enum class ChatPartKind {
    Text,
    Image,
    Video,
};

enum class Modality : std::uint8_t {
    Image = 1,
    Video = 2,
};

struct MediaPlaceholderByteSpec {
    text::ByteSpan bytes;
    Modality modality      = Modality::Image;
    std::size_t item_index = 0;
};

struct MediaTokenRunByteSpec {
    text::ByteSpan bytes;
    Modality modality       = Modality::Image;
    std::size_t item_index  = 0;
    std::size_t frame_index = 0;
};

struct MediaData {
    std::vector<std::uint8_t> bytes;
    std::string media_type;
    std::string source_name;
    ImageResizePolicy image_resize_policy = ImageResizePolicy::Downsize;
};

struct ChatPart {
    ChatPartKind kind = ChatPartKind::Text;
    std::string text;
    MediaData media;

    static ChatPart text_part(std::string value) {
        ChatPart part;
        part.text = std::move(value);
        return part;
    }

    static ChatPart image(MediaData value) {
        ChatPart part;
        part.kind  = ChatPartKind::Image;
        part.media = std::move(value);
        return part;
    }

    static ChatPart video(MediaData value) {
        ChatPart part;
        part.kind  = ChatPartKind::Video;
        part.media = std::move(value);
        return part;
    }
};

struct ChatMessage {
    ChatRole role = ChatRole::User;
    std::vector<ChatPart> parts;
    std::string reasoning_content;
    std::vector<ToolCall> tool_calls;
    std::string tool_call_id;

    [[nodiscard]] bool has_media() const noexcept;
};

// Request history carries tool arguments as an opaque JSON string. Empty arguments mean an empty
// object; anything that is not one JSON object is invalid input, reported with its history path.
[[nodiscard]] nlohmann::ordered_json parse_tool_history_arguments(std::string_view arguments,
                                                                  std::string_view name,
                                                                  std::size_t message_index,
                                                                  std::size_t call_index);

struct ChatRenderOptions {
    PromptContinuationMode continuation = PromptContinuationMode::NewAssistantTurn;
    // Internal renderer control used by frontend qualification. Product PromptInput always
    // selects either a new assistant turn or continuation of the final assistant.
    bool add_generation_prompt = true;
    std::optional<bool> enable_thinking;
    std::optional<ReasoningEffort> reasoning_effort;
    std::optional<bool> preserve_thinking;
    std::string chat_template_kwargs_json;
    bool add_vision_id = false;
    std::vector<std::string> tool_jsons;
    std::vector<PromptCacheMarker> cache_markers;
};

struct RewriteCheckpointByteSpec {
    RewriteCheckpointKind kind = RewriteCheckpointKind::TurnClosure;
    std::size_t offset         = 0;
    // A proven earlier content boundary may share the input recovery state with Shared.
    // offset remains the typed rewrite boundary in the serialized conversation.
    std::size_t recovery_offset = 0;
};

struct RenderedChat {
    std::string text;
    std::string continuation_content;
    std::vector<text::ByteSpan> literal_spans;
    bool starts_in_reasoning = false;
    std::vector<MediaPlaceholderByteSpec> media_placeholders;
    std::vector<MediaTokenRunByteSpec> media_token_runs;
    std::optional<RewriteCheckpointByteSpec> rewrite_checkpoint;
    std::vector<std::size_t> rewrite_execution_boundaries;
    // Index n is the exact byte frontier after serializing the first n input messages. A missing
    // value means the template has no independent boundary there (for example, before a leading
    // instruction message folded into the system preamble).
    std::vector<std::optional<std::size_t>> message_boundaries;
    // One rendered byte boundary per requested cache marker.
    std::vector<std::optional<std::size_t>> cache_boundaries;
};

class CompiledChatTemplate {
public:
    [[nodiscard]] static CompiledChatTemplate
    resolve(std::string_view source, std::string source_name = "chat_template.jinja",
            nlohmann::ordered_json special_tokens = nlohmann::ordered_json::object());
    [[nodiscard]] RenderedChat render(const std::vector<ChatMessage>& messages,
                                      ChatRenderOptions options         = {},
                                      const PreparationControl& control = {}) const;
    // Qwen4-35B-A3B (the new family): its template writes the generation prompt as
    // `assistant\n<think>` and history as `<think>REASONING</think>CONTENT` with NO newlines
    // around the close marker (Strata serve/qwen4_dialect.py, checked against the official
    // template). The generic Qwen3.8/27B template uses `<think>\n...\n</think>\n\n` instead;
    // a constrained decode must not require the canonical newline-decorated close here.
    [[nodiscard]] bool qwen4_plain_think_close() const noexcept { return qwen4_plain_think_close_; }

private:
    CompiledChatTemplate(text::JinjaTemplate compiled, nlohmann::ordered_json special_tokens,
                         bool qwen4_plain_think_close)
        : compiled_(std::move(compiled)), special_tokens_(std::move(special_tokens)),
          qwen4_plain_think_close_(qwen4_plain_think_close) {}

    text::JinjaTemplate compiled_;
    nlohmann::ordered_json special_tokens_;
    bool qwen4_plain_think_close_ = false;
};

} // namespace ninfer::models::text_arch::frontend
