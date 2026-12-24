"""Anthropic Messages (`/v1/messages`) request normalization for DSV41.

This is an adapter onto the same model template / engine pipeline as the
OpenAI endpoints.  Supported in phase 2: text, thinking blocks, tool_use /
tool_result history, function tools (auto/none), stop sequences, streaming
events.  Image blocks are rejected until their bridge is wired through this
endpoint; named/required tool choices are rejected rather than approximated.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from .chat import (
    collect_image_urls,
    normalize_messages,
    normalize_tool_choice,
    normalize_tools,
    resolve_template_kwargs,
    thinking_enabled,
)
from .errors import ApiError, TemplateRenderError
from .vision import VisionError, build_dsi, find_image_token_id, read_image_source


@dataclass
class AnthropicPrepared:
    model: str
    prompt_ids: list[int]
    params: Any  # GenerationParams, filled by the server
    thinking: bool
    tools_enabled: bool
    stop: list[str]
    stream: bool
    max_tokens: int | None
    image_file: str | None = None


def _bad(message: str, *, param: str | None = None, code: str = "invalid_request_error") -> ApiError:
    return ApiError(400, message, error_type="invalid_request_error", code=code, param=param)


def _text_blocks(content: Any, *, param: str, allow_image: bool = False) -> list[dict]:
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content else []
    if not isinstance(content, list):
        raise _bad(f"{param} must be a string or an array of content blocks", param=param)
    blocks: list[dict] = []
    for i, block in enumerate(content):
        if not isinstance(block, dict):
            raise _bad(f"{param}[{i}] must be an object", param=f"{param}[{i}]")
        kind = block.get("type")
        if kind == "text":
            text = block.get("text")
            if not isinstance(text, str):
                raise _bad(f"{param}[{i}].text must be a string", param=f"{param}[{i}].text")
            blocks.append({"type": "text", "text": text})
        elif kind in ("image", "image_url") and allow_image:
            raise _bad("image content is not supported on /v1/messages in this phase",
                       param=f"{param}[{i}]", code="vision_not_supported")
        else:
            raise ApiError(400, f"content block type {kind!r} is not supported",
                           error_type="invalid_request_error", code="unsupported_content_block",
                           param=f"{param}[{i}]")
    return blocks


def _tool_result_content(content: Any, *, param: str) -> Any:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        blocks = []
        for i, block in enumerate(content):
            if not isinstance(block, dict) or block.get("type") != "text":
                if isinstance(block, dict) and block.get("type") in ("image", "image_url"):
                    raise ApiError(400, "image blocks in tool_result are not supported in this phase",
                                   error_type="invalid_request_error", code="vision_not_supported",
                                   param=f"{param}[{i}]")
                raise _bad(f"{param}[{i}] must be a text block", param=f"{param}[{i}]")
            text = block.get("text")
            if not isinstance(text, str):
                raise _bad(f"{param}[{i}].text must be a string", param=f"{param}[{i}].text")
            blocks.append({"type": "text", "text": text})
        return blocks
    raise _bad(f"{param} must be a string or an array of text blocks", param=param)


def _convert_messages(raw: Any, *, allow_images: bool = False) -> list[dict]:
    if isinstance(raw, str):
        return [{"role": "user", "content": raw}]
    if not isinstance(raw, list) or not raw:
        raise _bad("messages must be a non-empty array", param="messages")
    out: list[dict] = []
    for i, message in enumerate(raw):
        param = f"messages[{i}]"
        if not isinstance(message, dict):
            raise _bad(f"{param} must be an object", param=param)
        role = message.get("role")
        if role not in ("user", "assistant"):
            raise _bad(f"{param}.role must be 'user' or 'assistant'", param=f"{param}.role")
        content = message.get("content")
        if role == "user":
            if isinstance(content, str):
                out.append({"role": "user", "content": content})
                continue
            if not isinstance(content, list):
                raise _bad(f"{param}.content must be a string or an array", param=f"{param}.content")
            pending_user: list[dict] = []
            for j, block in enumerate(content):
                bp = f"{param}.content[{j}]"
                if not isinstance(block, dict):
                    raise _bad(f"{bp} must be an object", param=bp)
                kind = block.get("type")
                if kind == "text":
                    text = block.get("text")
                    if not isinstance(text, str):
                        raise _bad(f"{bp}.text must be a string", param=f"{bp}.text")
                    pending_user.append({"type": "text", "text": text})
                elif kind == "tool_result":
                    if pending_user:
                        out.append({"role": "user", "content": pending_user})
                        pending_user = []
                    tool_use_id = block.get("tool_use_id")
                    if not isinstance(tool_use_id, str) or not tool_use_id:
                        raise _bad(f"{bp}.tool_use_id must be a non-empty string",
                                   param=f"{bp}.tool_use_id")
                    out.append({
                        "role": "tool",
                        "tool_call_id": tool_use_id,
                        "content": _tool_result_content(block.get("content"), param=f"{bp}.content"),
                    })
                elif kind in ("image", "image_url"):
                    if not allow_images:
                        raise ApiError(
                            400,
                            "image content on /v1/messages requires --mmproj; this service was started without vision",
                            error_type="invalid_request_error", code="vision_not_supported", param=bp,
                        )
                    url = None
                    if kind == "image":
                        source = block.get("source")
                        if isinstance(source, dict):
                            if source.get("type") == "base64":
                                media = source.get("media_type")
                                data = source.get("data")
                                if isinstance(media, str) and media and isinstance(data, str) and data:
                                    url = f"data:{media};base64,{data}"
                            elif source.get("type") == "url":
                                candidate = source.get("url")
                                if isinstance(candidate, str) and candidate:
                                    url = candidate
                    else:
                        image_url = block.get("image_url")
                        if isinstance(image_url, dict):
                            url = image_url.get("url")
                        elif isinstance(image_url, str):
                            url = image_url
                    if not isinstance(url, str) or not url:
                        raise _bad(f"{bp} must have a base64/url image source", param=bp)
                    pending_user.append({"type": "image_url", "image_url": {"url": url}})
                else:
                    raise ApiError(400, f"content block type {kind!r} is not supported",
                                   error_type="invalid_request_error", code="unsupported_content_block",
                                   param=bp)
            if pending_user:
                out.append({"role": "user", "content": pending_user})
        else:
            if isinstance(content, str):
                out.append({"role": "assistant", "content": content})
                continue
            if not isinstance(content, list):
                raise _bad(f"{param}.content must be a string or an array", param=f"{param}.content")
            texts: list[str] = []
            calls: list[dict] = []
            reasoning: list[str] = []
            for j, block in enumerate(content):
                bp = f"{param}.content[{j}]"
                if not isinstance(block, dict):
                    raise _bad(f"{bp} must be an object", param=bp)
                kind = block.get("type")
                if kind == "text":
                    text = block.get("text")
                    if not isinstance(text, str):
                        raise _bad(f"{bp}.text must be a string", param=f"{bp}.text")
                    texts.append(text)
                elif kind == "tool_use":
                    name = block.get("name")
                    if not isinstance(name, str) or not name:
                        raise _bad(f"{bp}.name must be a non-empty string", param=f"{bp}.name")
                    call_id = block.get("id")
                    if not isinstance(call_id, str) or not call_id:
                        raise _bad(f"{bp}.id must be a non-empty string", param=f"{bp}.id")
                    arguments = block.get("input", {})
                    if arguments is None:
                        arguments = {}
                    if not isinstance(arguments, dict):
                        raise _bad(f"{bp}.input must be an object", param=f"{bp}.input")
                    calls.append({"id": call_id, "type": "function",
                                  "function": {"name": name, "arguments": arguments}})
                elif kind == "thinking":
                    text = block.get("thinking", "")
                    if not isinstance(text, str):
                        raise _bad(f"{bp}.thinking must be a string", param=f"{bp}.thinking")
                    reasoning.append(text)
                elif kind in ("redacted_thinking",):
                    continue
                else:
                    raise ApiError(400, f"content block type {kind!r} is not supported",
                                   error_type="invalid_request_error", code="unsupported_content_block",
                                   param=bp)
            msg: dict[str, Any] = {"role": "assistant", "content": "".join(texts)}
            if reasoning:
                msg["reasoning_content"] = "".join(reasoning)
            if calls:
                msg["tool_calls"] = calls
            out.append(msg)
    if not out:
        raise _bad("messages must contain at least one message", param="messages")
    return out


def _convert_tools(raw: Any) -> list[dict] | None:
    if raw is None:
        return None
    if not isinstance(raw, list):
        raise _bad("tools must be an array", param="tools")
    converted: list[dict] = []
    for i, tool in enumerate(raw):
        param = f"tools[{i}]"
        if not isinstance(tool, dict):
            raise _bad(f"{param} must be an object", param=param)
        name = tool.get("name")
        if not isinstance(name, str) or not name:
            raise _bad(f"{param}.name must be a non-empty string", param=f"{param}.name")
        description = tool.get("description")
        if description is not None and not isinstance(description, str):
            raise _bad(f"{param}.description must be a string", param=f"{param}.description")
        schema = tool.get("input_schema", {"type": "object", "properties": {}})
        if schema is None:
            schema = {"type": "object", "properties": {}}
        if not isinstance(schema, dict):
            raise _bad(f"{param}.input_schema must be an object", param=f"{param}.input_schema")
        function: dict[str, Any] = {"name": name, "parameters": schema}
        if description is not None:
            function["description"] = description
        converted.append({"type": "function", "function": function})
    return normalize_tools(converted)


def _convert_tool_choice(raw: Any, *, has_tools: bool) -> str:
    if raw is None:
        return "auto"
    if isinstance(raw, str):
        if raw in ("auto", "none"):
            return raw
        raise ApiError(400, "tool_choice must be {type:auto}, {type:none}, or omitted",
                       error_type="invalid_request_error", code="unsupported_tool_choice",
                       param="tool_choice")
    if not isinstance(raw, dict):
        raise _bad("tool_choice must be an object", param="tool_choice")
    kind = raw.get("type")
    if kind == "auto":
        return "auto"
    if kind == "none":
        return "none"
    if kind in ("any", "tool"):
        raise ApiError(400, "tool_choice any/tool is not supported in this phase",
                       error_type="invalid_request_error", code="unsupported_tool_choice",
                       param="tool_choice")
    raise ApiError(400, f"tool_choice.type {kind!r} is not supported",
                   error_type="invalid_request_error", code="unsupported_tool_choice",
                   param="tool_choice")


def _stop_sequences(body: dict, *, limit: int, max_chars: int) -> list[str]:
    raw = body.get("stop_sequences")
    if raw is None:
        return []
    if not isinstance(raw, list) or not all(isinstance(x, str) for x in raw):
        raise _bad("stop_sequences must be an array of strings", param="stop_sequences")
    values = [x for x in raw if x]
    if len(values) > limit:
        raise _bad(f"at most {limit} stop sequences are supported", param="stop_sequences")
    if any(len(x) > max_chars for x in values):
        raise _bad(f"each stop sequence must be at most {max_chars} characters", param="stop_sequences")
    return values


def _system_text(system: Any) -> str:
    if system is None:
        return ""
    if isinstance(system, str):
        return system
    if isinstance(system, list):
        parts = []
        for i, block in enumerate(system):
            if not isinstance(block, dict) or block.get("type") != "text":
                raise _bad(f"system[{i}] must be a text block", param=f"system[{i}]")
            text = block.get("text")
            if not isinstance(text, str):
                raise _bad(f"system[{i}].text must be a string", param=f"system[{i}].text")
            parts.append(text)
        return "\n\n".join(parts)
    raise _bad("system must be a string or an array of text blocks", param="system")


def _model_id(body: dict, config) -> str:
    model = body.get("model")
    if model is None:
        return config.model_id
    if not isinstance(model, str) or not model:
        raise _bad("model must be a non-empty string", param="model")
    if model != config.model_id:
        raise ApiError(404, f"model '{model}' not found", error_type="invalid_request_error",
                       code="not_found", param="model")
    return model


def prepare_anthropic(ctx, body: dict, *, count_tokens: bool = False) -> AnthropicPrepared:
    config = ctx.config
    model = _model_id(body, config)
    allow_images = config.mmproj is not None
    messages = _convert_messages(body.get("messages"), allow_images=allow_images)
    system = _system_text(body.get("system"))
    if system:
        messages = [{"role": "system", "content": system}] + messages

    tools = _convert_tools(body.get("tools"))
    choice = _convert_tool_choice(body.get("tool_choice"), has_tools=bool(tools))
    if choice == "none":
        tools = None

    kwargs: dict[str, Any] = {}
    thinking = body.get("thinking")
    if thinking is not None:
        if not isinstance(thinking, dict):
            raise _bad("thinking must be an object", param="thinking")
        kind = thinking.get("type")
        if kind == "disabled":
            kwargs["enable_thinking"] = False
        elif kind == "enabled":
            kwargs["enable_thinking"] = True
        else:
            raise ApiError(400, f"thinking.type {kind!r} is not supported",
                           error_type="invalid_request_error", code="unsupported_thinking",
                           param="thinking.type")
    # Top-level Anthropic fields that map to template controls; preserve
    # explicit template kwargs if a client sends them as an extension.
    if body.get("reasoning_effort") is not None:
        kwargs["reasoning_effort"] = body["reasoning_effort"]
    template_kwargs = resolve_template_kwargs({"chat_template_kwargs": kwargs}) if kwargs else {}
    # Anthropic clients do not send OpenAI's chat_template_kwargs; allow a
    # compatibility extension but keep the supported set identical.
    ctk = body.get("chat_template_kwargs")
    if ctk is not None:
        merged = resolve_template_kwargs({"chat_template_kwargs": ctk})
        # explicit Anthropic thinking field wins over an extension value
        if "enable_thinking" in kwargs or "reasoning_effort" in kwargs:
            merged.update(template_kwargs)
        template_kwargs = merged
    try:
        prompt = ctx.template.render(messages, tools=tools, add_generation_prompt=True, **template_kwargs)
    except TemplateRenderError as exc:
        raise ApiError(400, str(exc), error_type="invalid_request_error", code="template_error") from exc
    prompt_ids = ctx.tokenizer.encode(prompt, parse_special=True)
    if not prompt_ids:
        raise _bad("the rendered prompt tokenized to zero tokens", param="messages")
    image_file = None
    image_urls = collect_image_urls(messages)
    if image_urls:
        try:
            pictures = [read_image_source(url) for url in image_urls]
            prompt_ids, image_file = build_dsi(
                list(prompt_ids), find_image_token_id(ctx.tokenizer), pictures,
                tmp_dir=config.vision_tmp_dir,
            )
        except VisionError as exc:
            raise ApiError(400, str(exc), error_type="invalid_request_error",
                           code="invalid_image", param="messages") from exc

    max_tokens = body.get("max_tokens")
    max_new: int | None = None
    if max_tokens is not None and (isinstance(max_tokens, bool) or not isinstance(max_tokens, int)):
        raise _bad("max_tokens must be a positive integer", param="max_tokens")
    if not count_tokens:
        if max_tokens is None:
            raise _bad("max_tokens is required", param="max_tokens")
        if max_tokens < 1:
            raise _bad("max_tokens must be a positive integer", param="max_tokens")
        remaining = ctx.max_context - len(prompt_ids)
        if remaining <= 0:
            raise ApiError(400, f"prompt is too long for the {ctx.max_context}-token context",
                           error_type="invalid_request_error", code="context_length_exceeded",
                           param="messages")
        if max_tokens > remaining:
            raise ApiError(
                400,
                f"requested prompt ({len(prompt_ids)} tokens) plus max_tokens ({max_tokens}) "
                f"exceeds the {ctx.max_context}-token context",
                error_type="invalid_request_error", code="context_length_exceeded", param="max_tokens",
            )
        max_new = max_tokens

    temperature = body.get("temperature")
    if temperature is not None:
        if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
            raise _bad("temperature must be a number", param="temperature")
        temperature = float(temperature)
        if not (0.0 <= temperature <= 2.0):
            raise _bad("temperature must be in [0, 2]", param="temperature")
    top_p = body.get("top_p")
    if top_p is not None:
        if isinstance(top_p, bool) or not isinstance(top_p, (int, float)):
            raise _bad("top_p must be a number", param="top_p")
        top_p = float(top_p)
        if not (0.0 <= top_p <= 1.0):
            raise _bad("top_p must be in [0, 1]", param="top_p")
    top_k = body.get("top_k")
    if top_k is not None and (isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 0):
        raise _bad("top_k must be a non-negative integer", param="top_k")

    stream = body.get("stream", False)
    if not isinstance(stream, bool):
        raise _bad("stream must be a boolean", param="stream")
    stop = _stop_sequences(body, limit=int(config.max_stop_sequences),
                          max_chars=int(config.max_stop_chars))
    return AnthropicPrepared(
        model=model,
        prompt_ids=list(prompt_ids),
        params=None,
        thinking=thinking_enabled(template_kwargs),
        tools_enabled=tools is not None,
        stop=stop,
        stream=stream,
        max_tokens=max_new,
        image_file=image_file,
    )


def generation_params(prepared: AnthropicPrepared, body: dict, config):
    """Build the service GenerationParams; imported lazily to avoid cycles."""
    from .engine import GenerationParams

    temperature = body.get("temperature")
    top_p = body.get("top_p")
    top_k = body.get("top_k")
    if temperature is None:
        temperature = 1.0
    if top_p is None:
        top_p = 1.0
    return GenerationParams(
        max_new=int(prepared.max_tokens),
        temperature=float(temperature),
        top_p=float(top_p),
        top_k=int(top_k) if top_k is not None else None,
        seed=None,
    )
