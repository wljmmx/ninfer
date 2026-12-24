"""DeepSeek-V4.1 chat rendering and OpenAI message normalization.

The chat template is *the model's own* Jinja template, read from the GGUF
metadata (``tokenizer.chat_template``) at startup.  We only:
  * validate/normalize OpenAI message shapes to what the template expects
    (tool arguments are dicts in history, tool results are role=tool, ...);
  * pass the template's documented kwargs (thinking/effort/drop_thinking).

No template text lives in this file.  The output parser is in ``output.py``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .errors import ApiError, TemplateRenderError


class ChatTemplate:
    """Jinja2 renderer with the same settings Strata's serve/frontend.py uses."""

    def __init__(self, source: str) -> None:
        try:
            from jinja2.sandbox import ImmutableSandboxedEnvironment
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "chat rendering needs the 'jinja2' package; install "
                "apps/strata-dsv41-service/requirements.txt"
            ) from exc

        def raise_exception(message: str) -> None:
            raise TemplateRenderError(str(message))

        def tojson(value: Any, ensure_ascii: bool = False, indent: int | None = None,
                   separators: tuple[str, str] | None = None, sort_keys: bool = False) -> str:
            # Match Strata terminal/serve/frontend.py's tojson filter: non-ASCII
            # characters stay literal, so tokenization sees the same prompt as
            # the official server.
            return json.dumps(value, ensure_ascii=ensure_ascii, indent=indent,
                              separators=separators, sort_keys=sort_keys)

        env = ImmutableSandboxedEnvironment(
            trim_blocks=True,
            lstrip_blocks=True,
            extensions=["jinja2.ext.loopcontrols"],
        )
        env.filters["tojson"] = tojson
        env.filters.setdefault("items", lambda mapping: mapping.items())
        env.globals["raise_exception"] = raise_exception
        self.source = source
        self._template = env.from_string(source)

    def render(self, messages: list[dict], tools: list[dict] | None = None,
               add_generation_prompt: bool = True, **kwargs: Any) -> str:
        try:
            return self._template.render(
                messages=messages,
                tools=tools,
                add_generation_prompt=add_generation_prompt,
                **kwargs,
            )
        except TemplateRenderError:
            raise
        except Exception as exc:  # Jinja TemplateError/TypeError from a bad option
            raise TemplateRenderError(str(exc)) from exc


def load_template_source(metadata: dict, override: str | Path | None = None) -> str:
    if override is not None:
        return Path(override).read_text(encoding="utf-8")
    source = metadata.get("tokenizer.chat_template")
    if not isinstance(source, str) or not source.strip():
        raise RuntimeError(
            "the GGUF's tokenizer.chat_template metadata is missing or empty; "
            "pass --chat-template explicitly only for a known-compatible model"
        )
    return source


# ---------------------------------------------------------------------------
# Message / tool normalization


def _bad(message: str, *, param: str | None = None, code: str = "invalid_messages") -> ApiError:
    return ApiError(400, message, code=code, param=param)


def normalize_content(content: Any, *, param: str, allow_none: bool = False,
                      allow_images: bool = False) -> Any:
    """Return a string, a list of text blocks, or "" for absent content."""
    if content is None:
        if allow_none:
            return ""
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        blocks: list[dict] = []
        for i, part in enumerate(content):
            if not isinstance(part, dict):
                raise _bad(f"{param}[{i}] must be an object", param=f"{param}[{i}]")
            kind = part.get("type")
            if kind == "text":
                text = part.get("text")
                if not isinstance(text, str):
                    raise _bad(f"{param}[{i}].text must be a string", param=f"{param}[{i}].text")
                blocks.append({"type": "text", "text": text})
            elif kind == "image_url" and allow_images:
                image_url = part.get("image_url")
                if isinstance(image_url, dict):
                    url = image_url.get("url")
                elif isinstance(image_url, str):
                    url = image_url
                else:
                    url = None
                if not isinstance(url, str) or not url:
                    raise _bad(f"{param}[{i}].image_url.url must be a non-empty string",
                               param=f"{param}[{i}].image_url.url")
                # Keep only the URL; the engine wrapper reads it before submit.
                blocks.append({"type": "image_url", "image_url": {"url": url}})
            elif kind in ("image", "image_url", "input_image"):
                raise ApiError(
                    400,
                    "image content is not supported here: this service was started without "
                    "--mmproj, or the image is in a role that cannot carry pictures",
                    code="vision_not_supported",
                    param=f"{param}[{i}]",
                )
            else:
                raise ApiError(
                    400,
                    f"content part type {kind!r} is not supported",
                    code="unsupported_content_part",
                    param=f"{param}[{i}]",
                )
        return blocks
    raise _bad(f"{param} must be a string or an array of text content parts", param=param)


def _normalize_history_tool_calls(tool_calls: Any, *, param: str) -> list[dict]:
    if not isinstance(tool_calls, list):
        raise _bad(f"{param} must be an array", param=param)
    out: list[dict] = []
    for i, tc in enumerate(tool_calls):
        p = f"{param}[{i}]"
        if not isinstance(tc, dict):
            raise _bad(f"{p} must be an object", param=p)
        if tc.get("type", "function") != "function":
            raise ApiError(400, f"{p}.type must be 'function'", code="unsupported_tool_type", param=f"{p}.type")
        fn = tc.get("function")
        if not isinstance(fn, dict):
            raise _bad(f"{p}.function must be an object", param=f"{p}.function")
        name = fn.get("name")
        if not isinstance(name, str) or not name:
            raise _bad(f"{p}.function.name must be a non-empty string", param=f"{p}.function.name")
        args = fn.get("arguments", {})
        if args is None:
            args = {}
        elif isinstance(args, str):
            if args.strip() == "":
                args = {}
            else:
                try:
                    args = json.loads(args)
                except ValueError as exc:
                    raise _bad(
                        f"{p}.function.arguments is not valid JSON: {exc}",
                        param=f"{p}.function.arguments",
                        code="invalid_tool_arguments",
                    ) from exc
        if not isinstance(args, dict):
            raise _bad(
                f"{p}.function.arguments must decode to an object",
                param=f"{p}.function.arguments",
                code="invalid_tool_arguments",
            )
        function: dict[str, Any] = {"name": name, "arguments": args}
        if fn.get("namespace") is not None:
            function["namespace"] = fn["namespace"]
        item: dict[str, Any] = {
            "id": tc.get("id") if isinstance(tc.get("id"), str) and tc.get("id") else f"call_history_{i}",
            "type": "function",
            "function": function,
        }
        if tc.get("namespace") is not None:
            item["namespace"] = tc["namespace"]
        out.append(item)
    return out


def collect_image_urls(messages: list[dict]) -> list[str]:
    """Image URLs from user content blocks, in prompt order."""
    urls: list[str] = []
    for message in messages:
        if message.get("role") != "user" or not isinstance(message.get("content"), list):
            continue
        for part in message["content"]:
            if isinstance(part, dict) and part.get("type") == "image_url":
                image_url = part.get("image_url") or {}
                url = image_url.get("url") if isinstance(image_url, dict) else None
                if isinstance(url, str):
                    urls.append(url)
    return urls


def normalize_messages(raw: Any, *, allow_images: bool = False) -> list[dict]:
    if not isinstance(raw, list) or not raw:
        raise _bad("messages must be a non-empty array", param="messages")
    out: list[dict] = []
    for i, message in enumerate(raw):
        p = f"messages[{i}]"
        if not isinstance(message, dict):
            raise _bad(f"{p} must be an object", param=p)
        role = message.get("role")
        if role == "developer":
            role = "system"
        if role not in ("system", "user", "assistant", "tool"):
            raise _bad(
                f"{p}.role must be one of system, developer, user, assistant, tool",
                param=f"{p}.role",
            )
        content = message.get("content")
        item: dict[str, Any] = {"role": role}
        if role == "system":
            item["content"] = normalize_content(content, param=f"{p}.content")
        elif role == "user":
            item["content"] = normalize_content(content, param=f"{p}.content",
                                                 allow_images=allow_images)
        elif role == "assistant":
            item["content"] = normalize_content(content, param=f"{p}.content")
            reasoning = message.get("reasoning_content", message.get("reasoning"))
            if reasoning is not None:
                if not isinstance(reasoning, str):
                    raise _bad(f"{p}.reasoning_content must be a string", param=f"{p}.reasoning_content")
                item["reasoning_content"] = reasoning
            if message.get("function_call") is not None:
                raise ApiError(
                    400,
                    f"{p}.function_call is a legacy shape and is not supported; use tool_calls",
                    code="unsupported_parameter",
                    param=f"{p}.function_call",
                )
            if message.get("tool_calls") is not None:
                item["tool_calls"] = _normalize_history_tool_calls(
                    message["tool_calls"], param=f"{p}.tool_calls"
                )
        elif role == "tool":
            tool_call_id = message.get("tool_call_id")
            if not isinstance(tool_call_id, str) or not tool_call_id:
                raise _bad(f"{p}.tool_call_id must be a non-empty string", param=f"{p}.tool_call_id")
            item["tool_call_id"] = tool_call_id
            item["content"] = normalize_content(content, param=f"{p}.content")
        out.append(item)
    return out


def normalize_tools(raw: Any) -> list[dict] | None:
    if raw is None:
        return None
    if not isinstance(raw, list):
        raise _bad("tools must be an array", param="tools")
    out: list[dict] = []
    for i, tool in enumerate(raw):
        p = f"tools[{i}]"
        if not isinstance(tool, dict):
            raise _bad(f"{p} must be an object", param=p)
        if tool.get("type", "function") != "function":
            raise ApiError(
                400,
                f"{p}.type must be 'function' (hosted and built-in tools are not supported)",
                code="unsupported_tool_type",
                param=f"{p}.type",
            )
        fn = tool.get("function")
        if not isinstance(fn, dict):
            raise _bad(f"{p}.function must be an object", param=f"{p}.function")
        name = fn.get("name")
        if not isinstance(name, str) or not name:
            raise _bad(f"{p}.function.name must be a non-empty string", param=f"{p}.function.name")
        if "description" in fn and fn["description"] is not None and not isinstance(fn["description"], str):
            raise _bad(f"{p}.function.description must be a string", param=f"{p}.function.description")
        if "parameters" in fn and fn["parameters"] is not None and not isinstance(fn["parameters"], dict):
            raise _bad(f"{p}.function.parameters must be an object", param=f"{p}.function.parameters")
        function = {"name": name}
        for key in ("description", "parameters", "strict", "namespace"):
            if key in fn and fn[key] is not None:
                function[key] = fn[key]
        out.append({"type": "function", "function": function})
    return out


def normalize_tool_choice(raw: Any, *, has_tools: bool) -> str:
    """Only auto/none are implemented; named/required calls are rejected."""
    if raw is None:
        return "auto"
    if raw == "auto":
        return "auto"
    if raw == "none":
        return "none"
    raise ApiError(
        400,
        "tool_choice other than 'auto' or 'none' is not supported by this phase",
        code="unsupported_tool_choice",
        param="tool_choice",
    )


# ---------------------------------------------------------------------------
# Template options


_CTK_ALLOWED = {"reasoning_effort", "enable_thinking", "thinking", "thinking_mode", "drop_thinking"}


def _bool_option(value: Any, param: str) -> bool:
    if not isinstance(value, bool):
        raise ApiError(400, f"{param} must be a boolean", code="invalid_value", param=param)
    return value


def resolve_template_kwargs(body: dict) -> dict:
    ctk = body.get("chat_template_kwargs")
    if ctk is None:
        ctk = {}
    if not isinstance(ctk, dict):
        raise _bad("chat_template_kwargs must be an object", param="chat_template_kwargs")
    kwargs: dict[str, Any] = {}
    for key, value in ctk.items():
        if key not in _CTK_ALLOWED:
            raise ApiError(
                400,
                f"chat_template_kwargs.{key} is not supported by this DSV41 server",
                code="unsupported_parameter",
                param=f"chat_template_kwargs.{key}",
            )
        if value is not None:
            kwargs[key] = value

    if body.get("reasoning_effort") is not None:
        kwargs["reasoning_effort"] = body["reasoning_effort"]
    if body.get("enable_thinking") is not None:
        kwargs["enable_thinking"] = _bool_option(body["enable_thinking"], "enable_thinking")
    if body.get("preserve_thinking") is not None:
        preserve = _bool_option(body["preserve_thinking"], "preserve_thinking")
        if "drop_thinking" not in kwargs:
            kwargs["drop_thinking"] = not preserve

    for key in ("enable_thinking", "thinking", "drop_thinking"):
        if key in kwargs:
            _bool_option(kwargs[key], f"chat_template_kwargs.{key}" if key in ctk else key)
    if "thinking_mode" in kwargs and kwargs["thinking_mode"] not in ("thinking", "chat"):
        raise ApiError(
            400,
            "chat_template_kwargs.thinking_mode must be 'thinking' or 'chat'",
            code="invalid_value",
            param="chat_template_kwargs.thinking_mode",
        )

    # Conflicting explicit switches: mirror the NInfer/Strata guard rather than
    # silently letting one win.  reasoning_effort "none" is the off value.
    effort = kwargs.get("reasoning_effort")
    enable = kwargs.get("enable_thinking", kwargs.get("thinking"))
    if enable is not None and effort is not None and "thinking_mode" not in kwargs:
        if bool(enable) == (effort == "none"):
            raise ApiError(
                400,
                "enable_thinking/thinking conflicts with reasoning_effort",
                code="conflicting_template_option",
                param="reasoning_effort",
            )
    return kwargs


def thinking_enabled(kwargs: dict) -> bool:
    """Mirror the DeepSeek-V4.1 template's own default/precedence rules."""
    if kwargs.get("thinking_mode") is not None:
        return kwargs["thinking_mode"] == "thinking"
    if kwargs.get("thinking") is not None:
        return bool(kwargs["thinking"])
    if kwargs.get("enable_thinking") is not None:
        return bool(kwargs["enable_thinking"])
    return kwargs.get("reasoning_effort") != "none"
