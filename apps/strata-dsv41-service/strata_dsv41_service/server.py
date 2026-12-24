"""OpenAI-compatible HTTP surface for the standalone DSV41 service.

Routes in this phase:
  GET  /health
  GET  /metrics
  GET  /v1/models, /v1/models/{id}
  POST /v1/completions
  POST /v1/chat/completions

The shapes intentionally follow the local ``ninfer-serve`` contract where it is
feasible: ``max_model_len`` in model objects, OpenAI error envelopes,
``x-request-id`` on every OpenAI response, ``data: [DONE]`` SSE termination,
``: keep-alive`` comments during silent prefill, llama.cpp-compatible
``timings`` and optional ``stream_options.include_usage``.

Not implemented in this phase (explicitly rejected, never silently ignored):
logprobs/logit_bias, n>1, arbitrary stop-sequence counts (4 max), OpenAI
Responses API, Anthropic /v1/messages, tool_choice=required/named, images.
"""

from __future__ import annotations

import hmac
import json
import logging
import math
import os
import select
import socket
import threading
import time
import uuid
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import unquote, urlsplit

from . import SERVICE_NAME, __version__
from .anthropic_api import (
    AnthropicPrepared,
    generation_params as anthropic_generation_params,
    prepare_anthropic,
)
from .chat import (
    ChatTemplate,
    collect_image_urls,
    normalize_messages,
    normalize_tool_choice,
    normalize_tools,
    resolve_template_kwargs,
    thinking_enabled,
)
from .engine import EngineSupervisor, Generation, GenerationParams
from .errors import ApiError, EngineUnavailable, RequestCancelled, TemplateRenderError
from .metrics import Metrics
from .output import OutputDecoder, ToolCall
from .tokenizer import tokenizer_eos_id, tokenizer_vocab_size
from .vision import (
    VisionError,
    build_dsi,
    find_image_token_id,
    read_image_source,
)

LOGGER = logging.getLogger(__name__)


class _ClientGone(Exception):
    """The downstream socket closed; cancel and release the engine request."""


@dataclass
class PreparedGeneration:
    endpoint: str  # "chat" | "completions"
    model: str
    prompt_ids: list[int]
    params: GenerationParams
    thinking: bool
    tools_enabled: bool
    stop: list[str]
    stream: bool
    include_usage: bool
    image_file: str | None = None

    @property
    def max_new(self) -> int:
        return self.params.max_new


class AppContext:
    def __init__(self, config, engine: EngineSupervisor, tokenizer, template: ChatTemplate,
                 metrics: Metrics | None = None):
        self.config = config
        self.engine = engine
        self.tokenizer = tokenizer
        self.template = template
        self.metrics = metrics or Metrics()
        self.started = time.time()
        self.eos_id = tokenizer_eos_id(tokenizer)
        self.vocab_size = tokenizer_vocab_size(tokenizer)

    @property
    def max_context(self) -> int:
        try:
            return int(self.engine.max_context or self.config.max_context)
        except Exception:  # noqa: BLE001
            return int(self.config.max_context)

    def model_object(self) -> dict:
        return {
            "id": self.config.model_id,
            "object": "model",
            "created": int(self.started),
            "owned_by": "strata-dsv41",
            "max_model_len": self.max_context,
        }


# ---------------------------------------------------------------------------
# Request parsing


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _number(body: dict, key: str, lo: float | None = None, hi: float | None = None) -> float | None:
    if key not in body or body[key] is None:
        return None
    value = body[key]
    if not _is_number(value):
        raise ApiError(400, f"{key} must be a finite number", code="invalid_value", param=key)
    value = float(value)
    if lo is not None and value < lo:
        raise ApiError(400, f"{key} must be >= {lo}", code="invalid_value", param=key)
    if hi is not None and value > hi:
        raise ApiError(400, f"{key} must be <= {hi}", code="invalid_value", param=key)
    return value


def _integer(body: dict, key: str, lo: int | None = None, hi: int | None = None) -> int | None:
    if key not in body or body[key] is None:
        return None
    value = body[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise ApiError(400, f"{key} must be an integer", code="invalid_value", param=key)
    if lo is not None and value < lo:
        raise ApiError(400, f"{key} must be >= {lo}", code="invalid_value", param=key)
    if hi is not None and value > hi:
        raise ApiError(400, f"{key} must be <= {hi}", code="invalid_value", param=key)
    return value


def _boolean(body: dict, key: str, default: bool | None = None) -> bool | None:
    if key not in body or body[key] is None:
        return default
    value = body[key]
    if not isinstance(value, bool):
        raise ApiError(400, f"{key} must be a boolean", code="invalid_value", param=key)
    return value


def _validate_model(body: dict, model_id: str) -> str:
    model = body.get("model")
    if model is None:
        return model_id
    if not isinstance(model, str) or not model:
        raise ApiError(400, "model must be a non-empty string", code="invalid_value", param="model")
    if model != model_id:
        raise ApiError(404, f"model '{model}' not found", code="model_not_found", param="model")
    return model


def _parse_stream(body: dict) -> tuple[bool, bool]:
    stream = _boolean(body, "stream", False)
    options = body.get("stream_options")
    if options is None:
        return bool(stream), False
    if not isinstance(options, dict):
        raise ApiError(400, "stream_options must be an object", code="invalid_value", param="stream_options")
    include_usage = _boolean(options, "include_usage", False)
    return bool(stream), bool(include_usage) if stream else False


def _parse_stop(body: dict, *, limit: int, max_chars: int) -> list[str]:
    raw = body.get("stop")
    if raw is None:
        return []
    if isinstance(raw, str):
        values = [raw]
    elif isinstance(raw, list) and all(isinstance(x, str) for x in raw):
        values = list(raw)
    else:
        raise ApiError(
            400, "stop must be a string or an array of strings", code="invalid_value", param="stop"
        )
    values = [x for x in values if x != ""]
    if len(values) > limit:
        raise ApiError(
            400, f"at most {limit} non-empty stop sequences are supported",
            code="invalid_value", param="stop",
        )
    if any(len(x) > max_chars for x in values):
        raise ApiError(
            400, f"each stop sequence must be at most {max_chars} characters",
            code="invalid_value", param="stop",
        )
    return values


def _reject_truthy(body: dict, keys: tuple[str, ...], *, prefix: str = "") -> None:
    for key in keys:
        if body.get(key) is not None:
            raise ApiError(
                400, f"{prefix}{key} is not supported by this DSV41 service",
                code="unsupported_parameter", param=f"{prefix}{key}",
            )


def _check_sampling_fields(body: dict) -> None:
    for key in ("presence_penalty", "frequency_penalty"):
        value = _number(body, key, -2.0, 2.0)
        if value not in (None, 0.0):
            raise ApiError(
                400, f"{key} is not supported by the DSV41 engine protocol (must be omitted or 0)",
                code="unsupported_parameter", param=key,
            )


def _max_new(*, body: dict, prompt_tokens: int, max_context: int,
             default_max_tokens: int, chat: bool) -> int:
    max_tokens = body.get("max_tokens")
    max_completion = body.get("max_completion_tokens") if chat else None
    if max_tokens is not None and not isinstance(max_tokens, int) or isinstance(max_tokens, bool):
        if max_tokens is not None:
            raise ApiError(400, "max_tokens must be a positive integer", code="invalid_value", param="max_tokens")
    if max_completion is not None and (not isinstance(max_completion, int) or isinstance(max_completion, bool)):
        raise ApiError(
            400, "max_completion_tokens must be a positive integer",
            code="invalid_value", param="max_completion_tokens",
        )
    if max_tokens is not None and max_completion is not None and max_tokens != max_completion:
        raise ApiError(
            400, "max_tokens and max_completion_tokens disagree",
            code="invalid_value", param="max_tokens",
        )
    requested = max_completion if max_completion is not None else max_tokens
    remaining = max_context - prompt_tokens
    param = "messages" if chat else "prompt"
    if remaining <= 0:
        raise ApiError(
            400,
            f"This model's maximum context length is {max_context} tokens, but the prompt is "
            f"{prompt_tokens} tokens.",
            code="context_length_exceeded", param=param,
        )
    if requested is None:
        return min(int(default_max_tokens), remaining)
    if requested < 1:
        raise ApiError(
            400, "max_tokens/max_completion_tokens must be a positive integer",
            code="invalid_value", param="max_tokens",
        )
    if requested > remaining:
        raise ApiError(
            400,
            f"This model's maximum context length is {max_context} tokens. However, you requested "
            f"{prompt_tokens + requested} tokens ({prompt_tokens} in the prompt/messages and "
            f"{requested} in the completion).",
            code="context_length_exceeded", param="max_tokens",
        )
    return requested


def _sampling_body(body: dict, config) -> dict:
    _check_sampling_fields(body)
    temperature = _number(body, "temperature", 0.0, 2.0)
    top_p = _number(body, "top_p", 0.0, 1.0)
    top_k = _integer(body, "top_k", 0, 1_000_000)
    min_p = _number(body, "min_p", 0.0, 1.0)
    seed = _integer(body, "seed", -(1 << 63), (1 << 63) - 1)
    # Official DeepSeek-V4.1 model card: temperature 1.0, top_p 1.0 when not
    # stated.  The engine itself defaults to temperature 0 (greedy), so the
    # wrapper must supply these for an omitted/partial sampling request.
    if temperature is None:
        temperature = 1.0
    if top_p is None:
        top_p = 1.0
    stream, include_usage = _parse_stream(body)
    stop = _parse_stop(body, limit=int(config.max_stop_sequences), max_chars=int(config.max_stop_chars))
    return {
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "min_p": min_p,
        "seed": seed,
        "stop": stop,
        "stream": stream,
        "include_usage": include_usage,
    }


def _params(max_new: int, sampling: dict) -> GenerationParams:
    return GenerationParams(
        max_new=int(max_new),
        temperature=sampling["temperature"],
        top_p=sampling["top_p"],
        top_k=sampling["top_k"],
        min_p=sampling["min_p"],
        seed=sampling["seed"],
    )


def prepare_chat(ctx: AppContext, body: dict) -> PreparedGeneration:
    config = ctx.config
    model = _validate_model(body, config.model_id)

    n = body.get("n", 1)
    if n is not None and n != 1:
        raise ApiError(400, "n > 1 is not supported", code="unsupported_parameter", param="n")
    if body.get("logprobs") not in (None, False) or body.get("top_logprobs") is not None:
        raise ApiError(400, "logprobs are not supported by this DSV41 service",
                       code="unsupported_parameter", param="logprobs")
    if body.get("logit_bias"):
        raise ApiError(400, "logit_bias is not supported", code="unsupported_parameter", param="logit_bias")
    _reject_truthy(
        body,
        ("functions", "function_call", "reasoning", "audio", "prediction", "web_search_options",
         "file_search", "code_interpreter"),
    )
    if body.get("parallel_tool_calls") is not None:
        if _boolean(body, "parallel_tool_calls", True) is False:
            raise ApiError(
                400, "parallel_tool_calls=false is not supported by this phase",
                code="unsupported_parameter", param="parallel_tool_calls",
            )
    response_format = body.get("response_format")
    if response_format is not None:
        if not isinstance(response_format, dict) or response_format.get("type") != "text":
            raise ApiError(
                400, "only response_format {\"type\":\"text\"} is supported",
                code="unsupported_parameter", param="response_format",
            )
    modalities = body.get("modalities")
    if modalities is not None and modalities != ["text"]:
        raise ApiError(400, "only text modalities are supported",
                       code="unsupported_parameter", param="modalities")

    messages = normalize_messages(body.get("messages"),
                                  allow_images=(config.mmproj is not None))
    tools = normalize_tools(body.get("tools"))
    choice = normalize_tool_choice(body.get("tool_choice"), has_tools=bool(tools))
    if choice == "none":
        tools = None
    kwargs = resolve_template_kwargs(body)
    try:
        prompt = ctx.template.render(messages, tools=tools, add_generation_prompt=True, **kwargs)
    except TemplateRenderError as exc:
        raise ApiError(400, str(exc), code="template_error") from exc
    prompt_ids = ctx.tokenizer.encode(prompt, parse_special=True)
    if not prompt_ids:
        raise ApiError(400, "the rendered prompt tokenized to zero tokens", code="empty_prompt")
    image_urls = collect_image_urls(messages)
    image_file = None
    if image_urls:
        if config.mmproj is None:  # defensive; normalize_messages already refuses
            raise ApiError(400, "image content requires --mmproj", code="vision_not_supported")
        try:
            pictures = [read_image_source(url) for url in image_urls]
            prompt_ids, image_file = build_dsi(
                list(prompt_ids), find_image_token_id(ctx.tokenizer), pictures,
                tmp_dir=config.vision_tmp_dir,
            )
        except VisionError as exc:
            raise ApiError(400, str(exc), code="invalid_image", param="messages") from exc
    max_new = _max_new(
        body=body, prompt_tokens=len(prompt_ids), max_context=ctx.max_context,
        default_max_tokens=config.default_max_tokens, chat=True,
    )
    sampling = _sampling_body(body, config)
    return PreparedGeneration(
        endpoint="chat",
        model=model,
        prompt_ids=list(prompt_ids),
        params=_params(max_new, sampling),
        thinking=thinking_enabled(kwargs),
        tools_enabled=tools is not None,
        stop=sampling["stop"],
        stream=sampling["stream"],
        include_usage=sampling["include_usage"],
        image_file=image_file,
    )


def _prompt_ids(ctx: AppContext, raw: Any) -> list[int]:
    if isinstance(raw, str):
        text = raw
        ids = ctx.tokenizer.encode(text, parse_special=True)
    elif isinstance(raw, list):
        if all(isinstance(x, int) and not isinstance(x, bool) for x in raw):
            ids = list(raw)
        elif all(isinstance(x, str) for x in raw):
            if len(raw) != 1:
                raise ApiError(
                    400, "batch prompts (prompt as an array of strings) are not supported; send n=1",
                    code="unsupported_parameter", param="prompt",
                )
            ids = ctx.tokenizer.encode(raw[0], parse_special=True)
        else:
            raise ApiError(
                400, "prompt must be a string, an array of token ids, or a single-element string array",
                code="invalid_value", param="prompt",
            )
    else:
        raise ApiError(400, "prompt is required", code="invalid_value", param="prompt")
    if ctx.vocab_size is not None:
        for i, token in enumerate(ids):
            if not 0 <= token < ctx.vocab_size:
                raise ApiError(
                    400, f"prompt token id {token} at position {i} is outside the vocabulary",
                    code="invalid_value", param="prompt",
                )
    if not ids:
        raise ApiError(400, "the prompt tokenized to zero tokens", code="empty_prompt", param="prompt")
    return ids


def prepare_completions(ctx: AppContext, body: dict) -> PreparedGeneration:
    config = ctx.config
    model = _validate_model(body, config.model_id)
    n = body.get("n", 1)
    if n is not None and n != 1:
        raise ApiError(400, "n > 1 is not supported", code="unsupported_parameter", param="n")
    if body.get("logprobs") is not None:
        raise ApiError(400, "logprobs are not supported by this DSV41 service",
                       code="unsupported_parameter", param="logprobs")
    if body.get("echo") is True:
        raise ApiError(400, "echo=true is not supported", code="unsupported_parameter", param="echo")
    if body.get("suffix") is not None:
        raise ApiError(400, "suffix is not supported", code="unsupported_parameter", param="suffix")
    best_of = body.get("best_of")
    if best_of is not None and best_of not in (1, n):
        raise ApiError(400, "best_of>1 is not supported", code="unsupported_parameter", param="best_of")
    if body.get("max_completion_tokens") is not None:
        raise ApiError(400, "max_completion_tokens is a Chat Completions field; use max_tokens",
                       code="unsupported_parameter", param="max_completion_tokens")
    if body.get("logit_bias"):
        raise ApiError(400, "logit_bias is not supported", code="unsupported_parameter", param="logit_bias")
    prompt_ids = _prompt_ids(ctx, body.get("prompt"))
    max_new = _max_new(
        body=body, prompt_tokens=len(prompt_ids), max_context=ctx.max_context,
        default_max_tokens=config.default_max_tokens, chat=False,
    )
    sampling = _sampling_body(body, config)
    return PreparedGeneration(
        endpoint="completions",
        model=model,
        prompt_ids=list(prompt_ids),
        params=_params(max_new, sampling),
        thinking=False,
        tools_enabled=False,
        stop=sampling["stop"],
        stream=sampling["stream"],
        include_usage=sampling["include_usage"],
    )


# ---------------------------------------------------------------------------
# Response helpers


def usage_json(done) -> dict:
    return {
        "prompt_tokens": int(done.prompt),
        "completion_tokens": int(done.generated),
        "total_tokens": int(done.prompt + done.generated),
        "prompt_tokens_details": {"cached_tokens": int(done.reused)},
    }


def timings_json(done) -> dict:
    prompt_n = max(int(done.prompt - done.reused), 0)
    prompt_ms = float(done.prompt_ms)
    generated = int(done.generated)
    decode_ms = float(done.decode_ms)
    intervals = max(generated - 1, 0)
    data = {
        "cache_n": int(done.reused),
        "prompt_n": prompt_n,
        "prompt_ms": prompt_ms,
        "prompt_per_token_ms": (prompt_ms / prompt_n) if prompt_n > 0 else 0.0,
        "prompt_per_second": (prompt_n * 1000.0 / prompt_ms) if prompt_ms > 0 and prompt_n > 0 else 0.0,
        "predicted_n": generated,
        "predicted_ms": decode_ms,
        "predicted_per_token_ms": (decode_ms / intervals) if decode_ms > 0 and intervals > 0 else 0.0,
        "predicted_per_second": (intervals * 1000.0 / decode_ms) if decode_ms > 0 and intervals > 0 else 0.0,
    }
    if done.drafts_offered > 0:
        data["draft_n"] = int(done.drafts_offered)
        data["draft_n_accepted"] = int(done.drafts_accepted)
    return data


def _engine_error(ev) -> ApiError:
    message = ev.message or "engine request failed"
    lower = message.lower()
    if "more than the context" in lower or "token" in lower and "context" in lower:
        return ApiError(400, message, code="context_length_exceeded", param="messages")
    if ev.kind == "engine_error":
        return ApiError(503, message, error_type="server_error", code="engine_unavailable")
    return ApiError(500, message, error_type="server_error", code="engine_error")


def _anthropic_error_payload(error: ApiError) -> dict:
    error_type = {
        400: "invalid_request_error",
        401: "authentication_error",
        403: "permission_error",
        404: "not_found_error",
        413: "request_too_large",
        429: "rate_limit_error",
        500: "api_error",
        503: "overloaded_error",
        529: "overloaded_error",
    }.get(int(error.status), "api_error")
    return {"type": "error", "error": {"type": error_type, "message": error.message}}


# ---------------------------------------------------------------------------
# HTTP server


class DSV41HTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 64

    def __init__(self, addr, context: AppContext):
        self.context = context
        self.allow_reuse_address = os.name != "nt"
        super().__init__(addr, DSV41Handler)


class DSV41Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = f"{SERVICE_NAME}/{__version__}"
    sys_version = ""
    timeout = 60.0

    # ---------------------------------------------------------------- plumbing
    def setup(self) -> None:
        try:
            self.timeout = float(self.server.context.config.client_timeout)  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001
            pass
        super().setup()

    def log_message(self, fmt: str, *args) -> None:  # noqa: A003
        LOGGER.debug("http: " + fmt, *args)

    @property
    def ctx(self) -> AppContext:
        return self.server.context  # type: ignore[attr-defined]

    def do_GET(self) -> None:  # noqa: N802
        self._handle("GET")

    def do_POST(self) -> None:  # noqa: N802
        self._handle("POST")

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(204)
        self.send_header("Allow", "GET, POST, OPTIONS")
        self.send_header("Content-Length", "0")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

    def do_PUT(self) -> None:  # noqa: N802
        self._method_not_allowed()

    def do_DELETE(self) -> None:  # noqa: N802
        self._method_not_allowed()

    def do_PATCH(self) -> None:  # noqa: N802
        self._method_not_allowed()

    def _method_not_allowed(self) -> None:
        self._request_id = self._new_request_id()
        self._start = time.monotonic()
        self._response_started = False
        self._metric_endpoint = "other"
        self._metric_status = 405
        self._metric_prompt = 0
        self._metric_completion = 0
        self._metric_finish = None
        try:
            raise ApiError(405, f"method {self.command} is not allowed", code="method_not_allowed")
        except ApiError as exc:
            self._send_error_json(exc)
            self._metric_status = 405
        finally:
            self._record_metrics()

    def _new_request_id(self) -> str:
        return "req_" + uuid.uuid4().hex

    def _record_metrics(self) -> None:
        try:
            self.ctx.metrics.record(
                self._metric_endpoint,
                int(self._metric_status),
                time.monotonic() - self._start,
                int(self._metric_prompt),
                int(self._metric_completion),
                self._metric_finish,
            )
        except Exception:  # noqa: BLE001
            LOGGER.exception("could not record metrics")

    def _endpoint_label(self, path: str) -> str:
        if path == "/health":
            return "health"
        if path == "/metrics":
            return "metrics"
        if path == "/v1/models" or path.startswith("/v1/models/"):
            return "models"
        if path == "/v1/chat/completions":
            return "chat"
        if path == "/v1/completions":
            return "completions"
        if path.startswith("/v1/messages"):
            return "anthropic"
        return "other"

    def _is_anthropic(self) -> bool:
        return urlsplit(self.path).path.startswith("/v1/messages")

    def _handle(self, method: str) -> None:
        self._request_id = self._new_request_id()
        self._start = time.monotonic()
        self._response_started = False
        self._metric_endpoint = "other"
        self._metric_status = 500
        self._metric_prompt = 0
        self._metric_completion = 0
        self._metric_finish = None
        path = urlsplit(self.path).path
        self._metric_endpoint = self._endpoint_label(path)
        self.close_connection = True
        try:
            if method == "GET":
                status = self._route_get(path)
            else:
                status = self._route_post(path)
            if status is not None:
                self._metric_status = int(status)
        except _ClientGone:
            self._metric_status = 499
            try:
                self.ctx.metrics.record_disconnect()
            except Exception:  # noqa: BLE001
                pass
        except ApiError as exc:
            self._metric_status = exc.status
            if not self._response_started:
                self._send_error_json(exc)
            else:
                LOGGER.warning("API error after SSE started (%s): %s", self._request_id, exc.message)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            self._metric_status = 499
            try:
                self.ctx.metrics.record_disconnect()
            except Exception:  # noqa: BLE001
                pass
        except Exception:  # noqa: BLE001
            LOGGER.exception("unhandled HTTP error (%s)", self._request_id)
            self._metric_status = 500
            if not self._response_started:
                self._send_error_json(ApiError(500, "internal server error", error_type="server_error",
                                               code="internal_error"))
        finally:
            self._record_metrics()
            if self._metric_status >= 400 or self._metric_endpoint not in ("health", "metrics"):
                LOGGER.info(
                    "request id=%s method=%s path=%s status=%s duration_ms=%.1f prompt_tokens=%d "
                    "completion_tokens=%d finish=%s",
                    self._request_id, method, path, self._metric_status,
                    (time.monotonic() - self._start) * 1000.0, self._metric_prompt,
                    self._metric_completion, self._metric_finish,
                )

    # ---------------------------------------------------------------- send helpers
    def _send_json(self, status: int, payload: dict, headers: dict | None = None) -> int:
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("x-request-id", self._request_id)
        if self._is_anthropic():
            self.send_header("request-id", self._request_id)
        if headers:
            for key, value in headers.items():
                self.send_header(key, value)
        self.send_header("Connection", "close")
        self.end_headers()
        self._response_started = True
        self.close_connection = True
        if self.command != "HEAD":
            try:
                self.wfile.write(body)
                self.wfile.flush()
            except OSError as exc:
                raise _ClientGone() from exc
        return status

    def _send_error_json(self, error: ApiError, headers: dict | None = None) -> int:
        extra = dict(headers or {})
        if error.status == 503:
            extra.setdefault("Retry-After", "5")
        payload = _anthropic_error_payload(error) if self._is_anthropic() else error.body()
        return self._send_json(error.status, payload, extra)

    def _send_text(self, status: int, text: str, content_type: str) -> int:
        body = text.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("x-request-id", self._request_id)
        self.send_header("Connection", "close")
        self.end_headers()
        self._response_started = True
        self.close_connection = True
        try:
            self.wfile.write(body)
            self.wfile.flush()
        except OSError as exc:
            raise _ClientGone() from exc
        return status

    def _write_raw(self, data: bytes) -> None:
        try:
            self.wfile.write(data)
            self.wfile.flush()
        except OSError as exc:
            raise _ClientGone() from exc

    def _begin_sse(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("x-request-id", self._request_id)
        if self._is_anthropic():
            self.send_header("request-id", self._request_id)
        self.send_header("Connection", "close")
        self.end_headers()
        self._response_started = True
        self.close_connection = True
        self._metric_status = 200

    def _sse_json(self, payload: dict) -> None:
        self._write_raw(
            b"data: " + json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8") + b"\n\n"
        )

    def _sse_done(self) -> None:
        self._write_raw(b"data: [DONE]\n\n")

    def _sse_keepalive(self) -> None:
        self._write_raw(b": keep-alive\n\n")

    def _sse_event(self, event: str, payload: dict) -> None:
        self._write_raw(
            b"event: " + event.encode("ascii") + b"\ndata: "
            + json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            + b"\n\n"
        )

    def _client_gone(self) -> bool:
        try:
            readable, _, _ = select.select([self.connection], [], [], 0)
            if not readable:
                return False
            data = self.connection.recv(1, socket.MSG_PEEK)
            return data == b""
        except (OSError, ValueError):
            return True

    def _auth_ok(self) -> bool:
        key = self.ctx.config.api_key
        if not key:
            return True
        candidates: list[str] = []
        authorization = self.headers.get("Authorization", "")
        if authorization[:7].lower() == "bearer ":
            candidates.append(authorization[7:].strip())
        x_api_key = self.headers.get("x-api-key")
        if x_api_key:
            candidates.append(x_api_key.strip())
        return any(hmac.compare_digest(value.encode("utf-8"), key.encode("utf-8")) for value in candidates)

    def _require_auth(self) -> None:
        if not self._auth_ok():
            raise ApiError(
                401, "invalid or missing API key", error_type="invalid_request_error",
                code="invalid_api_key", param=None,
            )

    def _read_json(self) -> dict:
        transfer_encoding = (self.headers.get("Transfer-Encoding") or "").lower()
        if "chunked" in transfer_encoding:
            raise ApiError(
                400, "chunked request bodies are not supported; send Content-Length",
                code="unsupported_transfer_encoding",
            )
        raw_length = self.headers.get("Content-Length")
        if raw_length is None:
            raise ApiError(411, "Content-Length is required", code="length_required")
        try:
            length = int(raw_length)
        except ValueError:
            raise ApiError(400, "invalid Content-Length", code="invalid_content_length") from None
        if length <= 0:
            raise ApiError(400, "request body is empty", code="empty_body")
        if length > int(self.ctx.config.max_body_bytes):
            raise ApiError(
                413, f"request body exceeds {self.ctx.config.max_body_bytes} bytes",
                code="request_too_large",
            )
        try:
            body = self.rfile.read(length)
        except OSError as exc:
            raise _ClientGone() from exc
        if len(body) != length:
            raise ApiError(400, "request body ended before Content-Length", code="incomplete_body")
        try:
            value = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise ApiError(400, f"request body is not valid JSON: {exc}", code="invalid_json") from exc
        if not isinstance(value, dict):
            raise ApiError(400, "request JSON must be an object", code="invalid_json")
        return value

    # ---------------------------------------------------------------- routes
    def _route_get(self, path: str) -> int:
        if path == "/health":
            snapshot = self.ctx.engine.snapshot()
            ready = bool(snapshot.get("ready"))
            payload = {
                "status": "ok" if ready else "unavailable",
                "service": SERVICE_NAME,
                "version": __version__,
                "model": self.ctx.config.model_id,
                "max_context": snapshot.get("max_context"),
                "engine": snapshot,
            }
            return self._send_json(200 if ready else 503, payload)
        if path == "/metrics":
            self._require_auth()
            snapshot = self.ctx.engine.snapshot()
            text = self.ctx.metrics.render(snapshot)
            return self._send_text(200, text, "text/plain; version=0.0.4; charset=utf-8")
        if path == "/v1/models":
            self._require_auth()
            payload = {"object": "list", "data": [self.ctx.model_object()]}
            return self._send_json(200, payload)
        if path.startswith("/v1/models/"):
            self._require_auth()
            model_id = unquote(path[len("/v1/models/"):])
            if "/" in model_id or not model_id:
                raise ApiError(404, "not found", code="not_found")
            if model_id != self.ctx.config.model_id:
                raise ApiError(404, f"model '{model_id}' not found", code="model_not_found", param="model")
            return self._send_json(200, self.ctx.model_object())
        raise ApiError(404, f"no route for GET {path}", code="not_found")

    def _route_post(self, path: str) -> int:
        if path.startswith("/v1/responses"):
            self._require_auth()
            raise ApiError(
                501,
                "the OpenAI Responses API is not implemented in this phase; use /v1/chat/completions",
                error_type="invalid_request_error", code="not_implemented",
            )
        if path == "/v1/messages/count_tokens":
            self._require_auth()
            body = self._read_json()
            prepared = prepare_anthropic(self.ctx, body, count_tokens=True)
            try:
                return self._send_json(200, {"input_tokens": len(prepared.prompt_ids)})
            finally:
                if prepared.image_file:
                    try:
                        os.unlink(prepared.image_file)
                    except OSError:
                        pass
        if path == "/v1/messages":
            self._require_auth()
            body = self._read_json()
            anthropic = prepare_anthropic(self.ctx, body)
            prepared = PreparedGeneration(
                endpoint="anthropic",
                model=anthropic.model,
                prompt_ids=anthropic.prompt_ids,
                params=anthropic_generation_params(anthropic, body, self.ctx.config),
                thinking=anthropic.thinking,
                tools_enabled=anthropic.tools_enabled,
                stop=anthropic.stop,
                stream=anthropic.stream,
                include_usage=False,
                image_file=anthropic.image_file,
            )
            return self._run_prepared(prepared)
        if path == "/v1/chat/completions":
            self._require_auth()
            body = self._read_json()
            prepared = prepare_chat(self.ctx, body)
            return self._run_prepared(prepared)
        if path == "/v1/completions":
            self._require_auth()
            body = self._read_json()
            prepared = prepare_completions(self.ctx, body)
            return self._run_prepared(prepared)
        self._require_auth()
        raise ApiError(404, f"no route for POST {path}", code="not_found")

    # ---------------------------------------------------------------- generation
    def _run_prepared(self, prepared: PreparedGeneration) -> int:
        try:
            return self._run_prepared_inner(prepared)
        finally:
            if prepared.image_file:
                try:
                    os.unlink(prepared.image_file)
                except FileNotFoundError:
                    pass
                except OSError as exc:
                    LOGGER.warning("could not remove DSI file %s: %s", prepared.image_file, exc)

    def _run_prepared_inner(self, prepared: PreparedGeneration) -> int:
        ctx = self.ctx
        if not ctx.engine.ready:
            raise ApiError(
                503,
                f"DSV41 engine is not ready ({ctx.engine.state}); retry when /health is 200",
                error_type="server_error", code="model_not_ready",
            )
        try:
            generation = ctx.engine.submit(
                prepared.prompt_ids, prepared.params, cancel_check=self._client_gone,
                image_file=prepared.image_file,
            )
        except RequestCancelled as exc:
            raise _ClientGone() from exc
        except EngineUnavailable as exc:
            raise ApiError(
                503, str(exc), error_type="server_error", code="model_not_ready"
            ) from exc
        self._metric_prompt = len(prepared.prompt_ids)
        prefix = {"chat": "chatcmpl-", "completions": "cmpl-", "anthropic": "msg_"}.get(
            prepared.endpoint, "cmpl-"
        )
        cmpl_id = prefix + uuid.uuid4().hex
        created = int(time.time())
        try:
            if prepared.stream:
                if prepared.endpoint == "anthropic":
                    return self._stream_anthropic(prepared, generation, cmpl_id)
                return self._stream_generation(prepared, generation, cmpl_id, created)
            if prepared.endpoint == "anthropic":
                return self._complete_anthropic(prepared, generation, cmpl_id)
            return self._complete_generation(prepared, generation, cmpl_id, created)
        finally:
            if not generation.terminal:
                self._cancel_and_drain(generation)
            try:
                generation.release()
            except Exception:  # noqa: BLE001
                LOGGER.exception("could not release generation permit")

    def _cancel_and_drain(self, generation: Generation) -> None:
        timeout = float(self.ctx.config.stop_timeout)
        generation.cancel()
        deadline = time.monotonic() + timeout
        while not generation.terminal and time.monotonic() < deadline:
            remaining = deadline - time.monotonic()
            event = generation.next_event(timeout=min(0.25, max(0.0, remaining)))
            if event is not None and event.kind in ("done", "error", "engine_error"):
                break
        if not generation.terminal:
            self.ctx.engine.force_restart(
                f"rid={generation.rid} did not reach DONE within {timeout:.1f}s after STOP"
            )

    def _decoder(self, prepared: PreparedGeneration, *, on_delta, on_tools):
        return OutputDecoder(
            thinking=prepared.thinking,
            tools_enabled=prepared.tools_enabled,
            stop_strings=prepared.stop,
            on_delta=on_delta,
            on_tool_calls=on_tools,
        )

    def _feed_decoder_token(self, prepared: PreparedGeneration, decoder: OutputDecoder,
                            generation: Generation, token_id: int) -> None:
        ctx = self.ctx
        if token_id == ctx.eos_id:
            return
        try:
            decoder.feed_token_bytes(ctx.tokenizer.token_bytes(token_id))
        except IndexError as exc:
            raise ApiError(
                500, f"engine emitted an unknown token id: {exc}",
                error_type="server_error", code="engine_error",
            ) from exc
        # The engine protocol has no stop-string parameter.  Once a client stop
        # string has matched, stop decoding its wasted continuation early.
        if decoder.stop_matched:
            generation.cancel()

    def _complete_generation(self, prepared: PreparedGeneration, generation: Generation,
                             cmpl_id: str, created: int) -> int:
        ctx = self.ctx
        chunks: dict[str, list[str]] = {"reasoning": [], "content": []}
        tool_calls: list[ToolCall] = []

        def on_delta(kind: str, text: str) -> None:
            chunks["reasoning" if kind == "reasoning" else "content"].append(text)

        def on_tools(calls: list[ToolCall]) -> None:
            tool_calls.extend(calls)

        decoder = self._decoder(prepared, on_delta=on_delta, on_tools=on_tools)
        done = None
        error_event = None
        while True:
            if self._client_gone():
                raise _ClientGone()
            event = generation.next_event(timeout=0.25)
            if event is None:
                continue
            if event.kind == "token":
                self._feed_decoder_token(prepared, decoder, generation, event.token)
            elif event.kind == "done":
                done = event.done
                break
            elif event.kind in ("error", "engine_error"):
                error_event = event
                break
        if error_event is not None:
            raise _engine_error(error_event)
        assert done is not None
        finish = decoder.finish(done.finish)
        if finish == "cancelled":
            raise ApiError(500, "engine cancelled the request without a client cancel",
                           error_type="server_error", code="engine_error")
        reasoning = "".join(chunks["reasoning"])
        content = "".join(chunks["content"])
        self._metric_completion = int(done.generated)
        self._metric_finish = finish
        if prepared.endpoint == "chat":
            message: dict[str, Any] = {"role": "assistant", "content": content, "refusal": None}
            if reasoning:
                message["reasoning_content"] = reasoning
            if tool_calls:
                message["tool_calls"] = [call.openai() for call in tool_calls]
                if not content:
                    message["content"] = None
            payload = {
                "id": cmpl_id,
                "object": "chat.completion",
                "created": created,
                "model": self.ctx.config.model_id,
                "choices": [{
                    "index": 0,
                    "message": message,
                    "logprobs": None,
                    "finish_reason": finish,
                }],
                "usage": usage_json(done),
                "timings": timings_json(done),
            }
        else:
            payload = {
                "id": cmpl_id,
                "object": "text_completion",
                "created": created,
                "model": self.ctx.config.model_id,
                "choices": [{
                    "text": content,
                    "index": 0,
                    "logprobs": None,
                    "finish_reason": finish,
                }],
                "usage": usage_json(done),
                "timings": timings_json(done),
            }
        return self._send_json(200, payload)

    # Anthropic Messages responses -------------------------------------------
    @staticmethod
    def _anthropic_stop_reason(finish: str) -> str:
        return {"stop": "end_turn", "length": "max_tokens", "tool_calls": "tool_use"}.get(
            finish, "end_turn"
        )

    def _complete_anthropic(self, prepared: PreparedGeneration, generation: Generation,
                            msg_id: str) -> int:
        chunks: dict[str, list[str]] = {"reasoning": [], "content": []}
        tool_calls: list[ToolCall] = []

        def on_delta(kind: str, text: str) -> None:
            chunks["reasoning" if kind == "reasoning" else "content"].append(text)

        def on_tools(calls: list[ToolCall]) -> None:
            tool_calls.extend(calls)

        decoder = self._decoder(prepared, on_delta=on_delta, on_tools=on_tools)
        done = None
        error_event = None
        while True:
            if self._client_gone():
                raise _ClientGone()
            event = generation.next_event(timeout=0.25)
            if event is None:
                continue
            if event.kind == "token":
                self._feed_decoder_token(prepared, decoder, generation, event.token)
            elif event.kind == "done":
                done = event.done
                break
            elif event.kind in ("error", "engine_error"):
                error_event = event
                break
        if error_event is not None:
            raise _engine_error(error_event)
        assert done is not None
        finish = decoder.finish(done.finish)
        if finish == "cancelled":
            raise ApiError(500, "engine cancelled the request without a client cancel",
                           error_type="server_error", code="engine_error")
        reasoning = "".join(chunks["reasoning"])
        content = "".join(chunks["content"])
        blocks: list[dict[str, Any]] = []
        if reasoning:
            blocks.append({"type": "thinking", "thinking": reasoning, "signature": ""})
        if content:
            blocks.append({"type": "text", "text": content})
        for call in tool_calls:
            blocks.append({
                "type": "tool_use", "id": call.id, "name": call.name, "input": call.arguments,
            })
        if not blocks:
            blocks.append({"type": "text", "text": ""})
        self._metric_completion = int(done.generated)
        self._metric_finish = finish
        payload = {
            "id": msg_id,
            "type": "message",
            "role": "assistant",
            "model": self.ctx.config.model_id,
            "content": blocks,
            "stop_reason": self._anthropic_stop_reason(finish),
            "stop_sequence": None,
            "usage": {
                "input_tokens": int(done.prompt),
                "output_tokens": int(done.generated),
            },
        }
        return self._send_json(200, payload)

    def _stream_anthropic(self, prepared: PreparedGeneration, generation: Generation,
                          msg_id: str) -> int:
        ctx = self.ctx
        self._begin_sse()
        self._metric_status = 200
        self._sse_event("message_start", {
            "type": "message_start",
            "message": {
                "id": msg_id,
                "type": "message",
                "role": "assistant",
                "model": ctx.config.model_id,
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": len(prepared.prompt_ids), "output_tokens": 0},
            },
        })
        state: dict[str, Any] = {"index": -1, "kind": None}

        def close_current() -> None:
            if state["kind"] is not None:
                self._sse_event("content_block_stop", {
                    "type": "content_block_stop", "index": state["index"],
                })
                state["kind"] = None

        def open_block(kind: str, block: dict) -> None:
            close_current()
            state["index"] += 1
            state["kind"] = kind
            self._sse_event("content_block_start", {
                "type": "content_block_start",
                "index": state["index"],
                "content_block": block,
            })

        def on_delta(kind: str, text: str) -> None:
            if kind == "reasoning":
                if state["kind"] != "thinking":
                    open_block("thinking", {"type": "thinking", "thinking": "", "signature": ""})
                self._sse_event("content_block_delta", {
                    "type": "content_block_delta",
                    "index": state["index"],
                    "delta": {"type": "thinking_delta", "thinking": text},
                })
            else:
                if state["kind"] != "text":
                    open_block("text", {"type": "text", "text": ""})
                self._sse_event("content_block_delta", {
                    "type": "content_block_delta",
                    "index": state["index"],
                    "delta": {"type": "text_delta", "text": text},
                })

        def on_tools(calls: list[ToolCall]) -> None:
            close_current()
            for call in calls:
                state["index"] += 1
                self._sse_event("content_block_start", {
                    "type": "content_block_start",
                    "index": state["index"],
                    "content_block": {
                        "type": "tool_use", "id": call.id, "name": call.name, "input": {},
                    },
                })
                self._sse_event("content_block_delta", {
                    "type": "content_block_delta",
                    "index": state["index"],
                    "delta": {
                        "type": "input_json_delta",
                        "partial_json": json.dumps(call.arguments, ensure_ascii=False,
                                                   separators=(",", ":")),
                    },
                })
                self._sse_event("content_block_stop", {
                    "type": "content_block_stop", "index": state["index"],
                })
            state["kind"] = None

        decoder = self._decoder(prepared, on_delta=on_delta, on_tools=on_tools)
        next_keepalive = time.monotonic() + max(0.001, float(ctx.config.sse_keepalive))
        done = None
        error_event = None
        while True:
            if self._client_gone():
                raise _ClientGone()
            wait = max(0.0, min(0.25, next_keepalive - time.monotonic()))
            event = generation.next_event(timeout=wait)
            if event is None:
                now = time.monotonic()
                if now >= next_keepalive:
                    self._sse_event("ping", {"type": "ping"})
                    next_keepalive = now + max(0.001, float(ctx.config.sse_keepalive))
                continue
            if event.kind == "token":
                try:
                    self._feed_decoder_token(prepared, decoder, generation, event.token)
                except ApiError as exc:
                    self._sse_event("error", _anthropic_error_payload(exc))
                    self._metric_finish = "error"
                    return 200
            elif event.kind == "done":
                done = event.done
                break
            elif event.kind in ("error", "engine_error"):
                error_event = event
                break
        if error_event is not None:
            self._sse_event("error", _anthropic_error_payload(_engine_error(error_event)))
            self._metric_finish = "error"
            return 200
        assert done is not None
        finish = decoder.finish(done.finish)
        close_current()
        if finish == "cancelled":
            self._sse_event("error", _anthropic_error_payload(ApiError(
                500, "engine cancelled the request without a client cancel",
                error_type="server_error", code="engine_error",
            )))
            self._metric_finish = "error"
            return 200
        self._metric_completion = int(done.generated)
        self._metric_finish = finish
        self._sse_event("message_delta", {
            "type": "message_delta",
            "delta": {
                "stop_reason": self._anthropic_stop_reason(finish),
                "stop_sequence": None,
            },
            "usage": {"output_tokens": int(done.generated)},
        })
        self._sse_event("message_stop", {"type": "message_stop"})
        return 200

    # SSE chunk builders -----------------------------------------------------
    def _chat_chunk(self, cmpl_id: str, created: int, delta: dict, *,
                    finish_reason: str | None = None, include_usage: bool = False,
                    timings: dict | None = None) -> dict:
        payload: dict[str, Any] = {
            "id": cmpl_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": self.ctx.config.model_id,
            "choices": [{
                "index": 0,
                "delta": delta,
                "logprobs": None,
                "finish_reason": finish_reason,
            }],
        }
        if include_usage:
            payload["usage"] = None
        if timings is not None:
            payload["timings"] = timings
        return payload

    def _completion_chunk(self, cmpl_id: str, created: int, text: str, *,
                          finish_reason: str | None = None,
                          include_usage: bool = False,
                          timings: dict | None = None) -> dict:
        payload: dict[str, Any] = {
            "id": cmpl_id,
            "object": "text_completion",
            "created": created,
            "model": self.ctx.config.model_id,
            "choices": [{
                "text": text,
                "index": 0,
                "logprobs": None,
                "finish_reason": finish_reason,
            }],
        }
        if include_usage:
            payload["usage"] = None
        if timings is not None:
            payload["timings"] = timings
        return payload

    def _stream_generation(self, prepared: PreparedGeneration, generation: Generation,
                           cmpl_id: str, created: int) -> int:
        ctx = self.ctx
        self._begin_sse()
        self._metric_status = 200
        include_usage = prepared.include_usage

        if prepared.endpoint == "chat":
            self._sse_json(self._chat_chunk(
                cmpl_id, created, {"role": "assistant", "content": ""}, include_usage=include_usage
            ))

            def on_delta(kind: str, text: str) -> None:
                if kind == "reasoning":
                    self._sse_json(self._chat_chunk(
                        cmpl_id, created, {"reasoning_content": text}, include_usage=include_usage
                    ))
                else:
                    self._sse_json(self._chat_chunk(
                        cmpl_id, created, {"content": text}, include_usage=include_usage
                    ))

            def on_tools(calls: list[ToolCall]) -> None:
                delta = {"tool_calls": [dict(call.openai(), index=i) for i, call in enumerate(calls)]}
                # OpenAI's streaming tool call delta puts index at the top level
                # of each entry (before id/type/function).
                for item in delta["tool_calls"]:
                    item["index"] = int(item.pop("index"))
                self._sse_json(self._chat_chunk(
                    cmpl_id, created, delta, include_usage=include_usage
                ))
        else:
            def on_delta(kind: str, text: str) -> None:
                self._sse_json(self._completion_chunk(
                    cmpl_id, created, text, include_usage=include_usage
                ))

            def on_tools(calls: list[ToolCall]) -> None:  # pragma: no cover - never in completions
                pass

        decoder = self._decoder(prepared, on_delta=on_delta, on_tools=on_tools)
        next_keepalive = time.monotonic() + max(0.001, float(ctx.config.sse_keepalive))
        done = None
        error_event = None
        try:
            while True:
                if self._client_gone():
                    raise _ClientGone()
                wait = max(0.0, min(0.25, next_keepalive - time.monotonic()))
                event = generation.next_event(timeout=wait)
                if event is None:
                    now = time.monotonic()
                    if now >= next_keepalive:
                        self._sse_keepalive()
                        next_keepalive = now + max(0.001, float(ctx.config.sse_keepalive))
                    continue
                if event.kind == "token":
                    try:
                        self._feed_decoder_token(prepared, decoder, generation, event.token)
                    except ApiError as exc:
                        # Headers are already SSE; report in-band and end the stream.
                        self._sse_json(exc.body())
                        self._sse_done()
                        self._metric_finish = "error"
                        return 200
                elif event.kind == "done":
                    done = event.done
                    break
                elif event.kind in ("error", "engine_error"):
                    error_event = event
                    break

            if error_event is not None:
                error = _engine_error(error_event)
                self._sse_json(error.body())
                self._sse_done()
                self._metric_finish = "error"
                return 200
            assert done is not None
            finish = decoder.finish(done.finish)
            if finish == "cancelled":
                error = ApiError(
                    500, "engine cancelled the request without a client cancel",
                    error_type="server_error", code="engine_error",
                )
                self._sse_json(error.body())
                self._sse_done()
                self._metric_finish = "error"
                return 200
            self._metric_completion = int(done.generated)
            self._metric_finish = finish
            timings = timings_json(done)

            if prepared.endpoint == "chat":
                self._sse_json(self._chat_chunk(
                    cmpl_id, created, {}, finish_reason=finish,
                    include_usage=include_usage,
                    timings=None if include_usage else timings,
                ))
                if include_usage:
                    payload = {
                        "id": cmpl_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": self.ctx.config.model_id,
                        "choices": [],
                        "usage": usage_json(done),
                        "timings": timings,
                    }
                    self._sse_json(payload)
            else:
                self._sse_json(self._completion_chunk(
                    cmpl_id, created, "", finish_reason=finish,
                    include_usage=include_usage,
                    timings=None if include_usage else timings,
                ))
                if include_usage:
                    payload = {
                        "id": cmpl_id,
                        "object": "text_completion",
                        "created": created,
                        "model": self.ctx.config.model_id,
                        "choices": [],
                        "usage": usage_json(done),
                        "timings": timings,
                    }
                    self._sse_json(payload)
            self._sse_done()
            return 200
        finally:
            pass


def create_http_server(ctx: AppContext, host: str, port: int) -> DSV41HTTPServer:
    return DSV41HTTPServer((host, int(port)), ctx)


def serve_runtime(config, engine: EngineSupervisor, tokenizer, template: ChatTemplate,
                  metrics: Metrics | None = None) -> tuple[DSV41HTTPServer, AppContext]:
    """Create the HTTP server (not yet serving) for the given components."""
    ctx = AppContext(config, engine, tokenizer, template, metrics)
    return create_http_server(ctx, config.host, int(config.port)), ctx
