"""Error types shared by the request parser, the engine supervisor and HTTP."""

from __future__ import annotations


class ApiError(Exception):
    """An error that is safe to show to an HTTP client.

    The default shape is the OpenAI error envelope used by ninfer-serve:
    ``{"error": {"message", "type", "param", "code"}}``.
    """

    def __init__(
        self,
        status: int,
        message: str,
        *,
        error_type: str | None = None,
        code: str | None = None,
        param: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status = int(status)
        self.message = message
        self.error_type = error_type or ("server_error" if status >= 500 else "invalid_request_error")
        self.code = code
        self.param = param

    def body(self) -> dict:
        return {
            "error": {
                "message": self.message,
                "type": self.error_type,
                "param": self.param,
                "code": self.code,
            }
        }


class EngineUnavailable(RuntimeError):
    """The engine is not ready, is shutting down, or could not accept a request."""


class RequestCancelled(Exception):
    """The HTTP client went away while waiting to be admitted."""


class TemplateRenderError(ValueError):
    """The model's chat template rejected the supplied request."""
