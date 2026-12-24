"""Small thread-safe Prometheus metrics registry for the DSV41 service."""

from __future__ import annotations

import math
import threading
import time
from collections import Counter

from . import __version__


def _escape(value: str) -> str:
    return str(value).replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _number(value: float) -> str:
    value = float(value)
    if not math.isfinite(value):
        return "0"
    return repr(value)


class Metrics:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.started = time.time()
        self.requests: Counter[tuple[str, str]] = Counter()
        self.finishes: Counter[str] = Counter()
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.duration_sum = 0.0
        self.duration_count = 0
        self.sse_disconnects = 0
        self.cancelled_requests = 0

    def record(self, endpoint: str, status: int, duration: float,
               prompt_tokens: int = 0, completion_tokens: int = 0,
               finish_reason: str | None = None) -> None:
        with self._lock:
            self.requests[(endpoint, str(status))] += 1
            self.duration_sum += max(0.0, float(duration))
            self.duration_count += 1
            if prompt_tokens:
                self.prompt_tokens += int(prompt_tokens)
            if completion_tokens:
                self.completion_tokens += int(completion_tokens)
            if finish_reason:
                self.finishes[str(finish_reason)] += 1

    def record_disconnect(self) -> None:
        with self._lock:
            self.sse_disconnects += 1
            self.cancelled_requests += 1

    def render(self, engine_snapshot: dict) -> str:
        with self._lock:
            requests = sorted(self.requests.items())
            finishes = sorted(self.finishes.items())
            prompt_tokens = self.prompt_tokens
            completion_tokens = self.completion_tokens
            duration_sum = self.duration_sum
            duration_count = self.duration_count
            sse_disconnects = self.sse_disconnects
            cancelled_requests = self.cancelled_requests
            started = self.started

        lines: list[str] = []
        add = lines.append

        def metric(name: str, kind: str, help_text: str, samples: list[tuple[str, float | str]]) -> None:
            add(f"# HELP {name} {help_text}")
            add(f"# TYPE {name} {kind}")
            for labels, value in samples:
                add(f"{name}{labels} {value}")

        metric(
            "strata_dsv41_service_info", "gauge",
            "Build identity of the DSV41 HTTP wrapper.",
            [(f'{{version="{_escape(__version__)}"}}', 1)],
        )
        metric(
            "strata_dsv41_service_start_time_seconds", "gauge",
            "Unix time when the HTTP service started.",
            [("", _number(started))],
        )
        metric(
            "strata_dsv41_requests_total", "counter",
            "HTTP requests handled by endpoint and status code.",
            [
                (f'{{endpoint="{_escape(endpoint)}",status="{_escape(status)}"}}', count)
                for (endpoint, status), count in requests
            ],
        )
        metric(
            "strata_dsv41_request_duration_seconds_sum", "counter",
            "Sum of handled HTTP request durations in seconds.",
            [("", _number(duration_sum))],
        )
        metric(
            "strata_dsv41_request_duration_seconds_count", "counter",
            "Number of handled HTTP request durations.",
            [("", duration_count)],
        )
        metric(
            "strata_dsv41_generations_total", "counter",
            "Completed generation requests by finish reason.",
            [
                (f'{{finish_reason="{_escape(reason)}"}}', count)
                for reason, count in finishes
            ],
        )
        metric(
            "strata_dsv41_prompt_tokens_total", "counter",
            "Prompt tokens admitted to generations.",
            [("", prompt_tokens)],
        )
        metric(
            "strata_dsv41_completion_tokens_total", "counter",
            "Completion tokens emitted by generations (engine produced count).",
            [("", completion_tokens)],
        )
        metric(
            "strata_dsv41_sse_disconnects_total", "counter",
            "SSE responses whose client disconnected and triggered STOP.",
            [("", sse_disconnects)],
        )
        metric(
            "strata_dsv41_cancelled_requests_total", "counter",
            "Requests cancelled because their client went away.",
            [("", cancelled_requests)],
        )
        metric(
            "strata_dsv41_requests_in_flight", "gauge",
            "Engine generation requests currently owning a concurrency slot.",
            [("", int(engine_snapshot.get("active_requests") or 0))],
        )
        metric(
            "strata_dsv41_requests_queued", "gauge",
            "Generation requests waiting for a concurrency slot.",
            [("", int(engine_snapshot.get("waiting_requests") or 0))],
        )
        metric(
            "strata_dsv41_engine_ready", "gauge",
            "1 when the engine has printed READY and is accepting GEN commands.",
            [("", 1 if engine_snapshot.get("ready") else 0)],
        )
        metric(
            "strata_dsv41_engine_restarts_total", "counter",
            "Engine re-spawns by the supervisor (initial spawn not counted).",
            [("", int(engine_snapshot.get("restarts") or 0))],
        )
        metric(
            "strata_dsv41_engine_state", "gauge",
            "Current supervisor state (1 for the state named by the label).",
            [
                (f'{{state="{_escape(str(engine_snapshot.get("state") or "unknown"))}"}}', 1)
            ],
        )
        metric(
            "strata_dsv41_engine_max_context", "gauge",
            "Max context reported by the engine's READY line (or configured before ready).",
            [("", int(engine_snapshot.get("max_context") or 0))],
        )
        return "\n".join(lines) + "\n"
