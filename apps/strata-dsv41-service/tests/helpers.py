"""Shared CPU-only test doubles and a small HTTP harness."""

from __future__ import annotations

import http.client
import json
import sys
import tempfile
import threading
import time
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]
FAKE_ENGINE = Path(__file__).resolve().with_name("fake_engine.py")
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from strata_dsv41_service.config import ServiceConfig  # noqa: E402
from strata_dsv41_service.engine import EngineSupervisor  # noqa: E402
from strata_dsv41_service.metrics import Metrics  # noqa: E402
from strata_dsv41_service.server import AppContext, create_http_server  # noqa: E402


class ByteTokenizer:
    """A byte-per-token tokenizer with the small interface the service calls."""

    tokens = list(range(256))
    special_ids = {"tokenizer.ggml.eos_token_id": 256}

    def __init__(self):
        self.eos_id = 256

    def encode(self, text: str, parse_special: bool = False) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, ids: list[int]) -> str:
        return bytes(ids).decode("utf-8", errors="replace")

    def token_bytes(self, token_id: int) -> bytes:
        if not 0 <= token_id < 256:
            raise IndexError(token_id)
        return bytes([token_id])


class FakeTemplate:
    """A stand-in for the real Jinja template; prompt text is the last message."""

    def __init__(self, prefix: str = "P:"):
        self.prefix = prefix

    def render(self, messages, tools=None, add_generation_prompt=True, **kwargs):
        last = messages[-1] if messages else {}
        content = last.get("content", "")
        if isinstance(content, list):
            content = "\n\n".join(part.get("text", "") for part in content if isinstance(part, dict))
        suffix = "|tools" if tools else ""
        return self.prefix + str(content or "") + suffix


def ids_for(text: str | bytes) -> list[int]:
    data = text.encode("utf-8") if isinstance(text, str) else text
    return list(data)


def comma_ids(text: str | bytes) -> str:
    return ",".join(str(x) for x in ids_for(text))


def test_config(**overrides) -> ServiceConfig:
    values = dict(
        model=FAKE_ENGINE,
        exe=Path(sys.executable),
        parallel=1,
        max_context=32768,
        host="127.0.0.1",
        port=0,
        model_id="test-model",
        sse_keepalive=0.2,
        startup_timeout=5.0,
        stop_timeout=3.0,
        restart_backoff=0.05,
        restart_backoff_max=0.2,
        default_max_tokens=64,
    )
    values.update(overrides)
    return ServiceConfig(**values)


class ServiceHarness:
    """Runs EngineSupervisor + HTTP server in-process against fake_engine.py."""

    def __init__(self, engine_args: list[str] | None = None, *,
                 parallel: int = 1,
                 reply: str = "hello",
                 reply_ids: list[int] | None = None,
                 tokenizer=None,
                 extra_config: dict | None = None,
                 template: FakeTemplate | None = None):
        self.tempdir = tempfile.TemporaryDirectory(prefix="dsv41-service-test-")
        self.record = Path(self.tempdir.name) / "engine.record.jsonl"
        self.config = test_config(parallel=parallel, **(extra_config or {}))
        reply_arg = ",".join(str(i) for i in reply_ids) if reply_ids is not None else comma_ids(reply)
        self.engine_args = [
            sys.executable, str(FAKE_ENGINE), "--serve", "--parallel", str(parallel),
            "--reply-ids", reply_arg, "--record", str(self.record),
        ] + list(engine_args or [])
        self.engine = EngineSupervisor(self.config, self.engine_args)
        self.tokenizer = tokenizer or ByteTokenizer()
        self.template = template or FakeTemplate()
        self.metrics = Metrics()
        self.ctx = AppContext(self.config, self.engine, self.tokenizer, self.template, self.metrics)
        self.server = create_http_server(self.ctx, "127.0.0.1", 0)
        self.host, self.port = self.server.server_address[:2]
        self._thread: threading.Thread | None = None

    # ------------------------------------------------------------------ lifecycle
    def start(self, wait_ready: bool = True, timeout: float = 6.0) -> "ServiceHarness":
        self._thread = threading.Thread(
            target=self.server.serve_forever, kwargs={"poll_interval": 0.05},
            name="test-http", daemon=True,
        )
        self._thread.start()
        self.engine.start()
        if wait_ready:
            if not self.engine.wait_until_ready(timeout):
                raise AssertionError(f"fake engine did not become ready: {self.engine.snapshot()}")
        return self

    def stop(self) -> None:
        try:
            self.server.shutdown()
            self.server.server_close()
        finally:
            try:
                self.engine.stop(timeout=3.0)
            finally:
                if self._thread is not None:
                    self._thread.join(timeout=3.0)
                self.tempdir.cleanup()

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()

    # ------------------------------------------------------------------ HTTP helpers
    def request(self, method: str, path: str, body: dict | None = None,
                headers: dict | None = None, timeout: float = 10.0):
        conn = http.client.HTTPConnection(self.host, self.port, timeout=timeout)
        hdrs = dict(headers or {})
        data = None
        if body is not None:
            data = json.dumps(body, ensure_ascii=False).encode("utf-8")
            hdrs.setdefault("Content-Type", "application/json")
        conn.request(method, path, body=data, headers=hdrs)
        response = conn.getresponse()
        raw = response.read()
        response_headers = dict(response.getheaders())
        status = response.status
        conn.close()
        return status, response_headers, raw

    def json(self, method: str, path: str, body: dict | None = None,
             headers: dict | None = None):
        status, response_headers, raw = self.request(method, path, body, headers)
        try:
            payload = json.loads(raw.decode("utf-8"))
        except Exception:  # noqa: BLE001
            payload = None
        return status, response_headers, payload, raw

    def stream(self, path: str, body: dict, headers: dict | None = None,
               timeout: float = 10.0) -> tuple[int, dict, list[str]]:
        """POST and read a complete SSE response as raw text lines."""
        conn = http.client.HTTPConnection(self.host, self.port, timeout=timeout)
        hdrs = {"Content-Type": "application/json"}
        hdrs.update(headers or {})
        payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
        conn.request("POST", path, body=payload, headers=hdrs)
        response = conn.getresponse()
        status = response.status
        response_headers = dict(response.getheaders())
        raw = response.read().decode("utf-8")
        conn.close()
        lines = raw.splitlines()
        while lines and not lines[-1].strip():
            lines.pop()
        return status, response_headers, lines

    def read_record(self) -> list[dict]:
        if not self.record.exists():
            return []
        entries = []
        for line in self.record.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    entries.append(json.loads(line))
                except ValueError:
                    pass
        return entries

    def wait_until(self, predicate, timeout: float = 5.0, interval: float = 0.05):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            value = predicate()
            if value:
                return value
            time.sleep(interval)
        return predicate()


def data_payloads(lines: list[str]) -> list[str]:
    """Extract the payload strings from SSE lines (ignoring comments/blank)."""
    out = []
    for line in lines:
        if line.startswith("data: "):
            out.append(line[len("data: "):])
    return out


def json_payloads(lines: list[str]) -> list[dict]:
    out = []
    for payload in data_payloads(lines):
        if payload == "[DONE]":
            continue
        out.append(json.loads(payload))
    return out
