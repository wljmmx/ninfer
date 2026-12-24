"""Incremental detokenization, thinking split, stop strings and DSML tool calls.

The engine generates token IDs.  Output text is produced from each token's raw
bytes with an incremental UTF-8 decoder, so a multi-byte character split across
tokens is never emitted as a replacement character.

The DeepSeek-V4.1 template opens with ``<think>`` when thinking is enabled and
the model writes ``</think>`` before the answer.  Tool calls use the template's
DSML spelling::

    <｜DSML｜ calls>
    <｜DSML｜ invoke name="get_weather">
    <｜DSML｜ parameter name="city" string="true">Paris</｜DSML｜ parameter>
    </｜DSML｜ invoke>
    </｜DSML｜ calls>

This module is a small independent implementation of the observable protocol
(the upstream Strata reference is ``terminal/serve/dsml.py`` and
``terminal/serve/frontend.py``; none of that large server is vendored here).
"""

from __future__ import annotations

import codecs
import json
import re
import uuid
from dataclasses import dataclass, field
from typing import Callable

DSML = "｜DSML｜"
_THINK_CLOSE = "</think>"
_THINK_OPEN = "<think>"
_MARK = "<" + DSML

_CALLS_OPEN = re.compile(r"<｜DSML｜\s*(?:tool_|function_)?calls\s*>")
_CALLS_CLOSE = re.compile(r"</｜DSML｜\s*(?:tool_|function_)?calls\s*>")
_INVOKE_OPEN = re.compile(r'<｜DSML｜\s*invoke\s+name\s*=\s*"([^"]*)"\s*>')
_INVOKE_CLOSE = re.compile(r"</｜DSML｜\s*invoke\s*>")
_PARAM_OPEN = re.compile(
    r'<｜DSML｜\s*parameter\s+name\s*=\s*"([^"]*)"(?:\s+string\s*=\s*"(true|false)")?\s*>'
)
_PARAM_CLOSE = re.compile(r"</｜DSML｜\s*parameter\s*>")


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict = field(default_factory=dict)

    def openai(self) -> dict:
        return {
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": json.dumps(self.arguments, ensure_ascii=False, separators=(",", ":")),
            },
        }


def new_call_id() -> str:
    return "call_" + uuid.uuid4().hex[:24]


def _parse_invokes(text: str) -> list[ToolCall]:
    calls: list[ToolCall] = []
    pos = 0
    while True:
        match = _INVOKE_OPEN.search(text, pos)
        if match is None:
            break
        name = match.group(1)
        close = _INVOKE_CLOSE.search(text, match.end())
        inner = text[match.end() : close.start() if close else len(text)]
        arguments: dict = {}
        param_pos = 0
        while True:
            pm = _PARAM_OPEN.search(inner, param_pos)
            if pm is None:
                break
            param_name = pm.group(1)
            is_string = pm.group(2) != "false"
            pend = _PARAM_CLOSE.search(inner, pm.end())
            raw = inner[pm.end() : pend.start() if pend else len(inner)]
            if is_string:
                value = raw
            else:
                try:
                    value = json.loads(raw)
                except (TypeError, ValueError):
                    # Be lenient like the upstream repair path: keep a malformed
                    # non-string value as text rather than dropping the call.
                    value = raw
            arguments[param_name] = value
            param_pos = pend.end() if pend else len(inner)
        calls.append(ToolCall(id=new_call_id(), name=name, arguments=arguments))
        pos = close.end() if close else len(text)
    return calls


def parse_dsml_calls(text: str) -> tuple[str, list[ToolCall]]:
    """Split complete DSML call blocks out of final text.

    Text outside the call blocks is content (left byte-for-byte intact).  The
    parser accepts ``calls`` / ``tool_calls`` / ``function_calls`` openings and
    a missing closing invoke/calls tag, mirroring the official permissive parser.
    """
    pieces: list[str] = []
    calls: list[ToolCall] = []
    pos = 0
    while True:
        match = _CALLS_OPEN.search(text, pos)
        if match is None:
            pieces.append(text[pos:])
            break
        pieces.append(text[pos : match.start()])
        close = _CALLS_CLOSE.search(text, match.end())
        body = text[match.end() : close.start() if close else len(text)]
        calls.extend(_parse_invokes(body))
        if close is None:
            break
        pos = close.end()
    return "".join(pieces), calls


class IncrementalUTF8:
    def __init__(self) -> None:
        self._decoder = codecs.getincrementaldecoder("utf-8")("replace")

    def feed(self, data: bytes) -> str:
        return self._decoder.decode(data, final=False) if data else ""

    def finish(self) -> str:
        return self._decoder.decode(b"", final=True)


class StopMatcher:
    """Hold back the longest suffix that may become a client stop string."""

    def __init__(self, stops: list[str]) -> None:
        self.stops = [s for s in dict.fromkeys(stops or []) if s]
        self._buf = ""
        self.matched = False

    def _earliest(self, text: str) -> tuple[int, str] | None:
        best: tuple[int, str] | None = None
        for stop in self.stops:
            pos = text.find(stop)
            if pos >= 0 and (best is None or pos < best[0]):
                best = (pos, stop)
        return best

    def feed(self, text: str) -> str:
        if not self.stops:
            return text
        if self.matched:
            return ""
        self._buf += text
        found = self._earliest(self._buf)
        if found is not None:
            out = self._buf[: found[0]]
            self.matched = True
            self._buf = ""
            return out
        hold = 0
        for stop in self.stops:
            for k in range(min(len(stop) - 1, len(self._buf)), hold, -1):
                if self._buf.endswith(stop[:k]):
                    hold = k
                    break
        if hold:
            out = self._buf[:-hold]
            self._buf = self._buf[-hold:]
        else:
            out = self._buf
            self._buf = ""
        return out

    def flush(self) -> str:
        if self.matched:
            self._buf = ""
            return ""
        out = self._buf
        self._buf = ""
        return out


def _suffix_prefix_len(text: str, marker: str) -> int:
    limit = min(len(text), len(marker) - 1)
    for k in range(limit, 0, -1):
        if text.endswith(marker[:k]):
            return k
    return 0


class _ToolContentSplitter:
    """Stream content until a DSML call block opens; call text is buffered.

    Anything that is clearly not a calls opener passes through as content.  A
    potential opener (``<｜DSML｜`` without a closing ``>`` yet) is held until it
    can be decided, exactly like the upstream parser's tag hold-back.
    """

    def __init__(self) -> None:
        self._buf = ""
        self._in_calls = False
        self._call_buf = ""
        self._blocks: list[str] = []

    def feed(self, text: str) -> str:
        self._buf += text
        out: list[str] = []
        while True:
            if not self._in_calls:
                idx = self._buf.find(_MARK)
                if idx < 0:
                    keep = _suffix_prefix_len(self._buf, _MARK)
                    if keep:
                        out.append(self._buf[:-keep])
                        self._buf = self._buf[-keep:]
                    else:
                        out.append(self._buf)
                        self._buf = ""
                    break
                if idx:
                    out.append(self._buf[:idx])
                    self._buf = self._buf[idx:]
                gt = self._buf.find(">")
                if gt < 0:
                    if len(self._buf) > 2048:  # not a plausible tool opener
                        out.append(self._buf[0])
                        self._buf = self._buf[1:]
                        continue
                    break
                head = self._buf[: gt + 1]
                if _CALLS_OPEN.fullmatch(head):
                    self._in_calls = True
                    self._call_buf = head
                    self._buf = self._buf[gt + 1 :]
                    continue
                # an ordinary '<' or some other DSML-looking text
                out.append(self._buf[0])
                self._buf = self._buf[1:]
                continue
            self._call_buf += self._buf
            self._buf = ""
            close = _CALLS_CLOSE.search(self._call_buf)
            if close:
                self._blocks.append(self._call_buf[: close.end()])
                rest = self._call_buf[close.end() :]
                self._call_buf = ""
                self._buf = rest
                self._in_calls = False
                continue
            break
        return "".join(out)

    def finish(self) -> tuple[str, list[ToolCall]]:
        out: list[str] = []
        blocks = list(self._blocks)
        if self._in_calls:
            # A truncated calls block still yields any complete invokes it has.
            blocks.append(self._call_buf)
            self._call_buf = ""
            self._in_calls = False
        if self._buf:
            out.append(self._buf)
            self._buf = ""
        calls: list[ToolCall] = []
        for block in blocks:
            parsed = _parse_invokes(block)
            if parsed:
                calls.extend(parsed)
            else:
                out.append(block)
        return "".join(out), calls


class OutputDecoder:
    """Token bytes -> reasoning/content deltas (+ final tool calls) and finish reason."""

    def __init__(
        self,
        *,
        thinking: bool,
        tools_enabled: bool,
        stop_strings: list[str] | None = None,
        on_delta: Callable[[str, str], None] | None = None,
        on_tool_calls: Callable[[list[ToolCall]], None] | None = None,
    ) -> None:
        self._thinking = bool(thinking)
        self._in_think = bool(thinking)
        self._think_buf = ""
        self._utf8 = IncrementalUTF8()
        self._stop = StopMatcher(list(stop_strings or []))
        self._tools = _ToolContentSplitter() if tools_enabled else None
        self._on_delta = on_delta or (lambda kind, text: None)
        self._on_tool_calls = on_tool_calls or (lambda calls: None)
        self.tool_calls: list[ToolCall] = []
        self.finish_reason: str | None = None
        self._finished = False

    @property
    def stop_matched(self) -> bool:
        return self._stop.matched

    def feed_token_bytes(self, data: bytes) -> None:
        if self._finished:
            raise RuntimeError("OutputDecoder is already finished")
        text = self._utf8.feed(data)
        if text:
            self._feed_text(text)

    def _feed_text(self, text: str) -> None:
        text = self._stop.feed(text)
        if text:
            self._route(text)

    def _emit(self, kind: str, text: str) -> None:
        if text:
            self._on_delta(kind, text)

    def _route(self, text: str) -> None:
        if self._in_think:
            self._think_buf += text
            idx = self._think_buf.find(_THINK_CLOSE)
            if idx >= 0:
                before = self._think_buf[:idx]
                if before:
                    self._emit("reasoning", before)
                rest = self._think_buf[idx + len(_THINK_CLOSE) :]
                self._think_buf = ""
                self._in_think = False
                if rest:
                    self._route_content(rest)
            else:
                keep = _suffix_prefix_len(self._think_buf, _THINK_CLOSE)
                if len(self._think_buf) > keep:
                    emitted = self._think_buf[: len(self._think_buf) - keep] if keep else self._think_buf
                    if emitted:
                        self._emit("reasoning", emitted)
                    self._think_buf = self._think_buf[-keep:] if keep else ""
        else:
            self._route_content(text)

    def _route_content(self, text: str) -> None:
        if self._tools is not None:
            text = self._tools.feed(text)
        if text:
            self._emit("content", text)

    def finish(self, engine_finish: str | None) -> str:
        if self._finished:
            return self.finish_reason or "stop"
        self._finished = True
        tail = self._utf8.finish()
        if tail:
            self._feed_text(tail)
        tail = self._stop.flush()
        if tail:
            self._route(tail)
        if self._in_think:
            if self._think_buf:
                self._emit("reasoning", self._think_buf)
            self._think_buf = ""
            self._in_think = False
        if self._tools is not None:
            safe, calls = self._tools.finish()
            if safe:
                self._emit("content", safe)
            if calls:
                self.tool_calls = calls
                self._on_tool_calls(calls)
        if self.tool_calls:
            finish = "tool_calls"
        elif self._stop.matched:
            finish = "stop"
        elif engine_finish == "length":
            finish = "length"
        elif engine_finish == "cancel":
            finish = "cancelled"
        else:
            finish = "stop"
        self.finish_reason = finish
        return finish
