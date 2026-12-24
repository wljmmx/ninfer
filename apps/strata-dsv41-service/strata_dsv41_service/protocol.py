"""Parser for the line protocol spoken by ``strata-dsv41 --serve``.

The vendored engine's contract (engine/src/dsv41/ds4_main.cpp):

* before ``READY`` it writes arbitrary INFO lines, then
  ``READY <max_context> stop [multi=<conversations>]``;
* requests are ``GEN <max_new> [key=value ...] <ids>`` (or ``GENI`` with a
  DSI1 picture file) and are answered with ``T`` token lines and one ``DONE``;
* ``--parallel N`` (N > 1) prints ``multi=N``, requires ``rid=<id>`` on GEN and
  tags T/PP/ERR/DONE with the rid: ``T <rid> <id>``, ``DONE <rid> <generated>
  <prompt> <prompt_ms> <decode_ms> <finish> <draft_acc> <draft_off> <reused> 0 0``;
* ``STOP`` (single) or ``STOP <rid>`` (multi) cancels, ``QUIT`` ends the engine;
* request errors are ``ERR ...``.  In multi mode a request error carries its
  rid and can arrive without a following DONE, so the wrapper treats ERR as
  terminal for that request and ignores any late DONE.

This module is deliberately permissive about additional fields (for example
new DONE counters) and ignores STAT/PP lines for request routing.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ReadyInfo:
    max_context: int
    multi: int = 1
    stop_name: str | None = None


@dataclass
class DoneInfo:
    rid: int | None
    generated: int
    prompt: int
    prompt_ms: float
    decode_ms: float
    finish: str
    drafts_accepted: int = 0
    drafts_offered: int = 0
    reused: int = 0
    extra: list[str] = field(default_factory=list)


@dataclass
class EngineEvent:
    kind: str  # token | done | error | stat | progress | engine_error
    rid: int | None = None
    token: int | None = None
    done: DoneInfo | None = None
    message: str | None = None
    data: dict | None = None


def parse_ready(line: str) -> ReadyInfo | None:
    parts = line.strip().split()
    if len(parts) < 3 or parts[0] != "READY":
        return None
    try:
        context = int(parts[1])
    except ValueError:
        return None
    info = ReadyInfo(max_context=context, stop_name=parts[2])
    for token in parts[3:]:
        if token.startswith("multi="):
            try:
                info.multi = int(token.split("=", 1)[1])
            except ValueError:
                pass
    return info


def _int_or_none(text: str) -> int | None:
    try:
        return int(text)
    except (TypeError, ValueError):
        return None


def parse_line(line: str, multi: bool) -> EngineEvent | None:
    """Parse one non-READY line.

    Returns None for informational lines (INFO, PP, STAT, unknown).  Callers
    that need STAT data can inspect ``parse_stat`` directly.
    """
    if not line:
        return None
    parts = line.split()
    if not parts:
        return None
    keyword = parts[0]

    if keyword == "T":
        if multi:
            if len(parts) < 3:
                return None
            rid = _int_or_none(parts[1])
            token = _int_or_none(parts[2])
        else:
            rid = None
            token = _int_or_none(parts[1]) if len(parts) > 1 else None
        if token is None:
            return None
        return EngineEvent(kind="token", rid=rid, token=token)

    if keyword == "DONE":
        index = 1
        rid = None
        if multi:
            if len(parts) < 2:
                return None
            rid = _int_or_none(parts[1])
            index = 2
        fields = parts[index:]
        if len(fields) < 5:
            return None
        try:
            done = DoneInfo(
                rid=rid,
                generated=int(fields[0]),
                prompt=int(fields[1]),
                prompt_ms=float(fields[2]),
                decode_ms=float(fields[3]),
                finish=fields[4],
                drafts_accepted=int(fields[5]) if len(fields) > 5 else 0,
                drafts_offered=int(fields[6]) if len(fields) > 6 else 0,
                reused=int(fields[7]) if len(fields) > 7 else 0,
                extra=fields[8:],
            )
        except (ValueError, IndexError):
            return None
        return EngineEvent(kind="done", rid=rid, done=done)

    if keyword == "ERR":
        if multi:
            if len(parts) >= 2 and _int_or_none(parts[1]) is not None:
                rid = _int_or_none(parts[1])
                message = " ".join(parts[2:])
            else:
                rid = None
                message = " ".join(parts[1:])
        else:
            rid = None
            message = " ".join(parts[1:])
        upper = message.lower()
        kind = "error"
        if not multi and "fatal gpu error" in upper:
            kind = "engine_error"
        return EngineEvent(kind=kind, rid=rid, message=message or "engine error")

    return None


def parse_stat(line: str) -> dict | None:
    """Parse the engine's periodic ``STAT k=v ...`` line (diagnostics only)."""
    parts = line.split()
    if not parts or parts[0] != "STAT":
        return None
    data: dict[str, str] = {}
    for token in parts[1:]:
        if "=" in token:
            key, value = token.split("=", 1)
            data[key] = value
    return data
