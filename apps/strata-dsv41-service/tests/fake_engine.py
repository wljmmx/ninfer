#!/usr/bin/env python3
"""CPU-only fake of ``strata-dsv41 --serve`` for service tests.

It implements the observable line protocol (READY/GEN/T/DONE/ERR/STOP/QUIT,
single and multi/rid modes) with scripted tokens and deterministic fault hooks.
It never touches CUDA or model weights.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import sys
import threading
import time


class Fake:
    def __init__(self, args):
        self.args = args
        self.multi = args.parallel > 1
        self.write_lock = threading.Lock()
        self.record_lock = threading.Lock()
        self.stop_all = threading.Event()
        self.stop_rids: dict[int, threading.Event] = {}
        self.stop_lock = threading.Lock()
        self.quit_event = threading.Event()
        self.reply_ids = [int(x) for x in args.reply_ids.split(",") if x.strip() != ""]
        self.crashed = threading.Event()
        self.generations = 0
        self.generations_lock = threading.Lock()
        self.threads: list[threading.Thread] = []

    # ------------------------------------------------------------------ output
    def emit(self, line: str) -> None:
        with self.write_lock:
            sys.stdout.write(line + "\n")
            sys.stdout.flush()
        self.record("out", line)

    def record(self, kind: str, line: str) -> None:
        if not self.args.record:
            return
        with self.record_lock:
            with open(self.args.record, "a", encoding="utf-8") as fh:
                fh.write(json.dumps({"kind": kind, "line": line}, ensure_ascii=False) + "\n")
                fh.flush()

    # ------------------------------------------------------------------ stdin
    def reader(self) -> None:
        for raw in sys.stdin:
            line = raw.rstrip("\r\n")
            if not line:
                continue
            self.record("cmd", line)
            if line == "QUIT":
                self.quit_event.set()
                self.stop_all.set()
                self.cancel_all_rids()
                continue
            if line == "STOP":
                self.stop_all.set()
                self.cancel_all_rids()
                continue
            if line.startswith("STOP "):
                rid = _int(line.split(" ", 1)[1])
                if rid is not None:
                    with self.stop_lock:
                        self.stop_rids.setdefault(rid, threading.Event()).set()
                continue
            self.commands.put(line)
        self.quit_event.set()

    def cancel_all_rids(self) -> None:
        with self.stop_lock:
            for event in self.stop_rids.values():
                event.set()

    def rid_stopped(self, rid):
        if self.stop_all.is_set():
            return True
        with self.stop_lock:
            event = self.stop_rids.get(rid) if rid is not None else None
            return bool(event and event.is_set())

    # ------------------------------------------------------------------ commands
    def parse_gen(self, line: str):
        parts = line.split()
        if len(parts) < 3 or parts[0] not in ("GEN", "GENI"):
            return None
        geni = parts[0] == "GENI"
        try:
            max_new = int(parts[1])
        except ValueError:
            return None
        rid = None
        pen = None
        tokens: list[str] = []
        picture_file = None
        for part in parts[2:]:
            if "=" in part:
                key, value = part.split("=", 1)
                if key == "rid":
                    rid = _int(value)
                if key == "penalty_last_n":
                    pen = _int(value)
            else:
                if geni and picture_file is None:
                    picture_file = part
                    continue
                tokens = part.split(",") if part else []
                break
        ids = [int(x) for x in tokens if x != ""]
        return {"line": line, "max_new": max_new, "rid": rid, "ids": ids,
                "geni": geni, "picture_file": picture_file}

    def run_generation(self, command: dict) -> None:
        rid = command["rid"]
        tag = f" {rid}" if self.multi else ""
        ids = command["ids"]
        picture_file = command.get("picture_file")
        if picture_file:
            try:
                with open(picture_file, "rb") as fh:
                    head = fh.read(4)
                info = {
                    "kind": "picture",
                    "path": picture_file,
                    "exists": True,
                    "size": os.path.getsize(picture_file),
                    "magic": head.decode("ascii", "replace"),
                }
            except OSError as exc:
                info = {"kind": "picture", "path": picture_file, "exists": False,
                        "error": str(exc)}
            self.record("meta", json.dumps(info))
        if self.args.err_message:
            self.emit(f"ERR{tag} {self.args.err_message}")
            if self.args.err_follow_done:
                self.emit(
                    f"DONE{tag} 0 {len(ids)} 1.0 0.0 cancel 0 0 0 0 0"
                    if not self.multi
                    else f"DONE {rid} 0 {len(ids)} 1.0 0.0 cancel 0 0 0 0 0"
                )
            return
        produced = 0
        reply = self.reply_ids[: self.args.max_new] if self.args.max_new else self.reply_ids
        for token in reply:
            if self.quit_event.is_set() or self.rid_stopped(rid):
                break
            if self.args.err_after_tokens is not None and produced >= self.args.err_after_tokens:
                self.emit(f"ERR{tag} scripted failure after {produced} tokens")
                return
            if self.args.crash_after_tokens is not None and produced >= self.args.crash_after_tokens:
                os._exit(3)
            self.emit(f"T{tag} {token}" if self.multi else f"T {token}")
            produced += 1
            if self.args.delay_ms > 0:
                time.sleep(self.args.delay_ms / 1000.0)
        finish = "cancel" if self.rid_stopped(rid) or self.quit_event.is_set() else self.args.finish
        done = (
            f"DONE {rid} {produced} {len(ids)} 1.0 {max(0.0, produced * self.args.delay_ms):.1f} "
            f"{finish} 0 0 0 0 0"
            if self.multi
            else f"DONE {produced} {len(ids)} 1.0 {max(0.0, produced * self.args.delay_ms):.1f} "
                 f"{finish} 0 0 0 0 0"
        )
        if not self.quit_event.is_set():
            self.emit(done)
        with self.generations_lock:
            self.generations += 1
            completed = self.generations
        if self.args.exit_after_requests is not None and completed >= self.args.exit_after_requests:
            time.sleep(0.05)
            os._exit(4)

    # ------------------------------------------------------------------ main
    def run(self) -> int:
        if self.args.crash_before_ready:
            print("fake engine: crashing before READY", file=sys.stderr)
            return 2
        if self.args.hang_before_ready:
            time.sleep(3600)
            return 0
        if self.args.ready_delay_ms > 0:
            time.sleep(self.args.ready_delay_ms / 1000.0)
        self.emit("INFO fake-dsv41 build test")
        if self.multi:
            self.emit(f"READY {self.args.context} stop multi={self.args.parallel}")
        else:
            self.emit(f"READY {self.args.context} stop")
        self.commands: "queue.Queue[str]" = queue.Queue()
        threading.Thread(target=self.reader, name="fake-stdin", daemon=True).start()

        while not self.quit_event.is_set():
            try:
                line = self.commands.get(timeout=0.05)
            except queue.Empty:
                # In multi mode, exit when all request threads completed and
                # QUIT was seen; otherwise keep waiting.
                continue
            if line == "QUIT":
                break
            command = self.parse_gen(line)
            if command is None:
                self.emit("ERR expected: GEN <max_new> [keys] <ids>")
                continue
            if self.multi and command["rid"] is None:
                self.emit("ERR this engine runs several conversations: GEN needs rid=<id>")
                continue
            if self.multi:
                thread = threading.Thread(target=self.run_generation, args=(command,), daemon=True)
                self.threads.append(thread)
                thread.start()
            else:
                self.stop_all.clear()
                self.run_generation(command)
        if self.multi:
            for thread in self.threads:
                thread.join(timeout=1.0)
        return 0


def _int(value: str):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--serve", action="store_true")
    parser.add_argument("--parallel", type=int, default=1)
    parser.add_argument("--context", type=int, default=32768)
    parser.add_argument("--reply-ids", default="")
    parser.add_argument("--max-new", type=int, default=0, help="truncate reply to this many tokens (0=all)")
    parser.add_argument("--delay-ms", type=float, default=0.0)
    parser.add_argument("--finish", default="length")
    parser.add_argument("--err-message", default=None)
    parser.add_argument("--err-after-tokens", type=int, default=None)
    parser.add_argument("--err-follow-done", action="store_true")
    parser.add_argument("--crash-after-tokens", type=int, default=None)
    parser.add_argument("--crash-before-ready", action="store_true")
    parser.add_argument("--hang-before-ready", action="store_true")
    parser.add_argument("--exit-after-requests", type=int, default=None)
    parser.add_argument("--ready-delay-ms", type=float, default=0.0)
    parser.add_argument("--record", default=None)
    args = parser.parse_args()
    if not args.serve:
        parser.error("this test double only supports --serve")
    return Fake(args).run()


if __name__ == "__main__":
    raise SystemExit(main())
