#!/usr/bin/env python3
"""Run one ninfer-serve A/B arm for the three-tier memory audit.

The script is intentionally stdlib-only and read-only with respect to the
engine: it starts a fresh ninfer-serve process, sends C concurrent greedy chat
requests, samples `/control/state` (including its `tiers` object), samples
OS memory/GPU/disk at key checkpoints, and preserves server stderr + request
JSONL for the Q8 probe and the batch-MTP comparisons.

Examples (from the repository root, no NINFER_* inherited unless --env/inherit):
  python bench/tier_audit/run_serve_ab.py --serve build-win/apps/ninfer-serve.exe \
      --artifact <q4native.ninfer> --concurrency 8 --spec none --output <dir>/c8_none
  python bench/tier_audit/run_serve_ab.py ... --concurrency 8 --spec mtp --draft-tokens 7 --probe
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import http.client
import json
import os
import pathlib
import re
import signal
import socket
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from typing import Any

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
from parse_q8_probe import summarize_records, parse_lines  # noqa: E402

DEFAULT_PROMPT = (
    "You are a careful technical assistant. Explain, in concise prose, why a "
    "three-tier memory design separates authoritative KV/state data from "
    "device caches. Then list three practical checks an engineer should run "
    "when a high-concurrency decode burst is slower than expected. Do not "
    "repeat this prompt; answer in less than 300 words."
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serve", type=pathlib.Path, required=True, help="ninfer-serve executable")
    parser.add_argument("--artifact", type=pathlib.Path, required=True, help=".ninfer artifact")
    parser.add_argument("--output", type=pathlib.Path, required=True, help="run output directory")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--spec", choices=("none", "mtp", "dflash2"), default="none")
    parser.add_argument("--draft-tokens", type=int, default=0)
    parser.add_argument("--max-context", type=int, default=262144)
    parser.add_argument("--max-pending-requests", type=int, default=16)
    parser.add_argument("--prefill-chunk", type=int, default=4096)
    parser.add_argument("--kv-dtype", default="rk4v4")
    parser.add_argument("--kv-capacity", default="auto")
    parser.add_argument("--kv-residency-slack-mib", default="auto")
    parser.add_argument("--kv-evict", default="auto")
    parser.add_argument("--controller-mode", default="auto", choices=("auto", "stable", "performance", "repeatable"))
    parser.add_argument("--model-id", default="qwen4-35b-a3b")
    parser.add_argument("--port", type=int, default=0, help="0 picks a free localhost port")
    parser.add_argument("--vision", action="store_true", help="pass --vision (off is the clean text arm)")
    parser.add_argument("--prefix-reuse", action="store_true", help="keep prefix reuse (default: pass --no-prefix-reuse)")
    parser.add_argument("--greedy", action="store_true", default=True)
    parser.add_argument("--max-tokens", type=int, default=64, help="max_completion_tokens per request")
    parser.add_argument("--rounds", type=int, default=1, help="main concurrent rounds")
    parser.add_argument("--warmup-rounds", type=int, default=0, help="short warmup rounds before main")
    parser.add_argument("--warmup-tokens", type=int, default=4)
    parser.add_argument("--prompt", default="", help="prompt text (default: built-in short prompt)")
    parser.add_argument("--prompt-file", type=pathlib.Path, help="read prompt text from a UTF-8 file")
    parser.add_argument("--seed", type=int, default=20261231)
    parser.add_argument("--request-timeout", type=float, default=1800.0)
    parser.add_argument("--ready-timeout", type=float, default=900.0)
    parser.add_argument("--poll-ms", type=int, default=500, help="control/state polling interval")
    parser.add_argument("--settle-seconds", type=float, default=2.0)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--probe", action="store_true", help="set NINFER_NAN_PROBE=1 for the [linear] census")
    parser.add_argument("--env", action="append", default=[], metavar="KEY=VALUE", help="extra child env (repeatable)")
    parser.add_argument("--extra-arg", action="append", default=[], help="extra serve argument (repeatable)")
    parser.add_argument("--inherit-env", action="store_true", help="keep inherited NINFER_* variables")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="print command/env and exit")
    return parser.parse_args(argv)


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def parse_env(items: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep or not key:
            raise SystemExit(f"--env expects KEY=VALUE, got {item!r}")
        out[key] = value
    return out


def make_env(args: argparse.Namespace) -> dict[str, str]:
    inherited = os.environ if args.inherit_env else {
        key: value for key, value in os.environ.items() if not key.startswith("NINFER_")
    }
    env = dict(inherited)
    env.update(parse_env(args.env))
    if args.probe:
        env["NINFER_NAN_PROBE"] = "1"
    return env


def build_command(args: argparse.Namespace, port: int, output: pathlib.Path, env: dict[str, str]) -> list[str]:
    command = [
        str(args.serve.resolve()),
        str(args.artifact.resolve()),
        "--host", "127.0.0.1",
        "--port", str(port),
        "--model-id", args.model_id,
        "--max-context", str(args.max_context),
        "--max-concurrency", str(args.concurrency),
        "--max-pending-requests", str(args.max_pending_requests),
        "--prefill-chunk", str(args.prefill_chunk),
        "--kv-dtype", args.kv_dtype,
        "--kv-capacity", args.kv_capacity,
        "--kv-residency-slack-mib", args.kv_residency_slack_mib,
        "--kv-evict", args.kv_evict,
        "--controller-mode", args.controller_mode,
        "--preserve-thinking",
        "--default-max-tokens", str(args.max_tokens),
        "--log-stats-interval-ms", "0",
        "--request-log-jsonl", str((output / "server.jsonl").resolve()),
    ]
    if not args.prefix_reuse:
        command.append("--no-prefix-reuse")
    if args.vision:
        command.append("--vision")
    if args.greedy:
        command.append("--greedy")
    if args.spec == "mtp":
        if args.draft_tokens < 1 or args.draft_tokens > 15:
            raise SystemExit("--spec mtp requires --draft-tokens 1..15")
        command.extend(["--spec", "mtp", "--draft-tokens", str(args.draft_tokens)])
    elif args.spec == "dflash2":
        if args.draft_tokens < 1 or args.draft_tokens > 15:
            raise SystemExit("--spec dflash2 requires --draft-tokens 1..15")
        command.extend(["--spec", "dflash2", "--draft-tokens", str(args.draft_tokens)])
    else:
        command.extend(["--spec", "none"])
    command.extend(args.extra_arg)
    return command


def http_json(port: int, path: str, timeout: float = 5.0) -> Any:
    url = f"http://127.0.0.1:{port}{path}"
    with urllib.request.urlopen(url, timeout=timeout) as response:
        body = response.read()
    return json.loads(body.decode("utf-8"))


def wait_ready(args: argparse.Namespace, proc: subprocess.Popen[Any], port: int) -> dict[str, Any]:
    deadline = time.monotonic() + args.ready_timeout
    last_error = ""
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited before becoming ready (code {proc.returncode})")
        try:
            health = http_json(port, "/health", timeout=2.0)
            return health if isinstance(health, dict) else {"health": health}
        except Exception as exc:  # 503 during warmup is expected
            last_error = repr(exc)
        time.sleep(1.0)
    raise TimeoutError(f"server did not become ready in {args.ready_timeout}s: {last_error}")


def windows_memory() -> dict[str, Any] | None:
    if os.name != "nt":
        return None

    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    try:
        status = MEMORYSTATUSEX()
        status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return None
        mib = 1024.0 * 1024.0
        return {
            "total_phys_mib": status.ullTotalPhys / mib,
            "avail_phys_mib": status.ullAvailPhys / mib,
            "total_commit_mib": status.ullTotalPageFile / mib,
            "avail_commit_mib": status.ullAvailPageFile / mib,
            "memory_load_percent": status.dwMemoryLoad,
        }
    except Exception:
        return None


def linux_memory() -> dict[str, Any] | None:
    try:
        info: dict[str, int] = {}
        for line in pathlib.Path("/proc/meminfo").read_text().splitlines():
            key, _, rest = line.partition(":")
            fields = rest.split()
            if fields:
                info[key.strip()] = int(fields[0])
        mib = 1024.0
        return {
            "total_phys_mib": info.get("MemTotal", 0) / mib,
            "avail_phys_mib": info.get("MemAvailable", 0) / mib,
            "total_commit_mib": (info.get("CommitLimit", 0)) / mib,
            "avail_commit_mib": (info.get("CommitLimit", 0) - info.get("Committed_AS", 0)) / mib,
            "memory_load_percent": None,
        }
    except Exception:
        return None


def disk_snapshot(paths: list[pathlib.Path]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    seen: set[str] = set()
    for raw in paths:
        raw = pathlib.Path(raw)
        try:
            path = raw.resolve()
        except OSError:
            path = raw
        key = str(path)
        if key in seen or not path.exists():
            continue
        seen.add(key)
        try:
            usage = shutil.disk_usage(path)
            out[key] = {
                "total_mib": usage.total / 1048576.0,
                "used_mib": usage.used / 1048576.0,
                "free_mib": usage.free / 1048576.0,
            }
        except OSError as exc:
            out[key] = {"error": str(exc)}
    return out


def tier_file_scan(directories: list[pathlib.Path]) -> list[dict[str, Any]]:
    matches: dict[str, dict[str, Any]] = {}
    for directory in directories:
        try:
            root = directory
            if not root.exists():
                continue
            candidates: list[pathlib.Path] = []
            for pattern in ("ninfer_qsa_tier_*.bin", "ninfer-kv-spill*.bin"):
                candidates.extend(root.glob(pattern))
            run_dirs = list(root.glob("ninfer-run-*"))
            if root.name.startswith("ninfer-run-") or "tier" in root.name.lower():
                run_dirs.append(root)
            for run_dir in run_dirs:
                for pattern in ("ninfer_qsa_tier_*.bin", "ninfer-kv-spill*.bin"):
                    candidates.extend(run_dir.rglob(pattern))
            for path in candidates:
                key = str(path.resolve())
                try:
                    stat = path.stat()
                    matches[key] = {
                        "path": key,
                        "bytes": stat.st_size,
                        "size_mib": stat.st_size / 1048576.0,
                    }
                except OSError as exc:
                    matches[key] = {"path": key, "error": str(exc)}
        except OSError:
            continue
    return sorted(matches.values(), key=lambda item: item["path"])


def nvidia_snapshot(gpu: int) -> dict[str, Any] | None:
    try:
        completed = subprocess.run(
            [
                "nvidia-smi",
                f"--id={gpu}",
                "--query-gpu=index,name,memory.total,memory.used,memory.free,utilization.gpu,clocks.sm,power.draw",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True, text=True, timeout=8, check=False,
        )
        if completed.returncode != 0:
            return {"error": completed.stderr.strip() or completed.stdout.strip()}
        line = next((ln.strip() for ln in completed.stdout.splitlines() if ln.strip()), "")
        fields = [part.strip() for part in line.split(",")]
        if len(fields) < 8:
            return {"raw": line}
        return {
            "index": fields[0],
            "name": fields[1],
            "memory_total_mib": float(fields[2]),
            "memory_used_mib": float(fields[3]),
            "memory_free_mib": float(fields[4]),
            "utilization_gpu_percent": float(fields[5]),
            "sm_clock_mhz": float(fields[6]),
            "power_draw_w": float(fields[7]),
        }
    except Exception as exc:
        return {"error": repr(exc)}


def system_snapshot(gpu: int, disk_paths: list[pathlib.Path], ssd_dirs: list[pathlib.Path]) -> dict[str, Any]:
    return {
        "unix_time": time.time(),
        "gpu": nvidia_snapshot(gpu),
        "ram": windows_memory() if os.name == "nt" else linux_memory(),
        "disk": disk_snapshot(disk_paths),
        "tier_files": tier_file_scan(ssd_dirs),
    }


def selected_state(state: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(state, dict):
        return state
    controller = state.get("controller") or {}
    tiers = state.get("tiers") or {}
    return {
        "ok": state.get("ok"),
        "runtime": state.get("runtime"),
        "loop": state.get("loop"),
        "wddm": controller.get("wddm_governor"),
        "tiers": tiers,
    }


def make_payload(args: argparse.Namespace, prompt: str, lane: int, round_index: int, seed: int, max_tokens: int) -> dict[str, Any]:
    content = prompt.rstrip() + f"\n\n[request round={round_index} lane={lane}]"
    return {
        "model": args.model_id,
        "messages": [{"role": "user", "content": content}],
        "max_completion_tokens": max_tokens,
        "stream": False,
        "seed": seed,
        "enable_thinking": False,
    }


def send_request(port: int, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
    body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    started = time.time()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request(
            "POST", "/v1/chat/completions", body=body,
            headers={
                "Accept": "application/json",
                "Content-Type": "application/json",
                "Content-Length": str(len(body)),
                "Connection": "close",
            },
        )
        response = conn.getresponse()
        raw = response.read()
        elapsed = time.time() - started
        if response.status != 200:
            return {
                "ok": False, "status": response.status, "elapsed_s": elapsed,
                "error": raw.decode("utf-8", errors="replace")[:2000],
            }
        parsed = json.loads(raw.decode("utf-8"))
        choice = (parsed.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        content = message.get("content") or ""
        usage = parsed.get("usage") or {}
        return {
            "ok": True,
            "status": response.status,
            "elapsed_s": elapsed,
            "content": content,
            "content_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
        }
    except Exception as exc:
        return {"ok": False, "elapsed_s": time.time() - started, "error": repr(exc)}
    finally:
        try:
            conn.close()
        except Exception:
            pass


class StatePoller(threading.Thread):
    def __init__(self, port: int, output: pathlib.Path, interval_s: float, phase_lock: threading.Lock, phase_ref: dict[str, str]):
        super().__init__(daemon=True)
        self.port = port
        self.output = output
        self.interval_s = interval_s
        self.phase_lock = phase_lock
        self.phase_ref = phase_ref
        self.stop_event = threading.Event()
        self.errors: list[str] = []
        self.samples = 0
        self.path = output / "telemetry.jsonl"

    def run(self) -> None:
        started = time.time()
        with self.path.open("a", encoding="utf-8") as handle:
            while not self.stop_event.wait(self.interval_s):
                with self.phase_lock:
                    phase = self.phase_ref.get("phase", "unknown")
                try:
                    state = http_json(self.port, "/control/state", timeout=2.0)
                except Exception as exc:
                    self.errors.append(repr(exc))
                    continue
                sample = {"t_s": round(time.time() - started, 3), "phase": phase, "state": selected_state(state)}
                handle.write(json.dumps(sample, ensure_ascii=False, separators=(",", ":")) + "\n")
                handle.flush()
                self.samples += 1

    def stop(self) -> None:
        self.stop_event.set()


def sha_ids(ids: Any) -> str | None:
    if not isinstance(ids, list):
        return None
    try:
        text = ",".join(str(int(value)) for value in ids)
    except Exception:
        return None
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def read_request_log(path: pathlib.Path) -> tuple[dict[str, Any] | None, list[dict[str, Any]], list[dict[str, Any]]]:
    start: dict[str, Any] | None = None
    done: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    if not path.exists():
        return start, done, errors
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        event = record.get("event")
        if event == "server_start" and start is None:
            start = record
        elif event == "request_done":
            done.append(record)
        elif event in ("request_error", "request_rejected"):
            errors.append(record)
    return start, done, errors


def parse_log_facts(text: str) -> dict[str, Any]:
    prefixes = {
        "recipe": ("[recipe]",),
        "defaults": ("[defaults]",),
        "qsa_tier_plan": ("[qsa-tier-plan]",),
        "qsa_host_tier": ("[qsa-stream] host_tier",),
        "qsa_layers": ("[qsa-stream] layers=",),
        "qsa_backing": ("[qsa-tier] backing",),
        "qsa_host_mem": ("[qsa-stream] host_mem",),
        "qsa_warning": ("[qsa-stream] warning",),
        "host_kv": ("[host-kv]",),
        "spill": ("[spill]",),
        "state_slot_major": ("[state-slot-major]",),
        "wddm_governor": ("[wddm-governor]",),
        "plan_device": ("[plan] device",),
        "plan_host": ("[plan] host",),
        "plan_ssd": ("[plan] ssd",),
        "graph": ("[graph]",),
        "spec_verify": ("[spec-verify]",),
    }
    facts: dict[str, Any] = {key: [] for key in prefixes}
    round_graph: dict[str, Counter[str]] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        for key, needles in prefixes.items():
            if any(line.startswith(needle) for needle in needles):
                if len(facts[key]) < 40:
                    facts[key].append(line[:1000])
                break
        match = re.search(r"\[spec-mtp\] round batch=(\d+) frontier=\d+ graph=(\d+)", line)
        if match:
            round_graph.setdefault(match.group(1), Counter())[match.group(2)] += 1
    facts["spec_mtp_round_graph"] = {batch: dict(counts) for batch, counts in round_graph.items()}
    facts["spec_verify_exceeds"] = len(re.findall(r"\[spec-verify\].*exceeds", text))
    facts["spec_verify_no_capture"] = len(re.findall(r"no captured.*batch|has no captured", text, re.IGNORECASE))
    facts["ordinary_family_captured"] = bool(re.search(r"\[graph\] ordinary family captured", text))
    facts["ordinary_family_not_captured"] = bool(re.search(r"\[graph\] ordinary family NOT captured", text))
    facts["graph_skipped"] = len(re.findall(r"\[graph\] skipped", text))
    facts["merged_round_graph_queued"] = len(re.findall(r"\[spec-mtp\] merged round graph queued", text))
    facts["linear_probe_lines"] = [ln for ln in text.splitlines() if ln.startswith("[linear]")]
    return facts


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.concurrency < 1:
        raise SystemExit("--concurrency must be positive")
    if args.rounds < 0 or args.warmup_rounds < 0:
        raise SystemExit("round counts must be non-negative")

    if args.prompt_file:
        prompt = args.prompt_file.read_text(encoding="utf-8")
    elif args.prompt:
        prompt = args.prompt
    else:
        prompt = DEFAULT_PROMPT

    output = args.output.resolve()
    env = make_env(args)
    qsa_dir = pathlib.Path(env.get("NINFER_QSA_HOST_TIER_DIR") or env.get("TEMP") or env.get("TMP") or tempfile.gettempdir())
    spill_dir = pathlib.Path(env.get("NINFER_KV_SPILL_DIR") or tempfile.gettempdir())
    tier_root = pathlib.Path(env["NINFER_TIER_SSD_DIR"]) if env.get("NINFER_TIER_SSD_DIR") else None
    ssd_dirs = [qsa_dir, spill_dir] + ([tier_root] if tier_root else [])
    disk_paths = [pathlib.Path(pathlib.Path(args.artifact.resolve()).anchor or str(pathlib.Path(args.artifact).resolve().parent)),
                  pathlib.Path(args.serve.resolve()).parent, qsa_dir, spill_dir]
    if tier_root:
        disk_paths.append(tier_root)

    port = args.port or free_port()
    command = build_command(args, port, output, env)

    if args.dry_run:
        print("command:", json.dumps(command, ensure_ascii=False))
        print("env.NINFER_NAN_PROBE=", env.get("NINFER_NAN_PROBE"))
        print("output:", output)
        return 0

    if output.exists() and any(output.iterdir()):
        if not args.overwrite:
            raise SystemExit(f"output directory {output} is not empty; pass --overwrite")
    output.mkdir(parents=True, exist_ok=True)
    for stale in ("server.log", "server.jsonl", "telemetry.jsonl", "summary.json", "config.json"):
        try:
            (output / stale).unlink()
        except FileNotFoundError:
            pass

    config = {
        "command": command,
        "port": port,
        "concurrency": args.concurrency,
        "spec": args.spec,
        "draft_tokens": args.draft_tokens if args.spec != "none" else 0,
        "max_context": args.max_context,
        "max_tokens": args.max_tokens,
        "rounds": args.rounds,
        "warmup_rounds": args.warmup_rounds,
        "vision": args.vision,
        "prefix_reuse": args.prefix_reuse,
        "prompt_source": str(args.prompt_file) if args.prompt_file else ("--prompt" if args.prompt else "builtin"),
        "env_overrides": {key: value for key, value in env.items() if key.startswith("NINFER_")},
        "qsa_dir": str(qsa_dir),
        "spill_dir": str(spill_dir),
        "tier_root": str(tier_root) if tier_root else None,
        "launch_time": time.time(),
    }
    (output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    system_log: dict[str, Any] = {"before": system_snapshot(args.gpu, disk_paths, ssd_dirs)}
    log_path = output / "server.log"
    log_handle = log_path.open("w", encoding="utf-8", errors="replace")
    creationflags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
    proc: subprocess.Popen[Any] | None = None
    poller: StatePoller | None = None
    phase_lock = threading.Lock()
    phase_ref = {"phase": "launch"}
    client_rounds: list[dict[str, Any]] = []
    start_error: str | None = None
    state_final: dict[str, Any] | None = None
    try:
        proc = subprocess.Popen(
            command, cwd=str(REPO_ROOT), env=env, stdout=log_handle, stderr=subprocess.STDOUT,
            creationflags=creationflags,
        )
        health = wait_ready(args, proc, port)
        system_log["ready"] = system_snapshot(args.gpu, disk_paths, ssd_dirs)
        state_ready = selected_state(http_json(port, "/control/state", timeout=5.0))
        system_log["control_state_ready"] = state_ready
        phase_ref["phase"] = "ready"
        poller = StatePoller(port, output, max(args.poll_ms, 50) / 1000.0, phase_lock, phase_ref)
        poller.start()

        def run_round(label: str, round_index: int, max_tokens: int, seed_base: int, collect: bool) -> None:
            with phase_lock:
                phase_ref["phase"] = label
            results: list[dict[str, Any] | None] = [None] * args.concurrency
            barrier = threading.Barrier(args.concurrency)

            def worker(lane: int) -> None:
                seed = seed_base + lane
                payload = make_payload(args, prompt, lane, round_index, seed, max_tokens)
                barrier.wait()
                result = send_request(port, payload, args.request_timeout)
                result["lane"] = lane
                result["seed"] = seed
                results[lane] = result

            threads = [threading.Thread(target=worker, args=(lane,), daemon=True) for lane in range(args.concurrency)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=args.request_timeout + 30)
            round_record = {
                "label": label,
                "round_index": round_index,
                "max_tokens": max_tokens,
                "collect": collect,
                "results": results,
            }
            client_rounds.append(round_record)

        try:
            for warm in range(args.warmup_rounds):
                run_round(f"warmup-{warm}", -1 - warm, args.warmup_tokens, args.seed + 1_000_000 + warm * args.concurrency, False)
            for round_index in range(args.rounds):
                run_round(f"main-{round_index}", round_index, args.max_tokens, args.seed + round_index * args.concurrency, True)
        finally:
            with phase_lock:
                phase_ref["phase"] = "drain"
            time.sleep(max(args.settle_seconds, 0.0))
            try:
                state_final = selected_state(http_json(port, "/control/state", timeout=5.0))
            except Exception:
                state_final = None
            system_log["after"] = system_snapshot(args.gpu, disk_paths, ssd_dirs)
            if poller is not None:
                poller.stop()
                poller.join(timeout=5.0)
            try:
                state_final = selected_state(http_json(port, "/control/state", timeout=5.0)) or state_final
            except Exception:
                pass
    except Exception as exc:
        start_error = repr(exc)
    finally:
        if proc is not None and proc.poll() is None:
            try:
                if os.name == "nt":
                    proc.send_signal(signal.CTRL_BREAK_EVENT)
                else:
                    proc.send_signal(signal.SIGINT)
                proc.wait(timeout=12)
            except Exception:
                try:
                    proc.terminate()
                    proc.wait(timeout=10)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
        log_handle.close()
        if poller is not None:
            poller.stop()
            try:
                poller.join(timeout=2.0)
            except Exception:
                pass

    log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
    log_facts = parse_log_facts(log_text)
    server_start, request_done, request_errors = read_request_log(output / "server.jsonl")

    main_seeds = {
        args.seed + round_index * args.concurrency + lane
        for round_index in range(args.rounds)
        for lane in range(args.concurrency)
    }
    warm_seeds = {
        args.seed + 1_000_000 + round_index * args.concurrency + lane
        for round_index in range(args.warmup_rounds)
        for lane in range(args.concurrency)
    }
    per_request: list[dict[str, Any]] = []
    for record in request_done:
        request = record.get("request") or {}
        result = record.get("result") or {}
        timings = record.get("timings_seconds") or {}
        speculative = record.get("speculative") or {}
        seed = (request.get("sampling") or {}).get("seed")
        if seed in warm_seeds:
            continue
        if seed is None and args.warmup_rounds > 0 and args.max_tokens != args.warmup_tokens:
            if request.get("requested_output_tokens") == args.warmup_tokens:
                continue
        ids = result.get("generated_token_ids")
        done_ms = record.get("timestamp_unix_ms")
        done_s = (float(done_ms) / 1000.0) if isinstance(done_ms, (int, float)) else None
        total = float(timings.get("total") or 0.0)
        ttft = float(timings.get("ttft") or 0.0)
        decode = float(timings.get("decode") or 0.0)
        completion = int(result.get("completion_tokens") or 0)
        prompt_tokens = int(result.get("prompt_tokens") or 0)
        decode_tokens = max(completion - 1, 0)
        per_request.append(
            {
                "request_id": request.get("request_id"),
                "seed": seed,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion,
                "decode_tokens": decode_tokens,
                "decode_seconds": decode,
                "decode_tok_s": (decode_tokens / decode) if decode > 0 else None,
                "ttft_seconds": ttft,
                "total_seconds": total,
                "done_ts": done_s,
                "first_token_ts": (done_s - (total - ttft)) if done_s is not None else None,
                "token_ids_sha256": sha_ids(ids),
                "generated_token_ids": ids,
                "speculative": speculative,
                "finish_reason": result.get("finish_reason"),
                "generated_computed_prefill": result.get("computed_prefill_tokens"),
                "generated_prefix_cache_hit": result.get("prefix_cache_hit_tokens"),
            }
        )

    main_requests = [
        row for row in per_request
        if row["seed"] in main_seeds or (row["seed"] is None and row["completion_tokens"] > 0)
    ]
    decode_tokens_total = sum(row["decode_tokens"] for row in main_requests)
    completion_total = sum(row["completion_tokens"] for row in main_requests)
    prompt_total = sum(row["prompt_tokens"] for row in main_requests)
    done_ts = [row["done_ts"] for row in main_requests if row["done_ts"] is not None]
    first_ts = [row["first_token_ts"] for row in main_requests if row["first_token_ts"] is not None]
    decode_window = (max(done_ts) - min(first_ts)) if done_ts and first_ts else 0.0
    wall_window = (max(done_ts) - min(ts for ts in first_ts)) if done_ts and first_ts else 0.0
    aggregate_decode_tok_s = (decode_tokens_total / decode_window) if decode_window > 0 else None
    aggregate_completion_tok_s = (completion_total / wall_window) if wall_window > 0 else None
    drafted = sum(int(row["speculative"].get("drafted_tokens") or 0) for row in main_requests)
    accepted = sum(int(row["speculative"].get("accepted_tokens") or 0) for row in main_requests)
    speculative_rounds = sum(int(row["speculative"].get("rounds") or 0) for row in main_requests)
    fallback_steps = sum(int(row["speculative"].get("fallback_steps") or 0) for row in main_requests)
    request_hashes = {
        (str(row["seed"]) if row["seed"] is not None else f"request_{row['request_id']}"):
            row["token_ids_sha256"]
        for row in main_requests
    }
    client_errors = [
        {"round": round_record["label"], "lane": result.get("lane"), "error": result.get("error"), "status": result.get("status")}
        for round_record in client_rounds if round_record["collect"]
        for result in round_record["results"] if result is not None and not result.get("ok")
    ]

    telemetry_samples = []
    for line in (output / "telemetry.jsonl").read_text(encoding="utf-8", errors="replace").splitlines() if (output / "telemetry.jsonl").exists() else []:
        try:
            telemetry_samples.append(json.loads(line))
        except json.JSONDecodeError:
            pass

    probe_summary = summarize_records(parse_lines(log_facts.get("linear_probe_lines", [])), str(log_path))
    # Free the raw probe lines from the persisted facts; keep counts/rows in probe_summary.
    log_facts.pop("linear_probe_lines", None)

    summary = {
        "output": str(output),
        "config": config,
        "health": health if 'health' in locals() else None,
        "error": start_error,
        "client_errors": client_errors,
        "server_start": server_start,
        "request_errors": request_errors[:20],
        "request_count": {
            "total_done": len(request_done),
            "main": len(main_requests),
            "warmup": len(per_request) - len(main_requests),
        },
        "metrics": {
            "prompt_tokens_total": prompt_total,
            "completion_tokens_total": completion_total,
            "decode_tokens_total": decode_tokens_total,
            "decode_window_seconds": decode_window,
            "aggregate_decode_tok_s": aggregate_decode_tok_s,
            "aggregate_completion_tok_s_wall": aggregate_completion_tok_s,
            "per_request_decode_tok_s_median": (sorted([r["decode_tok_s"] for r in main_requests if r["decode_tok_s"] is not None])[len([r for r in main_requests if r["decode_tok_s"] is not None]) // 2] if any(r["decode_tok_s"] is not None for r in main_requests) else None),
            "per_request_ttft_seconds_median": (sorted([r["ttft_seconds"] for r in main_requests])[len(main_requests) // 2] if main_requests else None),
            "drafted_tokens": drafted,
            "accepted_tokens": accepted,
            "acceptance_rate": (accepted / drafted) if drafted else None,
            "speculative_rounds": speculative_rounds,
            "fallback_steps": fallback_steps,
            "token_hashes": request_hashes,
            "unique_token_hashes": sorted(set(request_hashes.values())),
        },
        "requests": per_request,
        "log_facts": log_facts,
        "probe": probe_summary,
        "system": system_log,
        "control_state_final": state_final,
        "telemetry_samples": len(telemetry_samples),
        "telemetry_errors": (poller.errors[:20] if poller is not None else []),
        "server_exit_code": proc.returncode if proc is not None else None,
    }
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "output": str(output),
        "error": start_error,
        "client_errors": len(client_errors),
        "aggregate_decode_tok_s": aggregate_decode_tok_s,
        "acceptance_rate": summary["metrics"]["acceptance_rate"],
        "qtype24_calls": probe_summary["qtype24"]["calls"],
        "qtype24_T_values": probe_summary["qtype24"]["T_values"],
        "free_mib_final": ((state_final or {}).get("runtime") or {}).get("free_mib"),
        "state_slots_final": ((state_final or {}).get("runtime") or {}).get("state_image_active_base_slots"),
    }, ensure_ascii=False))
    return 0 if start_error is None and not client_errors else 2


if __name__ == "__main__":
    raise SystemExit(main())
