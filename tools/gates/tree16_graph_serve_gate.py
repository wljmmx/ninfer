#!/usr/bin/env python3
r"""DFlash2 + Tree-16 + CUDA Graph serve gate (task-65/task-66, round 8).

The CLI single-prompt path never captures the DFlash2 Finish graph: on that path
`use_cuda_graph` is false (the family recipe only applies at 262K) and `[pack-graph] captured` is
only the drafter's internal pack graph. A real capture check therefore needs `infer-serve` with
the 262K controller recipe (auto mode + q4native expert profile) and a `--spec dflash2` model.
This gate starts a fresh serve process, sends:

  req#1 short greedy   (frontier + width <= 4*selection_blocks -> streamed Tree-16, eager Finish)
  req#2 long greedy    (prefix > 4*selection_blocks            -> captured Finish, chain)
  req#3 short non-greedy (temperature > 0                     -> captured Finish, chain)

and asserts on the serve log:

  * the DFlash2 Finish family was really captured
    (`[graph] speculative family captured: backend=dflash2 mode=finish(verify+accept)`), and
    `cuda_graph true` was in force;
  * the one-time tree bypass line is present
    (`[tree16] CUDA Graph on: tree-eligible DFlash2 round bypasses the Finish graph`);
  * streamed Tree-16 verify + accept ran on the short greedy request:
    `[qsa-tree16] layer=... mode=<storage>-streamed-dense-equivalent` and
    `[qsa-tree16] stream_commit_kv ...` / `stream_commit_index_tail ...`;
  * per-round timing (`NINFER_SPEC_ROUND_TIMING=1`, `what=finish_queued`) shows at least one
    `graph=0` round (tree eligible, eager Finish) and at least one `graph=1` round (captured
    Finish replay: warmup/long/non-greedy);
  * all three requests completed (`req#1..3 done`), no FATAL/worker failed/logic_error/CUDA error
    and no `qsa_mix: QSA tree-aware` gate violation.

The gate is deliberately read-only for defaults: it only sets process env for the child serve
(`NINFER_DF2_TREE16_CAL` left unset = default ON; `NINFER_DF2_TREE16_PROBE=1`; graph envs are
supplied so the 262K recipe applies; `NINFER_QSA_STREAMED` is NOT set so 262K auto = streamed).

Usage:
  python tools/gates/tree16_graph_serve_gate.py ^
      --exe build-win/apps/ninfer-serve.exe ^
      --artifact R:\model\qwen4_35b_a3b_abliterated_q4native\qwen4_35b_a3b_abliterated_q4native.ninfer ^
      --out .temp/tree16-graph-serve-gate
Optional: --port 11439, --out, --timeout 420, --kv-dtype rk4v4, --draft-tokens 12, --context 262144,
          --concurrency 8, --no-graph-env (only start serve and check health; skips graph assertions),
          --keep (leave the serve process running on failure for debugging).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

DEFAULT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROFILE = r"R:\.temp\qsa_stream\q4_expert_profile.bin"
SHORT_PROMPT = (
    "Write a Python function that computes the Fibonacci sequence iteratively. "
    "Include a docstring and an example."
)
LONG_PROMPT = ("The quick brown fox jumps over the lazy dog. " * 230) + " Reply with one word."
NONGREEDY_PROMPT = "Say hi in one short sentence."
ERROR_RE = re.compile(
    r"FATAL|NInfer worker failed|worker failed|CUDA error|cudaErrorStreamCapture|std::terminate|"
    r"terminate called|uncaught exception|logic_error|qsa_mix: QSA tree-aware|out of memory",
)
BYPASS_RE = re.compile(r"\[tree16\] CUDA Graph on: tree-eligible DFlash2 round bypasses the Finish graph")
MODE_RE = re.compile(r"\[qsa-tree16\] layer=\d+ .*mode=(\S+)")
COMMIT_KV_RE = re.compile(r"\[qsa-tree16\] stream_commit_kv layer=\d+ storage=(\S+) columns=(\d+) batch=(\d+)")
COMMIT_IDX_RE = re.compile(r"\[qsa-tree16\] stream_commit_index_tail layer=\d+ bits=(\d+) coarse=(\d+)")
FINISH_CAPTURED_RE = re.compile(
    r"\[graph\] speculative family captured: backend=dflash2 mode=finish\(verify\+accept\)"
)
FINISH_NOT_CAPTURED_RE = re.compile(r"\[graph\] speculative family NOT captured: backend=dflash2")
ROUND_FINISH_RE = re.compile(r"\[spec-round\] id=(\d+) graph=(\d) what=finish_queued")
REQ_DONE_RE = re.compile(r"req#(\d+) done")


def clean_env(extras: dict[str, str]) -> dict[str, str]:
    env = os.environ.copy()
    for key in list(env):
        if key.upper().startswith("NINFER_"):
            del env[key]
    env.update(extras)
    return env


def http_json(url: str, payload: dict | None = None, timeout: float = 30.0):
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(url, data=data, headers=headers,
                                     method="POST" if payload is not None else "GET")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8", errors="replace"))


def wait_health(port: int, process: subprocess.Popen, deadline_s: float) -> bool:
    deadline = time.time() + deadline_s
    while time.time() < deadline:
        if process.poll() is not None:
            return False
        try:
            health = http_json(f"http://127.0.0.1:{port}/health", timeout=3.0)
            if health.get("status") == "ok":
                return True
        except Exception:
            pass
        time.sleep(3.0)
    return False


def ask(port: int, model: str, text: str, max_tokens: int, temperature: float, tag: str) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": text}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
    }
    started = time.time()
    try:
        response = http_json(f"http://127.0.0.1:{port}/v1/chat/completions", body, timeout=600.0)
        elapsed = round(time.time() - started, 2)
        content = response["choices"][0]["message"].get("content") or ""
        return {
            "tag": tag,
            "ok": True,
            "seconds": elapsed,
            "prompt_tokens": response.get("usage", {}).get("prompt_tokens"),
            "completion_tokens": response.get("usage", {}).get("completion_tokens"),
            "finish_reason": response["choices"][0].get("finish_reason"),
            "text_head": re.sub(r"\s+", " ", content)[:80],
        }
    except Exception as error:  # noqa: BLE001
        return {"tag": tag, "ok": False, "seconds": round(time.time() - started, 2),
                "error": str(error)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--exe", type=Path, default=Path("build-win/apps/ninfer-serve.exe"))
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path(".temp/tree16-graph-serve-gate"))
    parser.add_argument("--port", type=int, default=11439)
    parser.add_argument("--timeout", type=int, default=420)
    parser.add_argument("--kv-dtype", default="rk4v4")
    parser.add_argument("--draft-tokens", type=int, default=12)
    parser.add_argument("--context", type=int, default=262144)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--profile", default=DEFAULT_PROFILE)
    parser.add_argument("--no-graph-env", action="store_true",
                        help="do not set the explicit graph env vars (diag only)")
    parser.add_argument("--keep", action="store_true")
    args = parser.parse_args()

    root = args.root.resolve()
    exe = args.exe if args.exe.is_absolute() else root / args.exe
    artifact = args.artifact if args.artifact.is_absolute() else root / args.artifact
    out = args.out if args.out.is_absolute() else root / args.out
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "serve.log"
    stdout_path = out / "serve.out"
    if not exe.exists():
        raise SystemExit(f"exe not found: {exe}")
    if not artifact.exists():
        raise SystemExit(f"artifact not found: {artifact}")

    extras = {
        "NINFER_PREFILL_HOST_STAGE": "1",
        "NINFER_DF2_TREE16_PROBE": "1",
        "NINFER_GRAPH_TRACE": "1",
        "NINFER_SPEC_ROUND_TIMING": "1",
    }
    if args.profile and Path(args.profile).exists():
        extras["NINFER_EXPERT_PROFILE"] = args.profile
    if not args.no_graph_env:
        extras.update({
            "NINFER_WINDOW_GRAPH": "1",
            "NINFER_DECODE_GPU_GRAPH": "1",
            "NINFER_HOST_LEG_GRAPH": "1",
            "NINFER_STATIC_PLACEMENT": "1",
            "NINFER_HOST_STATIC_SEATS": "1",
            "NINFER_HOST_FULL_PIN": "1",
        })
    command = [
        str(exe), str(artifact),
        "--host", "127.0.0.1", "--port", str(args.port),
        "--max-context", str(args.context), "--max-concurrency", str(args.concurrency),
        "--max-pending-requests", str(max(4, args.concurrency * 2)),
        "--prefill-chunk", "4096", "--kv-dtype", args.kv_dtype,
        "--controller-mode", "auto", "--kv-capacity", "auto",
        "--kv-residency-slack-mib", "auto", "--kv-evict", "auto",
        "--wddm-evictable-budget", "--preserve-thinking",
        "--spec", "dflash2", "--draft-tokens", str(args.draft_tokens),
        "--default-max-tokens", "64",
    ]
    env = clean_env(extras)
    with open(log_path, "wb") as log_file, open(stdout_path, "wb") as out_file:
        process = subprocess.Popen(command, cwd=str(root), env=env, stdout=out_file,
                                   stderr=log_file, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        results: list[dict] = []
        ok = wait_health(args.port, process, args.timeout)
        if ok:
            model = http_json(f"http://127.0.0.1:{args.port}/v1/models", timeout=15.0)["data"][0]["id"]
            results.append(ask(args.port, model, SHORT_PROMPT, 32, 0.0, "short-greedy"))
            results.append(ask(args.port, model, LONG_PROMPT, 16, 0.0, "long-greedy"))
            results.append(ask(args.port, model, NONGREEDY_PROMPT, 24, 0.8, "short-nongreedy"))
        time.sleep(2.0)
        if process.poll() is None and not (args.keep and not ok):
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()

    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    mode_matches = MODE_RE.findall(log_text)
    streamed_modes = sorted({mode for mode in mode_matches if "-streamed-" in mode})
    round_flags = {int(index): int(flag) for index, flag in ROUND_FINISH_RE.findall(log_text)}
    checks = {
        "serve_healthy": ok,
        "requests_ok": [item["ok"] for item in results],
        "finish_family_captured": bool(FINISH_CAPTURED_RE.search(log_text)),
        "finish_family_not_captured_line": bool(FINISH_NOT_CAPTURED_RE.search(log_text)),
        "bypass_line": bool(BYPASS_RE.search(log_text)),
        "streamed_tree_modes": streamed_modes,
        "stream_commit_kv_count": len(COMMIT_KV_RE.findall(log_text)),
        "stream_commit_index_tail_count": len(COMMIT_IDX_RE.findall(log_text)),
        "graph0_rounds": sorted(i for i, flag in round_flags.items() if flag == 0),
        "graph1_rounds": sorted(i for i, flag in round_flags.items() if flag == 1),
        "error_lines": sorted(set(ERROR_RE.findall(log_text))),
        "requests_done": sorted({int(n) for n in REQ_DONE_RE.findall(log_text)}),
    }
    failures: list[str] = []
    if not ok:
        failures.append("serve did not become healthy")
    for item in results:
        if not item["ok"]:
            failures.append(f"request {item['tag']} failed: {item.get('error')}")
    if checks["error_lines"]:
        failures.append(f"error lines present: {checks['error_lines']}")
    if not args.no_graph_env:
        if not checks["finish_family_captured"] or checks["finish_family_not_captured_line"]:
            failures.append("DFlash2 Finish graph was not captured")
        if not checks["bypass_line"]:
            failures.append("tree bypass line missing (graph-on tree round did not run)")
        if not streamed_modes:
            failures.append("no streamed tree verify mode lines ([qsa-tree16] ...-streamed-dense-equivalent)")
        if checks["stream_commit_kv_count"] == 0 or checks["stream_commit_index_tail_count"] == 0:
            failures.append("streamed tree accept commit lines missing")
        if not checks["graph0_rounds"]:
            failures.append("no graph=0 (eager Finish) round observed")
        if not checks["graph1_rounds"]:
            failures.append("no graph=1 (captured Finish replay) round observed")
        if not {1, 2, 3}.issubset(set(checks["requests_done"])):
            failures.append(f"not all requests completed: done={checks['requests_done']}")
    result = {
        "ok": not failures,
        "checks": checks,
        "failures": failures,
        "requests": results,
        "command": command,
        "env": extras,
        "log": str(log_path),
    }
    (out / "report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    lines = [
        "# Tree-16 + CUDA Graph serve gate (task-65/task-66)",
        "",
        f"- ok: **{result['ok']}**",
        f"- finish family captured: {checks['finish_family_captured']}",
        f"- bypass line: {checks['bypass_line']}",
        f"- streamed tree modes: {streamed_modes}",
        f"- stream_commit_kv: {checks['stream_commit_kv_count']}  "
        f"stream_commit_index_tail: {checks['stream_commit_index_tail_count']}",
        f"- graph=0 rounds: {checks['graph0_rounds']}",
        f"- graph=1 rounds: {checks['graph1_rounds']}",
        f"- error lines: {checks['error_lines']}",
        "",
        "| request | ok | seconds | prompt_tokens | completion_tokens | finish |",
        "|---|---|---|---|---|---|",
    ]
    for item in results:
        lines.append(
            f"| {item['tag']} | {item['ok']} | {item.get('seconds')} | "
            f"{item.get('prompt_tokens')} | {item.get('completion_tokens')} | "
            f"{item.get('finish_reason')} |")
    lines += ["", "## failures", ""] + ([f"- {item}" for item in failures] or ["- (none)"])
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"result: {'PASS' if result['ok'] else 'FAIL'}  report: {out / 'report.md'}")
    for item in failures:
        print(f"FAILURE: {item}")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
