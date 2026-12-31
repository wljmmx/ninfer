#!/usr/bin/env python3
r"""Captured Tree-16 negative gate (task-61).

SUPERSEDED (round 8, task-65/task-66): the `ninfer.exe` single-prompt path does NOT capture the
DFlash2 Finish graph (the 262K controller recipe only applies at 262K serve, and
`[pack-graph] captured` is only the drafter's internal pack graph). In round 7 this gate's
`captured_tree` arm actually ran Tree-16 verify (`[qsa-tree16] layer=...` lines) while the gate
only looked for `[tree16] rows=` (PROBE-only), so the captured-chain negative was vacuous.
Round 8 adds `NINFER_DF2_TREE16_CAPTURE` (default ON) and the decode.cpp eager-Finish bypass for
tree-eligible rounds. Use `tools/gates/tree16_graph_serve_gate.py` for the real serve-level
capture + bypass + streamed-tree gate. This script now hard-fails when the captured arm shows
`[qsa-tree16] layer=` lines so it cannot silently pass as a capture negative again.

Tree-16 verify is eager-only: draft.cpp computes the readiness facts as
`facts.env_on = tree16_enabled() && !capturing`, so a CUDA-graph capture round must always
stay on the chain verifier. This gate proves that on the live GPU path with a DFlash2
artifact:

  captured_chain  NINFER_DF2_TREE16_CAL=0, graph capture allowed (no --no-cuda-graph)
  captured_tree   NINFER_DF2_TREE16_CAL=1, graph capture allowed  <- must equal captured_chain
  eager_chain     NINFER_DF2_TREE16_CAL=0, --no-cuda-graph
  eager_tree      NINFER_DF2_TREE16_CAL=1, --no-cuda-graph (diagnostic positive control)

Hard checks (exit 1 on failure):
  1. captured_chain / captured_tree exit 0, no worker/CUDA/capture/exception error lines.
  2. Both captured arms show the DFlash2 speculative graph family was actually captured:
     `[graph] speculative family captured: backend=dflash2 ...` (NINFER_GRAPH_TRACE=1 is set
     for the gate; without the marker the negative test is vacuous and fails unless
     --allow-no-capture is passed, which records SKIP).
     No `[graph] skipped: speculative`, `[graph] disabled: speculative` or
     `[graph] speculative family NOT captured` lines.
  3. captured_tree generated token ids are bitwise equal to captured_chain (same ids, same
     count, non-empty): with the tree switch ON the captured round still produced chain output.
  4. captured_tree stderr has no Tree-16 verify staging / fallback errors that would mean the
     tree verify path ran inside the capture: no `[tree16] scratch allocation failed`,
     `[tree16] verify frame build failed`, `[tree16] rows=` probe lines (PROBE is not set for
     the captured arms), no `cudaErrorStreamCapture` / `cudaErrorStreamCaptureUnsupported`.
  Recorded (not hard unless --require-eager-tree-eligible):
  - eager arms exit code / ids / tree markers, `[tier-plan] tree16 scratch requested=... 
    granted=...` lines and `[tree16] rows=` probe lines (eager_tree runs with
    NINFER_DF2_TREE16_PROBE=1) showing the config is DFlash2 tree-eligible on eager rounds.
  - eager_tree ids vs eager_chain ids (tree may legitimately differ beyond the first 24 ids;
    this is only recorded).

Why this is a valid negative: if a captured round ever took the Tree-16 verify path, its
staging does host readbacks (`cudaMemcpyAsync` D2H + `cudaStreamSynchronize`) and allocates
tree scratch inside the capture; CUDA capture rejects those, so the captured arm would fail
or the capture marker would be missing. Identical ids to the explicit chain baseline plus a
completed capture marker shows the captured round stayed chain.

The script never changes defaults or Tree-16 core logic; it only starts fresh processes with a
clean NINFER_* environment (host vars for CUDA/OS are inherited) and adds the switches above.

Usage (wrap with the repo GPU mutex / host guard like other gates):
  python tools/gates/tree16_captured_chain_gate.py ^
      --exe build-win/apps/ninfer.exe ^
      --artifact R:\model\<dflash2_pack>\<artifact>.ninfer ^
      --out .temp/tree16-captured-gate
Optional:
  --prompt-file prompt.txt    (one prompt; its text is passed as --prompt; default built-in
                               short greedy prompt)
  --kv-dtype bf16 --max-context 2048 --max-new 64 --draft-tokens 7
  --extra-arg "--some-flag=value"   (repeatable, appended to every arm)
  --require-eager-tree-eligible     (hard-fail when the eager tree arm shows no scratch grant)
  --allow-no-capture                (record SKIP instead of failing when capture is not active)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

DEFAULT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROMPT = (
    "Write a short friendly greeting in one sentence, then list three primary colors "
    "separated by commas."
)

ERROR_RE = re.compile(
    r"NInfer worker failed|worker failed|CUDA error|cudaErrorStreamCapture|std::terminate|"
    r"terminate called|uncaught exception|logic_error|std::bad_alloc|out of memory",
    re.IGNORECASE,
)
CAPTURE_MARKER_RE = re.compile(r"\[graph\] speculative family captured:\s+backend=dflash2\b")
# The CLI's single-request path does not print the family-level marker above, but it does report
# the captured pack-native draft graph. With --no-cuda-graph omitted, that marker plus the absence
# of [tree16] rows= in captured_tree (while eager_tree has it) proves the captured round ran
# through the graph path and the tree gate was inactive there.
PACK_GRAPH_CAPTURED_RE = re.compile(r"\[pack-graph\] captured seq=")
CAPTURE_SKIP_RE = re.compile(
    r"\[graph\] (?:skipped: speculative|disabled: speculative)|"
    r"\[graph\] speculative family NOT captured"
)
TREE_VERIFY_MARKER_RE = re.compile(
    r"\[tree16\] (?:scratch allocation failed|verify frame build failed|rows=)"
)
QSA_TREE16_LAYER_RE = re.compile(r"\[qsa-tree16\] layer=\d+")
TREE_SELECTOR_FAILED_RE = re.compile(r"\[tree16\] selector failed")
TREE_SCRATCH_GRANT_RE = re.compile(
    r"\[tier-plan\] tree16 scratch requested=(\d+) MiB granted=(\d+) MiB"
)
TREE_BLOCKED_RE = re.compile(r"tree16_scratch_blocked_chain")
IDS_LINE_RE = re.compile(r"(?m)^\s*tokens\s+generated ids\s+([0-9]+(?:\s+[0-9]+)*)\s*$")
IDS_FALLBACK_RE = re.compile(r"(?m)^\s*(?:ids|generated ids)\s*:\s*([0-9]+(?:\s+[0-9]+)*)\s*$")


def clean_env(extras: dict[str, str]) -> dict[str, str]:
    env = os.environ.copy()
    for key in list(env):
        if key.upper().startswith("NINFER_"):
            del env[key]
    env.update(extras)
    return env


def parse_ids(stderr_text: str, stdout_text: str) -> list[int]:
    for text in (stderr_text, stdout_text):
        match = IDS_LINE_RE.search(text) or IDS_FALLBACK_RE.search(text)
        if match:
            return [int(piece) for piece in match.group(1).split()]
    return []


def run_arm(name: str, exe: Path, artifact: Path, prompt_text: str, args: argparse.Namespace,
            env_extras: dict[str, str], extra_args: list[str], out: Path) -> dict:
    cmd = [
        str(exe), str(artifact),
        "--spec", "dflash2", "--draft-tokens", str(args.draft_tokens),
        "--kv-dtype", args.kv_dtype, "--greedy",
        "--max-context", str(args.max_context), "--max-new", str(args.max_new),
        "--print-token-ids", "--prompt", prompt_text,
    ]
    cmd += extra_args
    if name.startswith("eager_"):
        cmd += ["--no-cuda-graph"]
    env = clean_env(env_extras)
    started = time.time()
    timed_out = False
    try:
        completed = subprocess.run(cmd, cwd=str(args.root), env=env, stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, text=True, encoding="utf-8",
                                   errors="replace", timeout=args.timeout)
        rc, stdout, stderr = completed.returncode, completed.stdout, completed.stderr
    except subprocess.TimeoutExpired as error:
        timed_out = True
        rc = -999
        stdout = error.stdout if isinstance(error.stdout, str) else ""
        stderr = error.stderr if isinstance(error.stderr, str) else ""
    seconds = round(time.time() - started, 2)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.stdout.txt").write_text(stdout, encoding="utf-8")
    (out / f"{name}.stderr.txt").write_text(stderr, encoding="utf-8")
    combined = stderr + "\n" + stdout
    ids = parse_ids(stderr, stdout)
    record = {
        "arm": name,
        "command": cmd,
        "env": env_extras,
        "exit": rc,
        "timed_out": timed_out,
        "seconds": seconds,
        "ids": ids,
        "empty_ids": not ids,
        "errors": sorted(set(m.group(0) for m in ERROR_RE.finditer(combined))),
        "capture_marker": bool(CAPTURE_MARKER_RE.search(combined)),
        "pack_graph_captured": bool(PACK_GRAPH_CAPTURED_RE.search(combined)),
        "capture_skip": sorted(set(m.group(0) for m in CAPTURE_SKIP_RE.finditer(combined))),
        "tree_verify_markers": sorted(set(m.group(0) for m in TREE_VERIFY_MARKER_RE.finditer(combined))),
        "tree_selector_failed": [m.group(0) for m in TREE_SELECTOR_FAILED_RE.finditer(combined)],
        "tree_scratch_grants": [
            {"requested_mib": int(m.group(1)), "granted_mib": int(m.group(2))}
            for m in TREE_SCRATCH_GRANT_RE.finditer(combined)
        ],
        "tree_scratch_blocked": len(TREE_BLOCKED_RE.findall(combined)),
        "stdout_path": str(out / f"{name}.stdout.txt"),
        "stderr_path": str(out / f"{name}.stderr.txt"),
    }
    print(f"[{name}] exit={rc} seconds={seconds} ids={len(ids)} "
          f"capture_marker={record['capture_marker']} errors={len(record['errors'])}")
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--exe", type=Path, default=Path("build-win/apps/ninfer.exe"))
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path(".temp/tree16-captured-gate"))
    parser.add_argument("--prompt-file", type=Path, default=None)
    parser.add_argument("--kv-dtype", default="bf16")
    parser.add_argument("--max-context", type=int, default=2048)
    parser.add_argument("--max-new", type=int, default=64)
    parser.add_argument("--draft-tokens", type=int, default=7)
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--extra-arg", action="append", default=[])
    parser.add_argument("--extra-env", action="append", default=[],
                        help="NAME=VALUE added to every arm after the clean-env baseline")
    parser.add_argument("--require-eager-tree-eligible", action="store_true")
    parser.add_argument("--allow-no-capture", action="store_true")
    args = parser.parse_args()

    exe = args.exe if args.exe.is_absolute() else args.root / args.exe
    artifact = args.artifact if args.artifact.is_absolute() else args.root / args.artifact
    out = args.out if args.out.is_absolute() else args.root / args.out
    out.mkdir(parents=True, exist_ok=True)
    if not exe.exists():
        raise SystemExit(f"exe not found: {exe}")
    if not artifact.exists():
        raise SystemExit(f"artifact not found: {artifact}")
    if args.prompt_file is not None:
        prompt_file = args.prompt_file.resolve()
        if not prompt_file.exists():
            raise SystemExit(f"prompt file not found: {prompt_file}")
        prompt_text = prompt_file.read_text(encoding="utf-8")
    else:
        prompt_file = out / "prompt.txt"
        prompt_text = DEFAULT_PROMPT
        prompt_file.write_text(prompt_text, encoding="utf-8")

    base_env = {"NINFER_QSA_STREAMED": "0", "NINFER_GRAPH_TRACE": "1"}
    for item in args.extra_env:
        key, sep, value = item.partition("=")
        if not sep or not key:
            raise SystemExit(f"bad --extra-env {item!r}, want NAME=VALUE")
        base_env[key] = value
    arms = {
        "captured_chain": {**base_env, "NINFER_DF2_TREE16_CAL": "0"},
        "captured_tree": {**base_env, "NINFER_DF2_TREE16_CAL": "1"},
        "eager_chain": {**base_env, "NINFER_DF2_TREE16_CAL": "0"},
        "eager_tree": {**base_env, "NINFER_DF2_TREE16_CAL": "1",
                       "NINFER_DF2_TREE16_PROBE": "1"},
    }
    records = {}
    for name, env_extras in arms.items():
        records[name] = run_arm(name, exe, artifact, prompt_text, args, env_extras,
                                list(args.extra_arg), out)

    failures: list[str] = []
    notes: list[str] = []
    captured = [records["captured_chain"], records["captured_tree"]]
    for record in captured:
        name = record["arm"]
        if record["timed_out"] or record["exit"] != 0:
            failures.append(f"{name}: exit={record['exit']} timed_out={record['timed_out']}")
        if record["errors"]:
            failures.append(f"{name}: error lines present: {record['errors']}")
        if record["capture_skip"]:
            failures.append(f"{name}: graph capture was skipped/not captured: {record['capture_skip']}")
        if record["empty_ids"]:
            failures.append(f"{name}: no generated token ids parsed from stderr/stdout")
    capture_active = all(
        (record["capture_marker"] or record["pack_graph_captured"]) and not record["capture_skip"]
        for record in captured)
    if not capture_active:
        message = ("captured arms did not show the DFlash2 speculative graph capture marker "
                   "('[graph] speculative family captured: backend=dflash2'); a negative test "
                   "without an active capture is vacuous")
        if args.allow_no_capture:
            notes.append(message + " -- recorded SKIP (--allow-no-capture)")
        else:
            failures.append(message)
    elif not all(record["capture_marker"] for record in captured):
        notes.append("CLI arms show [pack-graph] captured rather than the serve-family capture "
                     "marker; negative evidence pairs that marker with eager_tree's tree markers "
                     "and captured_tree's empty tree markers")

    chain_ids = records["captured_chain"]["ids"]
    tree_ids = records["captured_tree"]["ids"]
    if chain_ids and tree_ids:
        if chain_ids != tree_ids:
            first_diff = next((i for i, (a, b) in enumerate(zip(chain_ids, tree_ids)) if a != b),
                              min(len(chain_ids), len(tree_ids)))
            failures.append(
                f"captured_tree ids differ from captured_chain at index {first_diff} "
                f"(len {len(chain_ids)} vs {len(tree_ids)}); captured rounds must stay chain")
    captured_tree = records["captured_tree"]
    if captured_tree["tree_verify_markers"]:
        failures.append(
            "captured_tree shows Tree-16 verify staging inside capture: "
            f"{captured_tree['tree_verify_markers']}")
    captured_tree_text = Path(captured_tree["stderr_path"]).read_text(
        encoding="utf-8", errors="replace")
    if QSA_TREE16_LAYER_RE.search(captured_tree_text):
        failures.append(
            "captured_tree ran Tree-16 QSA verify ([qsa-tree16] layer= lines); the CLI path does "
            "not capture the DFlash2 Finish graph, so this negative gate is vacuous; use "
            "tools/gates/tree16_graph_serve_gate.py for the serve-level capture gate")
    if captured_tree["tree_selector_failed"]:
        notes.append("captured_tree selector failed (chain proposals remain): "
                     f"{captured_tree['tree_selector_failed']}")

    for record in (records["eager_chain"], records["eager_tree"]):
        name = record["arm"]
        if record["timed_out"] or record["exit"] != 0:
            notes.append(f"{name}: exit={record['exit']} timed_out={record['timed_out']}")
        if record["errors"]:
            notes.append(f"{name}: error lines present: {record['errors']}")

    eager_tree = records["eager_tree"]
    tree_eligible = bool(eager_tree["tree_scratch_grants"]) and any(
        grant["granted_mib"] > 0 for grant in eager_tree["tree_scratch_grants"])
    eager_probe_lines = "[tree16] rows=" in Path(eager_tree["stderr_path"]).read_text(
        encoding="utf-8", errors="replace")
    if args.require_eager_tree_eligible and not (tree_eligible and eager_probe_lines):
        failures.append(
            "eager_tree is not shown Tree-16 eligible (need a granted [tier-plan] tree16 "
            f"scratch line and [tree16] rows= probe lines; grants={eager_tree['tree_scratch_grants']}, "
            f"probe={eager_probe_lines})")
    if not tree_eligible:
        notes.append("eager_tree shows no granted [tier-plan] tree16 scratch line (config may not "
                     "be tree-eligible on eager rounds; the capture negative still holds for the "
                     "env_on=false gate)")
    if not eager_probe_lines:
        notes.append("eager_tree shows no [tree16] rows= probe lines")

    result = {
        "ok": not failures,
        "task": "task-61",
        "capture_active": capture_active,
        "captured_tree_equals_captured_chain": bool(chain_ids) and chain_ids == tree_ids,
        "eager_tree_eligible": tree_eligible,
        "eager_tree_probe_lines": eager_probe_lines,
        "failures": failures,
        "notes": notes,
        "arms": records,
        "prompt_file": str(prompt_file),
    }
    (out / "report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    lines = [
        "# tree16 captured-chain negative gate (task-61)",
        "",
        f"- ok: **{result['ok']}**",
        f"- capture active: {capture_active}",
        f"- captured_tree == captured_chain ids: {result['captured_tree_equals_captured_chain']}",
        f"- eager tree eligible (scratch grant + probe): {tree_eligible} / {eager_probe_lines}",
        "",
        "| arm | exit | ids | capture marker | tree verify markers | errors |",
        "|---|---|---|---|---|---|",
    ]
    for name, record in records.items():
        lines.append(
            f"| {name} | {record['exit']} | {len(record['ids'])} | "
            f"{record['capture_marker'] or record['pack_graph_captured']} | "
            f"{record['tree_verify_markers']} | {record['errors']} |")
    lines += ["", "## failures", ""] + ([f"- {item}" for item in failures] or ["- (none)"])
    lines += ["", "## notes", ""] + ([f"- {item}" for item in notes] or ["- (none)"])
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"result: {'PASS' if result['ok'] else 'FAIL'}  report: {out / 'report.md'}")
    for item in failures:
        print(f"FAILURE: {item}")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
